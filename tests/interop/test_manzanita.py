"""Interop with Datalayer's independent fictional 1.0 company over TCP/TLS.

Install the test-only dependencies in tests/interop/requirements.txt to run.
"""
import asyncio
from datetime import datetime, timezone

import pytest

pytest.importorskip("personal_agent_protocol")
pytest.importorskip("uvicorn")

import poppy_agent
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_agent.conversation import ProtocolError, SignedOutConversation, Signer
from personal_agent_protocol.demo.kit import AgentIdentity, InProcessNetwork, MutableClock
from personal_agent_protocol.demo.manzanita import manzanita
from personal_agent_protocol.demo.sockets import served_over_tls


@pytest.mark.parametrize("wait", [0, 1])
def test_signed_out_conversation_against_manzanita(monkeypatch, wait):
    async def run():
        network = InProcessNetwork()
        identity = AgentIdentity("atlas.example", "Atlas")
        network.add(identity.domain, identity.website())
        manzanita(network, MutableClock(datetime.now(timezone.utc)))
        # Only local routing and DNS are replaced. Discovery, HTTP requests, TLS,
        # published client metadata, signatures and company validation are real.
        monkeypatch.setattr(poppy_agent, "_safe_client", lambda **kwargs: network.client())
        monkeypatch.setattr(poppy_agent, "_resolve_addresses", network.resolve)
        async with served_over_tls(network):
            async with SignedOutConversation(
                "manzanita.example", client_id=identity.client_id,
                pairwise_user_id="test-user", signer=Signer(identity.private_key, identity.kid),
            ) as conversation:
                first = await conversation.send("Hello", wait=wait, message_id="message_1")
                assert any(e.get("message", {}).get("text", "").startswith("Hello from Manzanita")
                           for e in first.events)
                assert (await conversation.read_events(wait=0)).events == []
                followup = await conversation.send("What about an order?", wait=wait, message_id="message_2")
                assert followup.conversation_id == first.conversation_id
                assert any(e.get("type") == "authorization" and e.get("error") == "insufficient_scope"
                           for e in followup.events)
                assert (await conversation.read_events(wait=0)).events == []
            wrong_key = ec.generate_private_key(ec.SECP256R1())
            async with SignedOutConversation(
                "manzanita.example", client_id=identity.client_id,
                pairwise_user_id="test-user", signer=Signer(wrong_key, identity.kid),
            ) as invalid:
                with pytest.raises(ProtocolError) as error:
                    await invalid.send("Hello", wait=wait, message_id="invalid")
                assert (error.value.status_code, error.value.code) == (400, "invalid_session")
    asyncio.run(run())
