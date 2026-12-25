"""Local TLS Poppy 1.0 wire-conformance suite."""
from __future__ import annotations

import asyncio
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

import poppy_agent
import poppy_agent.oauth as oauth_module
import poppy_agent.openapi as openapi_module
import poppy_agent.session as session_module
from poppy_agent import discover_async
from poppy_agent.browser import join_browser
from poppy_agent.conversation import SignedOutConversation, Signer
from poppy_agent.mcp import MCPClient
from poppy_agent.oauth import DeviceSignIn, DirectSignIn, OAuthError, company_scopes
from poppy_agent.openapi import ReadOnlyAPI
from poppy_agent.session import SignedOutSession

from ._conformance_company import ConformanceTLSServer, make_ed25519_operator_signer


class _BrowserPage:
    def __init__(self, url: str, code: str) -> None:
        self.url = url
        self._code = code
        self.submitted = False
        self.closed = False

    async def read_code(self) -> str:
        return self._code

    async def submit(self) -> None:
        self.submitted = True

    async def aclose(self) -> None:
        self.closed = True


class _Browser:
    def __init__(self, code: str) -> None:
        self._code = code
        self.page: _BrowserPage | None = None
        self.discarded = False

    async def open_join(self, endpoint: str) -> _BrowserPage:
        self.page = _BrowserPage(endpoint, self._code)
        return self.page

    async def discard(self) -> None:
        self.discarded = True


@pytest.mark.parametrize("alg", ["ES256", "PS384"])
def test_conformance_wire_es256_and_ps384(monkeypatch, tmp_path, rsa_identity_key, alg):
    """Exercise full Poppy 1.0 wire lifecycle over real TLS and grade against conformance oracle."""
    identity_key = ec.generate_private_key(ec.SECP256R1()) if alg == "ES256" else rsa_identity_key
    op_key = ed25519.Ed25519PrivateKey.generate()
    op_signer = make_ed25519_operator_signer(op_key)
    server = ConformanceTLSServer(tmp_path, identity_key, f"key-{alg.lower()}", operator_pub=op_key.public_key())

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", server.make_client)
    monkeypatch.setattr(session_module, "_safe_client", server.make_client)
    monkeypatch.setattr(oauth_module, "_safe_client", server.make_client)
    monkeypatch.setattr(openapi_module, "_safe_client", server.make_client)

    client_id = "https://agent.example/client.json"
    signer = Signer(identity_key, f"key-{alg.lower()}")
    allow_all = lambda _url: True

    async def pairwise(issuer: str) -> str:
        return f"user-for-{issuer}"

    async def exercise():
        await server.start()
        try:
            # 1. Discovery + scope merge (§3, §4.7)
            company_a = await discover_async("company-a.example", authorize_url=allow_all)
            assert company_a.protocol_version == "1.0"
            merged = company_scopes(company_a)
            assert merged["orders:read"]["description"] == "Read your orders"
            assert merged["orders:read"]["hint"] == {"changes": "none", "personal_data": True}

            # 2. Direct Sign-In (PAR + PKCE + DPoP + DPoP-Nonce persistence) + Refresh + Revoke
            direct = DirectSignIn(
                company_a, client_id, signer,
                redirect_uri="http://127.0.0.1:8765/callback",
                registered_redirect_uris=["http://127.0.0.1/callback"],
                authorize_callback=lambda prov: prov == "trusted",
                authorize_destination=allow_all,
            )
            started = await direct.start(["orders:read", "poppy:browser-sign-in"])
            q = dict(parse_qsl(urlsplit(started["authorization_url"]).query))
            assert "request_uri" in q
            par_form = server.par_requests[q["request_uri"]]
            callback = f"http://127.0.0.1:8765/callback?code=auth-code-1&state={par_form['state']}&iss={company_a.identifier}"
            default_tokens = await direct.finish(callback, provenance="trusted")
            default_tokens.bind_user(await pairwise(company_a.identifier))
            assert default_tokens.dpop_nonce("https://auth.company-a.example/token") is not None

            mcp_tokens = await direct.refresh(default_tokens, scopes=["orders:read"], resource="https://company-a.example/mcp")
            assert mcp_tokens.resource == "https://company-a.example/mcp"
            await direct.aclose()

            # 3. Device Sign-In
            device = DeviceSignIn(company_a, client_id, signer, authorize_destination=allow_all)
            dev_start = await device.start(["orders:read"])
            assert dev_start["user_code"] == "ABCD-EFGH"
            device._next_poll = 0.0
            with pytest.raises(OAuthError) as pending:
                await device.poll()
            assert pending.value.code == "authorization_pending"
            device._next_poll = 0.0
            dev_tokens = await device.poll()
            assert dev_tokens is not None
            await device.revoke(dev_tokens)
            await device.aclose()

            # Issue fresh tokens cleanly via a single DirectSignIn
            d2 = DirectSignIn(
                company_a, client_id, signer,
                redirect_uri="http://127.0.0.1:8765/callback",
                registered_redirect_uris=["http://127.0.0.1/callback"],
                authorize_callback=lambda prov: prov == "trusted",
                authorize_destination=allow_all,
            )
            s2 = await d2.start(["orders:read", "poppy:browser-sign-in", "mcp:tools"])
            q2 = dict(parse_qsl(urlsplit(s2["authorization_url"]).query))
            par2 = server.par_requests[q2["request_uri"]]
            acct_tokens = await d2.finish(
                f"http://127.0.0.1:8765/callback?code=c2&state={par2['state']}&iss={company_a.identifier}",
                provenance="trusted",
            )
            acct_tokens.bind_user(await pairwise(company_a.identifier))
            mcp_service_tokens = await d2.refresh(acct_tokens, scopes=["mcp:tools", "orders:read"], resource="https://company-a.example/mcp")
            s3 = await d2.start(["orders:read", "poppy:browser-sign-in"])
            q3 = dict(parse_qsl(urlsplit(s3["authorization_url"]).query))
            par3 = server.par_requests[q3["request_uri"]]
            live_default = await d2.finish(
                f"http://127.0.0.1:8765/callback?code=c3&state={par3['state']}&iss={company_a.identifier}",
                provenance="trusted",
            )
            live_default.bind_user(await pairwise(company_a.identifier))
            await d2.aclose()

            # 4. SignedOutSession: tasks, skill, page (HTML5 optional-end hidden fix), OpenAPI (optional header + signed-in DPoP), feedback, browser join
            async with SignedOutSession(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, operator_signer=op_signer,
            ) as sess:
                cov = await sess.task_coverage()
                assert cov is not None
                skill = await sess.read_skill("returns")
                assert "30 days" in skill
                page = await sess.read_page("https://company-a.example/help", authorize_page=allow_all)
                assert "Shipping takes 2 business days." in page["text"]
                assert "Menu 1" not in page["text"]

                api = await ReadOnlyAPI.load(sess, authorize_destination=allow_all)
                assert [op["operation_id"] for op in api.operations()] == ["list_items"]
                r_anon = await api.get("list_items")
                assert r_anon.data == {"items": ["jacket"]}
                r_acct = await api.signed_in_get("list_orders", live_default, authorize_account=allow_all)
                assert r_acct.data == {"orders": ["ord-1"]}
                # Second signed-in call must reuse cached DPoP-Nonce without extra 401
                r_acct2 = await api.signed_in_get("list_orders", live_default, authorize_account=allow_all)
                assert r_acct2.data == {"orders": ["ord-1"]}

                fb = await sess.send_feedback("Track parcel", "Need live parcel tracking", authorize_report=lambda *_: True)
                assert fb is None

                browser = _Browser(server.browser_code)
                await join_browser(sess, browser, tokens=live_default, authorize_account=lambda *_: True)
                assert browser.page is not None and browser.page.submitted and browser.page.closed

            # 5. MCP 2026-07-28 + Operations v3 + subset scopes + DPoP nonce retry on tools/call
            async with SignedOutSession(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, enable_operations=True, operator_signer=op_signer,
            ) as mcp_sess:
                await mcp_sess.task_coverage()
                mcp = MCPClient(mcp_sess, "https://company-a.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
                # Subset scope: mcp_service_tokens carries {mcp:tools, orders:read}; require only {mcp:tools}
                await mcp.attach_account(mcp_service_tokens, required_scopes={"mcp:tools"}, authorize_account=lambda *_: True)
                info = await mcp.connect()
                assert info["protocol_version"] == "2026-07-28"
                await mcp.list_tools()
                challenge = await mcp.call_tool("cancel_order", {"order_id": "ord-1"})
                assert challenge["isError"] is True
                pending_op = mcp.pending_operation()
                assert pending_op is not None and pending_op["operation_id"] == "mcp_op_1"
                approved = await mcp.approve_operation(
                    "mcp_op_1", "rev_1", authorize=lambda _: True, input_type="biometric", reference="ledger_1"
                )
                assert approved["content"][0]["text"] == "Order cancelled"
                assert server.op_approved_mcp is True
                await mcp.close()

            # 6. SignedOutConversation: wait=None bare {conversation_id}, cursor="", signed-in Operations v3 + session_ended survival, links/disclosures, handoff, close
            async with SignedOutConversation(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, operator_signer=op_signer,
            ) as nowait_conv:
                r = await nowait_conv.send("Quick note", wait=None)
                assert r.conversation_id == "cnv_nowait"
                ep = await nowait_conv.read_events(wait=0)
                assert ep.cursor is None and ep.events == []

            async with SignedOutConversation(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all,
                enable_operations=True, enable_links=True, enable_disclosures=True, operator_signer=op_signer,
            ) as conv:
                await conv.task_coverage()
                await conv.attach_account(live_default, account_key="acct-1", required_scopes={"orders:read"}, authorize_account=lambda *_: True)
                p = await conv.send(
                    "Please refund ord-1",
                    context={"locale": "en-US", "time_zone": "America/New_York", "user_available": True},
                    wait=0,
                )
                assert p.events[0]["message"]["extensions"]["links"]["items"][0]["title"] == "Policy"
                assert p.events[0]["message"]["extensions"]["disclosures"]["items"][0]["text"] == "Automated assistant"
                conv.acknowledge_events()
                op = conv.pending_operation()
                assert op is not None and op["operation_id"] == "conv_op_1"
                # Server injects 400 session_ended on first approval -> SDK rotates sid and retries once!
                await conv.approve_operation("conv_op_1", "rev_1", authorize=lambda _: True, input_type="tap", reference="ref_99")
                assert server.op_approved_conv is True
                await conv.request_handoff()
                await conv.close()

            # 7. Company B for 2-Company pairwise User ID & delegated-key isolation check
            async with SignedOutConversation(
                "company-b.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, operator_signer=op_signer,
            ) as conv_b:
                await conv_b.send("Hello Company B", wait=0)
        finally:
            await server.close()

    asyncio.run(exercise())
    verdicts = server.oracle.grade()
    assert not server.oracle.failures, f"Conformance violations: {server.oracle.failures}"
    for key in (
        "session.valid", "delegation.verified-jwks", "session.ath",
        "session.extensions-constant", "session.not-on-documents",
        "session.operator-signature-covers", "client-assertion.valid",
        "dpop.valid", "tasks.token", "skills.credentials",
        "pairwise.user-id", "pairwise.delegated-key",
        "schema.conversation-request", "schema.conversation-message-request",
        "schema.conversation-action-request", "schema.approval",
        "schema.feedback-report", "schema.browser-session-authorize",
        "conversation.request-id-unique",
    ):
        assert verdicts.get(key) == "PASS", f"Rule {key} verdict was {verdicts.get(key)}"
    # Verify DPoP-Nonce was cached and sent on every subsequent resource/MCP request after the initial challenge!
    for bucket in ("company-a", "mcp"):
        seen_nonces = server.dpop_nonce_seen_by_bucket.get(bucket, [])
        assert len(seen_nonces) >= 2 and all(n is not None for n in seen_nonces), f"Dropped DPoP nonce on {bucket}: {seen_nonces}"
