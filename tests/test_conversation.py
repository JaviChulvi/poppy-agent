import asyncio
import json
from datetime import datetime, timezone

import httpx
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.algorithms import ECAlgorithm
from personal_agent_protocol import JoseSigner
from personal_agent_protocol.company.points import MemoryReplayCache
from personal_agent_protocol.company.verify import verify_session_jwt
from personal_agent_protocol.models import JsonWebKeySet
from personal_agent_protocol.reactor import create_resolving_client

from poppy_agent.conversation import SignedOutConversation


def test_signed_out_conversation_uses_real_signatures(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    public = json.loads(ECAlgorithm.to_jwk(key.public_key()))
    public["kid"] = "test-key"
    keys = JsonWebKeySet.model_validate({"keys": [public]})
    seen = []
    replay = MemoryReplayCache()
    async def resolve(client_id, kid):
        assert client_id == "https://agent.example/agent.json" and kid == "test-key"
        return None, keys
    async def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "1.0",
                "organization": {"name": "Company", "domain": "company.example"},
                "agent": {"protocols": [{"type": "poppy", "endpoint": "https://company.example/conversations", "description": "Help"}]}})
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(404)
        verified = await verify_session_jwt(request.headers["poppy-session"], issuer="https://company.example",
            method=request.method, url=str(request.url), resolve=resolve, replay_cache=replay,
            now=datetime.now(timezone.utc))
        assert "authorization" not in request.headers
        seen.append((verified.sub, json.loads(request.content)))
        return httpx.Response(201 if len(seen) == 1 else 202, json={"conversation_id": "cnv_test", "working": True,
            "handoff": "none", "responder": "agent", "closed": False})
    async def resolver(host):
        return ["93.184.216.34"]
    monkeypatch.setattr("poppy_agent.conversation.create_resolving_client", lambda **kwargs:
        create_resolving_client(resolver=resolver, transport=httpx.MockTransport(handler), **kwargs))
    # Discovery's policy must use the same controlled resolver in this fixture.
    from personal_agent_protocol.reactor import build_pap_reactor
    monkeypatch.setattr("poppy_agent.conversation.build_pap_reactor", lambda **kwargs:
        build_pap_reactor(address_resolver=resolver, **kwargs))
    async def exercise():
        async with SignedOutConversation("company.example", client_id="https://agent.example/agent.json",
                pairwise_user_id="usr_test", signer=JoseSigner(key, key_id="test-key")) as conversation:
            await conversation.send("Hello", wait=0)
            await conversation.send("Follow up", wait=0)
    asyncio.run(exercise())
    assert [item[0] for item in seen] == ["usr_test", "usr_test"]
    assert seen[0][1]["message"]["text"] == "Hello"
    assert seen[1][1]["message"]["text"] == "Follow up"


def test_hermes_session_can_read_after_receipt_and_freezes_after_unknown(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from poppy_agent import hermes
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = tmp_path / "key.pem"
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    state = tmp_path / "state"
    for name, value in {"POPPY_SINGLE_USER": "1", "POPPY_CLIENT_ID": "https://agent.example/agent.json",
                        "POPPY_KEY_PATH": str(key_path), "POPPY_KEY_ID": "key", "POPPY_USER_ID": "local-user",
                        "POPPY_STATE_DIR": str(state)}.items():
        monkeypatch.setenv(name, value)
    class Receipt:
        working = False
        def model_dump(self, **kwargs):
            return {"working": False}
    class Page:
        events = [{"message": "answer"}]
        def model_dump(self, **kwargs):
            return {"events": self.events}
    class Conversation:
        conversation_id = None
        cursor = None
        uncertain_message_id = None
        def __init__(self, *args, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def send(self, text, **kwargs):
            if text == "uncertain":
                self.uncertain_message_id = "msg-1"
                raise OutcomeUnknown("msg-1")
            self.conversation_id = "conversation"
            return Receipt()
        async def read_events(self, **kwargs):
            return Page()
    monkeypatch.setattr(hermes, "SignedOutConversation", Conversation)
    host = hermes.Host()
    started = host.call("start", domain="company.example", text="hello")
    assert started["success"] and started["needs_read"]
    session = started["session"]
    assert host.call("read", session=session)["reply"]["events"]
    assert host.call("send", session=session, text="uncertain")["error"] == "outcome_unknown"
    assert host.call("send", session=session, text="again")["error"] == "outcome_unknown"
    assert host.call("read", session=session)["reply"]["events"]
    assert host.call("close", session=session)["success"]
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_hermes_fails_closed_without_single_user(monkeypatch):
    from poppy_agent import hermes
    monkeypatch.delenv("POPPY_SINGLE_USER", raising=False)
    host = hermes.Host()
    assert host.call("start", domain="company.example", text="hello")["error"] == "identity_not_configured"
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_uncertain_send_requires_same_id_and_payload():
    from personal_agent_protocol.errors import TransportError
    from poppy_agent.conversation import OutcomeUnknown
    class Client:
        calls = []
        async def start(self, endpoint, message, **kwargs):
            self.calls.append((message.id, message.text))
            raise TransportError("request_failed", "unknown")
    async def exercise():
        conversation = SignedOutConversation.__new__(SignedOutConversation)
        conversation._lock = asyncio.Lock()
        conversation.reactor = None
        conversation.endpoint = "https://company.example/conversations"
        conversation.session = object()
        conversation.conversation_id = None
        conversation.uncertain_message_id = None
        conversation.uncertain_text = None
        conversation.cursor = None
        conversation.client = Client()
        import pytest
        with pytest.raises(OutcomeUnknown):
            await conversation.send("first", wait=0, message_id="msg_fixed")
        with pytest.raises(OutcomeUnknown):
            await conversation.send("changed", wait=0, message_id="msg_fixed")
        assert conversation.client.calls == [("msg_fixed", "first")]
        with pytest.raises(OutcomeUnknown):
            await conversation.send("first", wait=0, message_id="msg_fixed")
        assert len(conversation.client.calls) == 2
    asyncio.run(exercise())


def test_rejected_message_is_not_misreported_as_unknown():
    from personal_agent_protocol.errors import ConversationError
    import pytest
    class Client:
        async def start(self, *args, **kwargs):
            raise ConversationError("sign_in_required", "rejected", status_code=401)
    async def exercise():
        conversation = SignedOutConversation.__new__(SignedOutConversation)
        conversation._lock = asyncio.Lock()
        conversation.reactor, conversation.session = None, object()
        conversation.endpoint = "https://company.example/conversations"
        conversation.conversation_id = None
        conversation.uncertain_message_id = None
        conversation.cursor = None
        conversation.client = Client()
        with pytest.raises(ConversationError) as error:
            await conversation.send("hello", wait=0, message_id="msg_fixed")
        assert error.value.code == "sign_in_required"
        assert conversation.uncertain_message_id is None
    asyncio.run(exercise())


def test_oversized_page_keeps_cursor_and_more_pages_need_read(monkeypatch):
    from poppy_agent import hermes
    for name in ("POPPY_CLIENT_ID", "POPPY_KEY_PATH", "POPPY_KEY_ID", "POPPY_USER_ID", "POPPY_SINGLE_USER"):
        monkeypatch.setenv(name, "1")
    class Page:
        events = [{"text": "x" * 17000}]
        has_more = True
        working = False
        def model_dump(self, **kwargs):
            return {"events": self.events}
    class Conversation:
        cursor = "before"
        conversation_id = "conversation"
        async def read_events(self, **kwargs):
            self.cursor = "after"
            return Page()
    host = hermes.Host()
    conversation = Conversation()
    host.sessions["session"] = conversation
    assert host.call("read", session="session")["error"] == "response_too_large"
    assert conversation.cursor == "before"
    assert host.call("send", session="session", text="next")["error"] == "response_unavailable"
    Page.events = [{"text": "small"}]
    assert host.call("read", session="session")["needs_read"] is True
    assert conversation.output_pending is False
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_retry_after_read_preserves_original_cursor():
    from personal_agent_protocol.errors import TransportError
    from poppy_agent.conversation import OutcomeUnknown
    import pytest
    class Client:
        calls = []
        async def send(self, endpoint, cid, message, **kwargs):
            self.calls.append((kwargs["cursor"], kwargs["as_of_cursor"]))
            raise TransportError("request_failed", "unknown")
    async def exercise():
        conversation = SignedOutConversation.__new__(SignedOutConversation)
        conversation._lock = asyncio.Lock()
        conversation.reactor, conversation.session = None, object()
        conversation.endpoint = "https://company.example/conversations"
        conversation.conversation_id = "cnv"
        conversation.cursor = "before"
        conversation.uncertain_message_id = None
        conversation.client = Client()
        with pytest.raises(OutcomeUnknown):
            await conversation.send("text", wait=0, message_id="msg_fixed")
        conversation.cursor = "after-read"
        with pytest.raises(OutcomeUnknown):
            await conversation.send("text", wait=0, message_id="msg_fixed")
        assert conversation.client.calls == [("before", "before"), ("before", "before")]
    asyncio.run(exercise())


def test_hermes_host_real_verified_exchange(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from personal_agent_protocol.reactor import build_pap_reactor
    from poppy_agent.hermes import Host
    key = ec.generate_private_key(ec.SECP256R1())
    public = json.loads(ECAlgorithm.to_jwk(key.public_key()))
    public["kid"] = "kid"
    keys = JsonWebKeySet.model_validate({"keys": [public]})
    replay, calls = MemoryReplayCache(), []
    async def resolver(host):
        return ["93.184.216.34"]
    async def resolve(client_id, kid):
        assert client_id == "https://agent.example/agent.json" and kid == "kid"
        return None, keys
    async def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "1.0",
                "organization": {"name": "Example", "domain": "example.com"},
                "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations", "description": "Help"}]}})
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(404)
        await verify_session_jwt(request.headers["poppy-session"], issuer="https://example.com",
            method=request.method, url=str(request.url), resolve=resolve, replay_cache=replay,
            now=datetime.now(timezone.utc))
        calls.append(request.method)
        if request.method == "POST":
            return httpx.Response(201 if len(calls) == 1 else 202, json={"conversation_id": "cnv_test",
                "working": True, "handoff": "none", "responder": "agent", "closed": False})
        return httpx.Response(200, json={"conversation_id": "cnv_test", "cursor": "cur_1", "events": [],
            "has_more": False, "working": False, "handoff": "none", "responder": "agent", "closed": False})
    monkeypatch.setattr("poppy_agent.conversation.create_resolving_client", lambda **kw:
        create_resolving_client(resolver=resolver, transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr("poppy_agent.conversation.build_pap_reactor", lambda **kw:
        build_pap_reactor(address_resolver=resolver, **kw))
    key_path = tmp_path / "key"
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {"POPPY_SINGLE_USER": "1", "POPPY_CLIENT_ID": "https://agent.example/agent.json",
                        "POPPY_KEY_PATH": str(key_path), "POPPY_KEY_ID": "kid", "POPPY_USER_ID": "user",
                        "POPPY_STATE_DIR": str(tmp_path / "state")}.items():
        monkeypatch.setenv(name, value)
    host = Host()
    try:
        started = host.call("start", domain="example.com", text="hello")
        assert started["success"] and started["needs_read"]
        session = started["session"]
        assert host.call("read", session=session)["success"]
        assert host.call("send", session=session, text="followup")["success"]
        assert host.call("close", session=session)["success"]
        assert calls == ["POST", "GET", "POST"]
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_concurrent_sends_do_not_start_two_conversations():
    class Reply:
        conversation_id = "cnv"
        cursor = None
    class Client:
        calls = []
        async def start(self, *args, **kwargs):
            self.calls.append("start")
            await asyncio.sleep(0)
            return Reply()
        async def send(self, *args, **kwargs):
            self.calls.append("send")
            return Reply()
    async def exercise():
        conversation = SignedOutConversation("example.com", client_id="https://agent.example/id", pairwise_user_id="usr", signer=object())
        conversation.reactor, conversation.session = None, object()
        conversation.endpoint = "https://example.com/conversations"
        conversation.conversation_id, conversation.cursor = None, None
        conversation.uncertain_message_id = None
        conversation.client = Client()
        await asyncio.gather(conversation.send("one", wait=0, message_id="msg_one"),
                             conversation.send("two", wait=0, message_id="msg_two"))
        assert conversation.client.calls == ["start", "send"]
    asyncio.run(exercise())


def test_successful_retry_does_not_rewind_cursor_after_read():
    from personal_agent_protocol.errors import TransportError
    from poppy_agent.conversation import OutcomeUnknown
    import pytest
    class Reply:
        conversation_id, cursor = "cnv", "old"
    class Client:
        calls = 0
        async def send(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise TransportError("request_failed", "unknown")
            return Reply()
    async def exercise():
        conversation = SignedOutConversation("example.com", client_id="https://agent.example/id", pairwise_user_id="usr", signer=object())
        conversation.reactor, conversation.session = None, object()
        conversation.endpoint = "https://example.com/conversations"
        conversation.conversation_id, conversation.cursor = "cnv", "before"
        conversation.uncertain_message_id = None
        conversation.client = Client()
        with pytest.raises(OutcomeUnknown):
            await conversation.send("text", wait=0, message_id="msg_fixed")
        conversation.cursor = "after-read"
        await conversation.send("text", wait=0, message_id="msg_fixed")
        assert conversation.cursor == "after-read"
    asyncio.run(exercise())


def test_cancellation_after_dispatch_freezes_send():
    from poppy_agent.conversation import OutcomeUnknown
    import pytest
    class Client:
        async def start(self, *args, **kwargs):
            await asyncio.Event().wait()
    async def exercise():
        conversation = SignedOutConversation("example.com", client_id="https://agent.example/id", pairwise_user_id="usr", signer=object())
        conversation.reactor, conversation.session = None, object()
        conversation.endpoint = "https://example.com/conversations"
        conversation.conversation_id, conversation.cursor = None, None
        conversation.uncertain_message_id = None
        conversation.client = Client()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(conversation.send("text", wait=0, message_id="msg_fixed"), timeout=0.01)
        assert conversation.uncertain_message_id == "msg_fixed"
        with pytest.raises(OutcomeUnknown):
            await conversation.send("other", wait=0, message_id="msg_other")
    asyncio.run(exercise())


def test_conversation_rejects_external_endpoint_before_sending(monkeypatch):
    import pytest
    from personal_agent_protocol.reactor import build_pap_reactor
    calls = []
    async def handler(request):
        calls.append(str(request.url))
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "1.0",
                "organization": {"name": "Example", "domain": "example.com"},
                "agent": {"protocols": [{"type": "poppy", "endpoint": "https://other.example/conversations", "description": "Help"}]}})
        return httpx.Response(404)
    async def resolver(host):
        return ["93.184.216.34"]
    monkeypatch.setattr("poppy_agent.conversation.create_resolving_client", lambda **kw:
        create_resolving_client(resolver=resolver, transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr("poppy_agent.conversation.build_pap_reactor", lambda **kw:
        build_pap_reactor(address_resolver=resolver, **kw))
    async def exercise():
        key = ec.generate_private_key(ec.SECP256R1())
        with pytest.raises(ValueError, match="not on the company domain"):
            async with SignedOutConversation("example.com", client_id="https://agent.example/id",
                    pairwise_user_id="usr", signer=JoseSigner(key, key_id="key")):
                pass
    asyncio.run(exercise())
    assert all("other.example" not in url for url in calls)


def test_protocol_validation_error_after_send_is_unknown():
    import pytest
    from personal_agent_protocol.errors import ProtocolValidationError
    from poppy_agent.conversation import OutcomeUnknown
    class Client:
        async def start(self, *args, **kwargs):
            raise ProtocolValidationError("invalid_json", "untrusted response content")
    async def exercise():
        conversation = SignedOutConversation("example.com", client_id="https://agent.example/id", pairwise_user_id="usr", signer=object())
        conversation.reactor, conversation.session = None, object()
        conversation.endpoint = "https://example.com/conversations"
        conversation.conversation_id, conversation.cursor = None, None
        conversation.uncertain_message_id = None
        conversation.client = Client()
        with pytest.raises(OutcomeUnknown):
            await conversation.send("text", wait=0, message_id="msg_fixed")
        assert conversation.uncertain_message_id == "msg_fixed"
        with pytest.raises(OutcomeUnknown):
            await conversation.send("other", wait=0, message_id="msg_other")
    asyncio.run(exercise())


def test_hermes_redacts_protocol_errors(monkeypatch):
    from poppy_agent import hermes
    from personal_agent_protocol.errors import ProtocolValidationError
    for name in ("POPPY_CLIENT_ID", "POPPY_KEY_PATH", "POPPY_KEY_ID", "POPPY_USER_ID", "POPPY_SINGLE_USER"):
        monkeypatch.setenv(name, "1")
    class Conversation:
        cursor, conversation_id = None, "cnv"
        async def read_events(self, **kwargs):
            raise ProtocolValidationError("bad-code", "secret-content" * 1000)
    host = hermes.Host()
    try:
        host.sessions["session"] = Conversation()
        result = host.call("read", session="session")
        assert result["error"] == "protocol_error"
        assert "secret" not in str(result)
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_serialization_failure_preserves_cursor_and_blocks_send(monkeypatch):
    from poppy_agent import hermes
    for name in ("POPPY_CLIENT_ID", "POPPY_KEY_PATH", "POPPY_KEY_ID", "POPPY_USER_ID", "POPPY_SINGLE_USER"):
        monkeypatch.setenv(name, "1")
    class Page:
        events = []
        def model_dump(self, **kwargs):
            raise ValueError("untrusted detail")
    class Conversation:
        cursor = "before"
        conversation_id = "conversation"
        async def read_events(self, **kwargs):
            self.cursor = "after"
            return Page()
    host = hermes.Host()
    conversation = Conversation()
    host.sessions["session"] = conversation
    try:
        result = host.call("read", session="session")
        assert result["error"] == "response_unavailable" and "untrusted" not in str(result)
        assert conversation.cursor == "before"
        assert host.call("send", session="session", text="next")["error"] == "response_unavailable"
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()
