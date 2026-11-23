import asyncio
import json

from cryptography.hazmat.primitives.asymmetric import ec
from poppy_agent import DiscoveryError


def test_installed_entry_point_registers_all_tools():
    from importlib.metadata import entry_points

    entry = next(ep for ep in entry_points(group="hermes_agent.plugins") if ep.name == "poppy")
    tools = {}

    class Context:
        def register_tool(self, **kwargs):
            tools[kwargs["name"]] = kwargs

    entry.load()(Context())
    assert set(tools) == {"poppy_discover", "poppy_search", "poppy_conversation"}


def test_hermes_session_can_read_after_receipt_and_freezes_after_unknown(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as hermes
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
    assert host.call("discard", session=session)["success"]
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_remote_close_unknown_can_be_retried_and_read(monkeypatch, tmp_path):
    import httpx
    from cryptography.hazmat.primitives import serialization
    from types import SimpleNamespace
    import poppy_agent
    import poppy_hermes.host as hermes

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = tmp_path / "key.pem"
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {"POPPY_SINGLE_USER": "1", "POPPY_CLIENT_ID": "https://agent.example/agent.json",
                        "POPPY_KEY_PATH": str(key_path), "POPPY_KEY_ID": "key", "POPPY_USER_ID": "local-user",
                        "POPPY_STATE_DIR": str(tmp_path / "state")}.items():
        monkeypatch.setenv(name, value)
    closes = []
    reads = []
    page = {"conversation_id": "cnv", "cursor": None, "events": [], "has_more": False,
            "working": False, "closed": False, "handoff": "none", "responder": "agent"}

    async def handler(request):
        if request.url.path.endswith("/close"):
            closes.append(request.content)
            if len(closes) == 1:
                raise httpx.ReadTimeout("lost response", request=request)
            return httpx.Response(202, json={"conversation_id": "cnv"})
        if request.method == "GET":
            reads.append(True)
            return httpx.Response(200, json={**page, "working": len(reads) == 1,
                                            "has_more": len(reads) == 2, "closed": len(closes) > 1})
        return httpx.Response(201, json={**page, "working": True})

    async def discover(domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"domain": "example.com"},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]}})

    async def safe_url(url):
        pass

    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe_url)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    host = hermes.Host()
    try:
        session = host.call("start", domain="example.com", text="hello")["session"]
        assert host.call("close", session=session)["error"] == "response_pending"
        assert host.call("read", session=session)["needs_read"]
        assert host.call("close", session=session)["error"] == "response_pending"
        assert host.call("read", session=session)["needs_read"]
        assert host.call("close", session=session)["error"] == "response_pending"
        assert not host.call("read", session=session)["needs_read"]
        assert not closes
        assert host.call("close", session=session)["error"] == "close_outcome_unknown"
        assert not host.call("read", session=session)["reply"]["closed"]
        accepted = host.call("close", session=session)
        assert accepted["close_accepted"] and accepted["needs_read"]
        assert closes[0] == closes[1]
        assert host.call("read", session=session)["reply"]["closed"]
        assert host.call("discard", session=session)["success"]
        assert host.call("read", session=session)["error"] == "unknown_session"
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_fails_closed_without_single_user(monkeypatch):
    import poppy_hermes.host as hermes
    monkeypatch.delenv("POPPY_SINGLE_USER", raising=False)
    host = hermes.Host()
    assert host.call("start", domain="company.example", text="hello")["error"] == "identity_not_configured"
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_oversized_page_keeps_cursor_and_more_pages_need_read(monkeypatch):
    import poppy_hermes.host as hermes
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
    assert host.call("close", session="session")["error"] == "response_pending"
    assert host.call("send", session="session", text="next")["error"] == "response_unavailable"
    Page.events = [{"text": "small"}]
    assert host.call("read", session="session")["needs_read"] is True
    assert conversation.output_pending is False
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_hermes_serialization_failure_preserves_cursor_and_blocks_send(monkeypatch):
    import poppy_hermes.host as hermes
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


def test_hermes_redacts_untrusted_protocol_error(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(name, '1')
    class Conversation:
        cursor, conversation_id = None, 'cnv'
        async def read_events(self, **kwargs):
            raise ProtocolError('secret-content')
    host = hermes.Host()
    try:
        host.sessions['session'] = Conversation()
        result = host.call('read', session='session')
        assert result['error'] == 'protocol_error'
        assert 'secret-content' not in str(result)
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_reports_rate_limit_without_blocking(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import RetryLater

    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(name, '1')

    class Conversation:
        conversation_id = 'cnv'
        cursor = None
        async def read_events(self, **kwargs):
            raise RetryLater(30)

    host = hermes.Host()
    host.sessions['session'] = Conversation()
    try:
        reply = host.call('read', session='session')
        assert reply['error'] == 'retry_later' and reply['retry_after'] == 30
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_concurrent_sessions_and_start_limit(monkeypatch):
    import poppy_hermes.host as hermes
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(name, '1')
    host = hermes.Host()
    async def exercise():
        entered = asyncio.Event()
        release = asyncio.Event()
        active = []
        async def call_locked(action, *, domain=None, text=None, session=None):
            active.append(session or asyncio.current_task())
            if len(active) == 2:
                entered.set()
            await release.wait()
            return {'success': True}
        host._call_locked = call_locked
        first = asyncio.create_task(host._call('read', session='one'))
        second = asyncio.create_task(host._call('read', session='two'))
        await asyncio.wait_for(entered.wait(), 1)
        release.set()
        await asyncio.gather(first, second)
        release.clear()
        entered.clear()
        active.clear()
        host.sessions['same'] = object()
        first = asyncio.create_task(host._call('read', session='same'))
        await asyncio.sleep(0)
        second = asyncio.create_task(host._call('read', session='same'))
        await asyncio.sleep(0)
        assert len(active) == 1 and not entered.is_set()
        release.set()
        await asyncio.gather(first, second)
        del host.sessions['same']
        release.clear()
        entered.clear()
        active.clear()
        tasks = [asyncio.create_task(host._call('start')) for _ in range(32)]
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.sleep(0)
        assert (await host._call('start'))['error'] == 'session_limit'
        release.set()
        await asyncio.gather(*tasks)
        assert not host.starting
    try:
        asyncio.run_coroutine_threadsafe(exercise(), host.loop).result(timeout=5)
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_registers_and_returns_json():
    import json
    import poppy_hermes as module
    class Context:
        def register_tool(self, **kwargs):
            if kwargs["name"] == "poppy_discover":
                self.tool = kwargs
    ctx = Context()
    module.register(ctx)
    data = json.loads(ctx.tool["handler"]({"domain": None}))
    assert data["error"] == "invalid_domain"


def test_hermes_search_uses_only_configured_index(monkeypatch):
    import json
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools["poppy_search"]["handler"]
    monkeypatch.delenv("POPPY_SEARCH_URL", raising=False)
    assert json.loads(handler({"query": "shoes"}))["error"] == "search_not_configured"
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://index.example")
    calls = []
    monkeypatch.setattr(module, "search", lambda query, **kwargs: calls.append((query, kwargs)) or {"results": []})
    assert json.loads(handler({"query": "shoes", "base_url": "https://attacker.example"}))["success"]
    assert calls[0][1]["base_url"] == "https://index.example"
    assert json.loads(handler({"query": "shoes", "agent_protocol": "poppy"}))["success"]
    assert calls[-1][1]["agent_protocol"] == "poppy"


def test_hermes_discovery_reports_protocol_and_api_types(monkeypatch):
    import json
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setattr(module, "discover", lambda domain: SimpleNamespace(
        organization={"name": "Example", "domain": "example.com"}, source_url="https://example.com/.well-known/poppy.json", document_source_url="https://example.com/poppy/0.4.json", protocol_version="0.4",
        interfaces={"agent": {"protocols": [{"type": "ucp"}]}, "apis": [{"type": "mcp"}], "web": {"disabled": True}}))
    data = json.loads(ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"}))
    assert data["document_source_url"] == "https://example.com/poppy/0.4.json"
    assert data["interfaces"] == {"conversation_protocols": ["ucp"], "api_types": ["mcp"], "web_advertised": True, "web_disabled": True}


def test_hermes_discovery_redacts_untrusted_error(monkeypatch):
    import json
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    def fail(domain):
        raise DiscoveryError("secret-content" * 100, "secret-message" * 1000)
    monkeypatch.setattr(module, "discover", fail)
    result = ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"})
    assert json.loads(result) == {"success": False, "error": "discovery_failed", "message": "Discovery failed."}
    assert "secret" not in result


def test_hermes_search_returns_bounded_complete_results(monkeypatch):
    import poppy_hermes as module
    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs["handler"]
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv("POPPY_SEARCH_URL", "http://localhost")
    monkeypatch.setattr(module, "search", lambda *args, **kwargs: {"results": [
        {"domain": "first.example", "description": "x" * 9000},
        {"domain": "second.example", "description": "x" * 9000},
        {"domain": "third.example"},
    ]})
    encoded = ctx.tools["poppy_search"]({"query": "coffee"})
    result = json.loads(encoded)
    assert len(encoded) <= 16000
    assert result["success"] and result["truncated"]
    assert [item["domain"] for item in result["results"]] == ["first.example"]
    assert result["next_offset"] == 1


def test_search_discover_and_converse_with_local_fixtures(monkeypatch, tmp_path):
    """Exercise the registered tools and SDK without a model or external services."""
    import httpx
    from cryptography.hazmat.primitives import serialization
    import poppy_agent
    from poppy_agent.search import search
    import poppy_hermes as plugin
    import poppy_hermes.host as hermes

    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs['handler']

    context = Context()
    plugin.register(context)
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = tmp_path / 'key.pem'
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    for name, value in {'POPPY_SEARCH_URL': 'http://localhost', 'POPPY_SINGLE_USER': '1',
                        'POPPY_CLIENT_ID': 'https://agent.example/agent.json', 'POPPY_KEY_PATH': str(key_path),
                        'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'local',
                        'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(name, value)

    def index(request):
        assert request.url.path == '/search' and request.url.params['q'] == 'coffee'
        return httpx.Response(200, json={'results': [{'domain': 'company.example', 'name': 'Coffee Co'}]})
    monkeypatch.setattr(plugin, 'search', lambda query, **kw: search(query, transport=httpx.MockTransport(index), **kw))

    async def company(request):
        if request.url.path == '/.well-known/poppy.json':
            return httpx.Response(200, json={'protocol_version': '1.0',
                'organization': {'name': 'Coffee Co', 'domain': 'company.example'},
                'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://company.example/conversations'}]}})
        if request.url.path == '/.well-known/oauth-protected-resource':
            return httpx.Response(404)
        assert request.method == 'POST' and request.url.path == '/conversations'
        assert json.loads(request.content)['message']['text'] == 'Where are your beans from?'
        return httpx.Response(201, json={'conversation_id': 'cnv_1', 'cursor': 'cur_1',
            'events': [{'id': 'evt_1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                        'message': {'id': 'msg_1', 'role': 'company', 'author': {'type': 'agent'},
                                    'text': 'Our beans come from Colombia.',
                                    'source_url': 'https://company.example/beans'}}],
            'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    async def safe_url(url):
        pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe_url)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(company)))
    host = hermes.Host()
    monkeypatch.setattr(plugin, 'converse', host.call)
    call = lambda name, params: json.loads(context.tools[name](params))
    try:
        result = call('poppy_search', {'query': 'coffee'})
        domain = result['results'][0]['domain']
        discovered = call('poppy_discover', {'domain': domain})
        assert discovered['domain'] == domain
        assert discovered['document_source_url'] == 'https://company.example/.well-known/poppy.json'
        reply = call('poppy_conversation', {'action': 'start', 'domain': domain, 'text': 'Where are your beans from?'})
        assert reply['success'] and not reply['needs_read']
        message = reply['reply']['events'][0]['message']
        assert message['text'] == 'Our beans come from Colombia.'
        assert message['source_url'] == 'https://company.example/beans'
        assert call('poppy_conversation', {'action': 'discard', 'session': reply['session']})['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()
