import asyncio
import dataclasses
import json
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_agent import DiscoveryError


def _write_private_key(tmp_path, content, name="key.pem"):
    key_dir = tmp_path / "private_keys"
    key_dir.mkdir(mode=0o700, exist_ok=True)
    key_dir.chmod(0o700)
    key_path = key_dir / name
    key_path.write_bytes(content if isinstance(content, bytes) else content.encode())
    key_path.chmod(0o600)
    return key_path


def _wrap_state(conversation, **overrides):
    from poppy_hermes.host import _ConversationState, _current_scope_key, _remote_policy_key
    fields = {f.name: getattr(conversation, f.name) for f in dataclasses.fields(_ConversationState)
              if f.name != "conversation" and hasattr(conversation, f.name)}
    fields.setdefault("scope_owner", _current_scope_key())
    fields.setdefault("remote_policy", _remote_policy_key("POPPY_CONVERSATION_DESTINATIONS"))
    fields.update(overrides)
    return _ConversationState(conversation=conversation, **fields)


def _session_ctx(*, platform="local", key="local:test", profile="default"):
    from types import SimpleNamespace
    class Context:
        profile_name = profile
        def __init__(self):
            self.tools = {}
            self.sessions = SimpleNamespace(identity=lambda: {"platform": platform, "key": key, "origin": None})
        def session_surface(self): return "gateway"
        def in_delegated_child(self): return False
        def fork_origin(self): return ""
        def register_tool(self, **kwargs): self.tools[kwargs["name"]] = kwargs
    return Context()


def test_installed_entry_point_registers_all_tools():
    from importlib.metadata import entry_points

    entry = next(ep for ep in entry_points(group="hermes_agent.plugins") if ep.name == "poppy")
    tools = {}

    class Context:
        def register_tool(self, **kwargs):
            tools[kwargs["name"]] = kwargs

    entry.load()(Context())
    assert set(tools) == {"poppy_discover", "poppy_search", "poppy_conversation", "poppy_catalog", "poppy_api", "poppy_mcp", "poppy_ask"}
    for tool_name, tool in tools.items():
        assert tool["schema"]["parameters"].get("additionalProperties") is False, f"{tool_name} missing additionalProperties: False"
    assert "anyOf" not in tools["poppy_search"]["schema"]["parameters"]
    description = tools["poppy_discover"]["schema"]["description"]
    for text in ("do NOT call tools",
                 "poppy-hermes-auth disconnect DOMAIN",
                 "poppy-hermes-auth status DOMAIN",
                 "retry disconnect if cleanup pending",
                 "poppy-hermes-auth forget DOMAIN",
                 "cite source_url"):
        assert text in description
    # Enforce runtime context-window budget on Hermes tool descriptions.
    total_desc_bytes = sum(
        len(t["schema"]["description"].encode())
        + sum(len(v.get("description", "").encode()) for v in t["schema"]["parameters"]["properties"].values())
        for t in tools.values()
    )
    assert total_desc_bytes <= 3200, f"Hermes tool descriptions grew to {total_desc_bytes}B (budget 3200B)"



def test_installed_hermes_requires_current_sdk():
    from importlib.metadata import requires, version
    from packaging.requirements import Requirement

    dependency = next(Requirement(item) for item in requires("poppy-hermes")
                      if Requirement(item).name == "poppy-agent")
    assert "0.0.9" not in dependency.specifier
    assert "0.2.0" not in dependency.specifier
    assert version("poppy-agent") in dependency.specifier


def test_hermes_session_can_read_after_receipt_and_freezes_after_unknown(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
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
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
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


@pytest.mark.parametrize('followup', [False, True])
def test_retry_message_reuses_original_sdk_request(monkeypatch, followup):
    import httpx
    import poppy_agent
    import poppy_hermes as module
    import poppy_hermes.host as hermes
    from types import SimpleNamespace
    from poppy_agent.conversation import Signer
    key = ec.generate_private_key(ec.SECP256R1())
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setattr(hermes, '_identity', lambda domain: ('https://agent.example/client', Signer(key, 'key'), pairwise, None))
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'domain': 'example.com'}, 'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url): pass
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    calls = []
    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'conversation_id': 'cnv', 'cursor': 'cursor-2', 'events': [], 'working': False, 'has_more': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
        calls.append((request.url.path, str(request.url.query), json.loads(request.content)))
        if len(calls) == (2 if followup else 1):
            raise httpx.ReadTimeout('lost', request=request)
        return httpx.Response(202 if request.url.path.endswith('/messages') else 201, json={
            'conversation_id': 'cnv', 'cursor': 'cursor-1', 'events': [], 'working': False, 'has_more': False,
            'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    host = hermes.Host()
    monkeypatch.setattr(module, 'Host', lambda **kw: host)
    ctx = _session_ctx()
    module.register(ctx)
    tool = ctx.tools['poppy_conversation']
    def call(**params): return json.loads(tool['handler'](params, session_id='test-sid'))
    try:
        first = call(action='start', domain='example.com', text='hello')
        handle = first['session']
        outcome = call(action='send', session=handle, text='follow-up') if followup else first
        assert outcome['error'] == 'outcome_unknown'
        for extra in ({'text': 'changed'}, {'domain': 'other.example'}, {'wait': 0}, {'message_id': 'other'}, {'retry': True}):
            assert call(action='retry_message', session=handle, **extra)['error'] == 'invalid_input'
        if followup:
            assert call(action='read', session=handle)['success']
        original = calls[-1]
        assert call(action='retry_message', session=handle)['success']
        assert calls[-1] == original
        assert call(action='retry_message', session=handle)['error'] == 'no_uncertain_message'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('changed', [False, True])
def test_message_retry_coverage_review_binds_original_message(monkeypatch, changed):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    class Page:
        events = []
        working = False
        has_more = False
        def model_dump(self, **kwargs): return {'events': []}
    class Conversation:
        sid = 'sid'
        cursor = None
        uncertain_message_id = 'original-id'
        uncertain_text = 'original task'
        uncertain_handoff = None
        coverage = {'excluded_tasks': [{'task': 'another task'}]}
        calls = 0
        async def retry_message(self):
            self.calls += 1
            if self.calls == 1: raise ProtocolError('review', code='coverage_required')
            self.uncertain_message_id = None
            return Page()
        def approve_task_coverage(self, callback, *, task):
            assert task == 'original task' and callback(self.coverage)
    conversation = Conversation()
    def approve(task, coverage):
        assert task == 'original task'
        if changed: conversation.uncertain_message_id = 'different-id'
        return True
    host = hermes.Host(authorize_coverage=approve)
    host.sessions['handle'] = _wrap_state(conversation)
    try:
        pending = host.call('retry_message', session='handle')
        assert pending['error'] == 'coverage_review_required' and pending['task'] == 'original task'
        result = host.call('execute', session='handle')
        if changed:
            assert result['error'] == 'coverage_review_stale' and conversation.calls == 1
        else:
            assert result['success'] and conversation.calls == 2
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_message_retry_rate_limit_and_undeliverable_reply(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import RetryLater
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    class Page:
        events = []
        working = False
        has_more = False
        def model_dump(self, **kwargs): return {'text': 'x' * 16001}
    class Conversation:
        cursor = 'before'
        uncertain_message_id = 'id'
        uncertain_text = 'original'
        uncertain_handoff = None
        calls = 0
        async def retry_message(self):
            self.calls += 1
            if self.calls == 1: raise RetryLater(30)
            self.uncertain_message_id = None
            self.cursor = 'after'
            return Page()
        def discard_pending_events(self): self.discarded = True
    conversation = Conversation()
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(conversation)
    try:
        limited = host.call('retry_message', session='handle')
        assert limited['error'] == 'retry_later' and limited['retry_after'] == 30
        assert conversation.uncertain_message_id == 'id' and conversation.calls == 1
        assert host.call('retry_message', session='handle')['error'] == 'response_too_large'
        assert host.sessions['handle'].output_pending and conversation.cursor == 'before' and conversation.discarded
        assert host.call('retry_message', session='handle')['error'] == 'response_unavailable'
        assert conversation.calls == 2
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('action,operation', [('handoff', 'request'), ('cancel_handoff', 'cancel')])
def test_handoff_requires_explicit_same_action_retry(monkeypatch, action, operation):
    import poppy_hermes as module
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import HandoffOutcomeUnknown, RetryLater
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'example.com')
    calls = []
    class Page:
        events = []
        working = False
        has_more = False
        def model_dump(self, **kwargs): return {'events': [], 'handoff': 'pending', 'responder': 'agent'}
    class Conversation:
        company_host = 'example.com'
        conversation_id = 'conversation'
        cursor = None
        uncertain_handoff = None
        async def request_handoff(self, *, request_id=None): return await self.act('request', request_id)
        async def cancel_handoff(self, *, request_id=None): return await self.act('cancel', request_id)
        async def act(self, kind, request_id):
            calls.append((kind, request_id))
            if len(calls) == 1:
                self.uncertain_handoff = (kind, 'original-id')
                raise HandoffOutcomeUnknown(kind, 'original-id')
            if len(calls) == 2:
                raise RetryLater(30)
            self.uncertain_handoff = None
        async def read_events(self, **kwargs): return Page()
        async def __aexit__(self, *args): pass
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(Conversation())
    monkeypatch.setattr(module, 'Host', lambda **kw: host)
    ctx = _session_ctx()
    module.register(ctx)
    handler = ctx.tools['poppy_conversation']['handler']
    def call(**params): return json.loads(handler({'session': 'handle', **params}, session_id='test-sid'))
    try:
        assert call(action=action, text='not allowed')['error'] == 'invalid_input'
        assert call(action=action, retry=True)['error'] == 'no_uncertain_handoff'
        outcome = call(action=action)
        assert outcome['error'] == 'handoff_outcome_unknown' and outcome['action'] == action
        assert 'original-id' not in json.dumps(outcome)
        assert call(action=action)['error'] == 'handoff_outcome_unknown'
        other = 'cancel_handoff' if action == 'handoff' else 'handoff'
        assert call(action=other, retry=True)['error'] == 'handoff_outcome_unknown'
        assert call(action='read')['reply']['responder'] == 'agent'
        assert len(calls) == 1
        limited = call(action=action, retry=True)
        assert limited['error'] == 'retry_later' and limited['retry_after'] == 30
        assert host.sessions['handle'].conversation.uncertain_handoff == (operation, 'original-id')
        accepted = call(action=action, retry=True)
        assert accepted['handoff_request_accepted'] and accepted['needs_read']
        assert calls == [(operation, None), (operation, 'original-id'), (operation, 'original-id')]
        assert call(action='read')['reply']['handoff'] == 'pending'
        host.sessions['handle'].conversation.uncertain_handoff = (operation, 'new-id')
        discarded = call(action='discard')
        assert discarded['success'] and 'remains unknown' in discarded['message']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_handoff_retry_survives_coverage_review(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'example.com')
    class Conversation:
        company_host = 'example.com'
        sid = 'sid'
        coverage = {'excluded_tasks': [{'task': 'other'}]}
        uncertain_handoff = ('request', 'original-id')
        calls = []
        async def request_handoff(self, *, request_id=None):
            self.calls.append(request_id)
            if len(self.calls) == 1:
                raise ProtocolError('review', code='coverage_required')
            self.uncertain_handoff = None
        def approve_task_coverage(self, callback, *, task): assert callback(self.coverage)
    host = hermes.Host(authorize_coverage=lambda *args: True)
    host.sessions['handle'] = _wrap_state(Conversation())
    try:
        assert host.call('handoff', session='handle', retry=True)['error'] == 'coverage_review_required'
        result = host.call('execute', session='handle')
        assert result['handoff_request_accepted'] and result['needs_read']
        assert host.sessions['handle'].conversation.calls == ['original-id', 'original-id']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_handoff_review_rejects_changed_uncertain_id(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'example.com')
    class Conversation:
        company_host = 'example.com'
        sid = 'sid'
        coverage = {'excluded_tasks': [{'task': 'other'}]}
        uncertain_handoff = ('request', 'original-id')
        async def request_handoff(self, *, request_id=None):
            raise ProtocolError('review', code='coverage_required')
        def approve_task_coverage(self, *args, **kwargs): pytest.fail('stale review must not authorize')
    conversation = Conversation()
    def approve(*args):
        conversation.uncertain_handoff = ('request', 'changed-id')
        return True
    host = hermes.Host(authorize_coverage=approve)
    host.sessions['handle'] = _wrap_state(conversation)
    try:
        assert host.call('handoff', session='handle', retry=True)['error'] == 'coverage_review_required'
        assert host.call('execute', session='handle')['error'] == 'coverage_review_stale'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_read_coverage_review_can_continue_while_handoff_unknown(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    class Page:
        events = []
        working = False
        has_more = False
        def model_dump(self, **kwargs): return {'events': []}
    class Conversation:
        sid = 'sid'
        cursor = None
        conversation_id = 'conversation'
        coverage = {'excluded_tasks': [{'task': 'other'}]}
        uncertain_handoff = ('request', 'original-id')
        calls = 0
        async def read_events(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise ProtocolError('review', code='coverage_required')
            return Page()
        def approve_task_coverage(self, callback, *, task): assert callback(self.coverage)
    host = hermes.Host(authorize_coverage=lambda *args: True)
    host.sessions['handle'] = _wrap_state(Conversation())
    try:
        assert host.call('read', session='handle')['error'] == 'coverage_review_required'
        assert host.call('execute', session='handle')['success']
        assert host.sessions['handle'].conversation.uncertain_handoff == ('request', 'original-id')
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('policy', ['', 'other.example', '*.example.com', 'example.com,', 'example.com,*.evil'])
def test_handoff_policy_fails_closed_even_on_retry(monkeypatch, policy):
    import poppy_hermes.host as hermes
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', policy)
    class Conversation:
        company_host = 'example.com'
        uncertain_handoff = ('request', 'original-id')
        async def request_handoff(self, **kwargs): pytest.fail('unauthorized handoff sent')
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(Conversation())
    try:
        for retry in (False, True):
            assert host.call('handoff', session='handle', domain='other.example', retry=retry)['error'] == 'handoff_not_authorized'
        assert host.sessions['handle'].conversation.uncertain_handoff == ('request', 'original-id')
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_handoff_policy_uses_verified_exact_company_host(monkeypatch):
    import poppy_hermes.host as hermes
    from types import SimpleNamespace
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'EXAMPLE.COM.')
    assert hermes._handoff_authorized(SimpleNamespace(company_host='example.com'))
    assert not hermes._handoff_authorized(SimpleNamespace(company_host='sub.example.com'))
    assert not hermes._handoff_authorized(SimpleNamespace(domain='example.com'))


def test_api_reads_skill_only_from_prepared_session_and_redacts_failures(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.api as api
    from poppy_agent.conversation import ProtocolError, RetryLater
    host = api.APIHost()
    calls = []
    class Session:
        async def read_skill(self, name):
            calls.append(name)
            if name == 'bad':
                raise ProtocolError('https://secret.example/token')
            if name == 'limited':
                raise RetryLater(30)
            return '🦊' * (3000 if name == 'large' else 2000)
        async def __aexit__(self, *args): pass
    from poppy_hermes.host import _current_scope_key, _remote_policy_key
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    host.sessions['prepared'] = (Session(), object(), None, _current_scope_key(), _remote_policy_key('POPPY_API_DESTINATIONS'))
    monkeypatch.setattr(api, 'APIHost', lambda **kw: host)
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    tool = ctx.tools['poppy_api']
    try:
        assert 'read_skill' in tool['schema']['parameters']['properties']['action']['enum']
        assert calls == []
        handler = tool['handler']
        assert json.loads(handler({'action': 'read_skill', 'session': 'missing', 'skill_name': 'guide'}))['error'] == 'unknown_session'
        assert json.loads(handler({'action': 'read_skill', 'session': 'prepared'}))['error'] == 'invalid_input'
        encoded = handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'guide'})
        result = json.loads(encoded)
        assert result['success'] and result['company_guidance'] == '🦊' * 2000
        assert len(encoded) < 30000 and 'does not authorize' in result['message']
        oversized = json.loads(handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'large'}))
        assert oversized['error'] == 'skill_response_too_large' and 'company_guidance' not in oversized
        failed = handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'bad'})
        assert json.loads(failed)['error'] == 'skill_read_failed' and 'secret' not in failed
        limited = json.loads(handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'limited'}))
        assert limited['error'] == 'retry_later' and limited['retry_after'] == 30
        assert calls == ['guide', 'large', 'bad', 'limited']
        assert json.loads(handler({'action': 'discard', 'session': 'prepared'}))['success']
        assert json.loads(handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'guide'}))['error'] == 'unknown_session'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_skills_does_not_load_openapi(monkeypatch):
    import poppy_hermes.api as api
    calls = []
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('client', 'signer', 'pairwise', None))
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'skill_index': {'skills': [{'name': 'guide'}]}}
        async def read_skill(self, name):
            calls.append(name)
            return 'Company guidance'
    monkeypatch.setattr(api, 'SignedOutSession', Session)
    async def no_openapi(*args, **kwargs):
        raise AssertionError('OpenAPI must not be fetched')
    monkeypatch.setattr(api.ReadOnlyAPI, 'load', no_openapi)
    host = api.APIHost()
    try:
        prepared = host.call('prepare_skills', domain='example.com')
        assert prepared['success'] and calls == [] and 'operations' not in prepared
        session = prepared['session']
        assert host.call('get', session=session, operation_id='read')['error'] == 'api_not_prepared'
        assert host.call('read_skill', session=session, skill_name='guide')['company_guidance'] == 'Company guidance'
        assert calls == ['guide']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_page_tool_enforces_operator_urls_and_bounds_output(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.api as api
    from poppy_agent import DiscoveryError
    from poppy_agent.conversation import ProtocolError, RetryLater
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('client', 'signer', 'pairwise', None))
    calls = []
    class Session:
        company_host = 'example.com'
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'excluded_tasks': []}
        async def read_page(self, url, *, authorize_page):
            calls.append(url)
            if not authorize_page(url): raise DiscoveryError('url_not_authorized', 'secret')
            if url.endswith('/redirect') and not authorize_page('https://cdn.example/page'):
                raise DiscoveryError('url_not_authorized', 'secret')
            if url.endswith('/limited'): raise RetryLater(30)
            if url.endswith('/coverage'): raise ProtocolError('secret', code='coverage_required')
            if url.endswith('/large'):
                error = ProtocolError('secret', code='coverage_required')
                error.task_coverage = {'excluded_tasks': [{'task': 'x' * 30000}]}
                raise error
            text = '' if url.endswith('/empty') else '🌎' * 10000
            return {'url': url, 'title': 'Help', 'text': text, 'truncated': False}
    monkeypatch.setattr(api, 'SignedOutSession', Session)
    async def no_openapi(*args, **kwargs): raise AssertionError('unexpected OpenAPI fetch')
    monkeypatch.setattr(api.ReadOnlyAPI, 'load', no_openapi)
    host = api.APIHost()
    monkeypatch.setattr(api, 'APIHost', lambda **kw: host)
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools['poppy_api']['handler']
    def call(**kwargs): return json.loads(handler(kwargs))
    try:
        assert call(action='prepare_page', domain='example.com', extra=True)['error'] == 'invalid_input'
        prepared = call(action='prepare_page', domain='example.com')
        assert prepared['success'] and calls == []
        session = prepared['session']
        assert call(action='read_page', session=session, url='https://example.com/help', extra=True)['error'] == 'invalid_input'
        assert calls == []
        assert call(action='read_page', session=session, url='https://example.com/help')['error'] == 'page_not_authorized'
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', '{invalid')
        assert call(action='read_page', session=session, url='https://example.com/help')['error'] == 'page_not_authorized'
        urls = ['https://example.com/help', 'https://example.com/redirect', 'https://example.com/empty', 'https://example.com/limited', 'https://example.com/coverage', 'https://example.com/large']
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': urls}))
        result = call(action='read_page', session=session, url=urls[0])
        assert result['success'] and result['page']['text'] and result['page']['truncated']
        assert len(json.dumps(result, ensure_ascii=True).encode()) <= 30000
        assert result['content_state'] == 'available' and 'Untrusted' in result['message']
        assert call(action='read_page', session=session, url=urls[1])['error'] == 'page_not_authorized'
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': urls + ['https://cdn.example/page']}))
        assert call(action='read_page', session=session, url=urls[1])['success']
        assert call(action='read_page', session=session, url=urls[2])['content_state'] == 'no_static_content'
        limited = call(action='read_page', session=session, url=urls[3])
        assert limited['error'] == 'retry_later' and limited['retry_after'] == 30
        held = call(action='read_page', session=session, url=urls[4])
        assert held['error'] == 'coverage_required'
        assert held['next_action'] == {'tool': 'poppy_api', 'action': 'prepare_page', 'domain': 'example.com'}
        assert 'review' in held['message']
        large = call(action='read_page', session=session, url=urls[5])
        assert large['error'] == 'coverage_required' and 'task_coverage' not in large
        assert 'exceeds the response limit' in large['message']
        assert call(action='discard', session=session)['success']
        assert call(action='read_page', session=session, url=urls[0])['error'] == 'unknown_session'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_page_common_argument_shapes_are_actionable(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.api as api
    calls = []
    host = api.APIHost()
    class FakeAPI:
        def call(self, action, **kwargs):
            calls.append((action, kwargs))
            return {'success': True, 'session': 's'}
    monkeypatch.setattr(api, 'APIHost', lambda **kw: FakeAPI())
    host.close()
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools['poppy_api']['handler']
    article = 'https://company.example/help/returns'
    for params in ({'action': 'prepare_page', 'domain': 'company.example', 'url': article},
                   {'action': 'prepare_page', 'url': article},
                   {'action': 'prepare_page', 'domain': 'company.example'}):
        assert json.loads(handler(params))['success']
        assert calls[-1][1]['domain'] == 'company.example' and 'url' not in calls[-1][1]
    for params in ({'action': 'prepare_page', 'domain': 'other.example', 'url': article},
                   {'action': 'prepare_page', 'url': 'http://company.example/help'},
                   {'action': 'prepare_page', 'url': 'https://company.example/help?secret=1'},
                   {'action': 'prepare_page', 'url': article, 'extra': True}):
        result = json.loads(handler(params))
        assert result['error'] == 'invalid_input' and result['example']['action'] == 'prepare_page'
    assert len(calls) == 3
    invalid = json.loads(handler({'action': 'read_page', 'url': article}))
    assert invalid['example']['action'] == 'read_page'


@pytest.mark.parametrize('identity', [False, True])
def test_prepare_page_unsupported_protocol_before_identity_guidance(monkeypatch, identity):
    import poppy_agent
    import poppy_hermes.api as api
    from types import SimpleNamespace
    company = SimpleNamespace(protocol_version='0.4')
    monkeypatch.setattr(api, 'identity_configured', lambda: identity)
    async def discover(domain): return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('client', 'signer', 'pairwise', None))
    class Session:
        def __init__(self, *args, **kwargs): self.company = company
        async def __aenter__(self): raise ValueError('unsupported')
    monkeypatch.setattr(api, 'SignedOutSession', Session)
    host = api.APIHost()
    try:
        assert host.call('prepare_page', domain='example.com')['error'] == 'unsupported_protocol'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_page_tool_uses_signed_session_for_nonbrowser_page(monkeypatch):
    import httpx
    import poppy_agent.session as sdk
    import poppy_hermes.api as api
    from poppy_agent.conversation import Signer
    from types import SimpleNamespace
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    key = ec.generate_private_key(ec.SECP256R1())
    async def pairwise(issuer): return 'user'
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('https://agent.example/client', Signer(key, 'key'), pairwise, None))
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
                              source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
                              document={'web': {'disabled': True}, 'tasks': {'endpoint': 'https://example.com/tasks'}}, issuer_metadata=None)
    async def discover(domain): return company
    async def safe(url): pass
    monkeypatch.setattr(sdk, 'discover_async', discover)
    monkeypatch.setattr(sdk, '_assert_safe_url', safe)
    monkeypatch.setattr(sdk, '_rate_limited', lambda *args: 0)
    seen = []
    def handler(request):
        seen.append(request)
        if request.url.path == '/tasks': return httpx.Response(200, json={'excluded_tasks': []})
        return httpx.Response(200, headers={'content-type': 'text/html'}, content=b'<title>Help</title><p>Public instructions</p>')
    monkeypatch.setattr(sdk, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': ['https://example.com/help']}))
    host = api.APIHost()
    try:
        prepared = host.call('prepare_page', domain='example.com')
        assert prepared['success'] and [r.url.path for r in seen] == ['/tasks']
        page = host.call('read_page', session=prepared['session'], url='https://example.com/help')
        assert page['page']['text'] == 'Public instructions'
        assert 'poppy-session' in seen[-1].headers and 'authorization' not in seen[-1].headers
        assert host.call('discard', session=prepared['session'])['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_missing_identity_guidance_across_tools(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_hermes.api import APIHost
    from poppy_hermes.mcp import MCPHost
    for name in ('POPPY_SINGLE_USER', 'POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.delenv(name, raising=False)
    host, api, mcp = hermes.Host(), APIHost(), MCPHost()
    try:
        results = [host.call('start', domain='example.com', text='hello'),
                   host.catalog('example.com', 'shoe'), api.call('prepare', domain='example.com'),
                   mcp.call('prepare', domain='example.com', task='find details')]
        for result in results:
            assert result['error'] == 'identity_not_configured'
            assert 'POPPY_SINGLE_USER=1' in result['missing_configuration']
            assert 'POPPY_KEY_PATH' in result['missing_configuration']
            assert 'gateway' in result['message']
        assert 'POPPY_UCP_PROFILE_URL' in results[1]['missing_configuration']
        assert 'POPPY_UCP_PROFILE_URL' not in results[0]['missing_configuration']
    finally:
        for instance in (host, api, mcp):
            instance.loop.call_soon_threadsafe(instance.loop.stop)


def test_conversation_denial_only_reports_pre_send_during_startup(monkeypatch):
    import poppy_hermes.host as hermes
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(hermes, '_identity', lambda *args: ('client', 'signer', 'pairwise', None))
    sent = []
    class Conversation:
        async def __aenter__(self):
            raise DiscoveryError('url_not_authorized', 'https://secret.example/token')
        def __init__(self, *args, **kwargs): pass
        async def send(self, *args, **kwargs): sent.append(True)
    monkeypatch.setattr(hermes, 'SignedOutConversation', Conversation)
    host = hermes.Host()
    try:
        result = host.call('start', domain='example.com', text='hello')
        assert result['error'] == 'conversation_failed' and result['reason'] == 'destination_not_authorized'
        assert 'before sending' in result['message'] and not sent
        assert 'secret.example' not in json.dumps(result)
        async def enter(self): return self
        async def send(self, *args, **kwargs):
            raise DiscoveryError('url_not_authorized', 'secret')
        monkeypatch.setattr(Conversation, '__aenter__', enter)
        monkeypatch.setattr(Conversation, 'send', send)
        later = host.call('start', domain='example.com', text='hello')
        assert later['error'] == 'conversation_failed' and 'reason' not in later
        assert 'before sending' not in later['message']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_destination_policy_comes_from_operator_environment(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as hermes

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client.json',
                        'POPPY_KEY_PATH': str(key_path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'user',
                        'POPPY_STATE_DIR': str(tmp_path / 'state'),
                        'POPPY_CONVERSATION_DESTINATIONS': 'example.com=api.example.net'}.items():
        monkeypatch.setenv(name, value)
    policies = []
    class Conversation:
        cursor = None
        def __init__(self, *args, **kwargs):
            policies.append(kwargs['authorize_destination'])
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def send(self, text, **kwargs):
            class Reply:
                events, working, has_more = [], False, False
                def model_dump(self, **kwargs):
                    return {'events': []}
            return Reply()
    monkeypatch.setattr(hermes, 'SignedOutConversation', Conversation)
    host = hermes.Host()
    try:
        assert host.call('start', domain='example.com', text='hello')['success']
        assert policies[0]('https://api.example.net/conversations') is True
        assert policies[0]('https://api.example.net.evil.test/conversations') is False
        monkeypatch.setenv('POPPY_CONVERSATION_DESTINATIONS', 'other.example=api.example.net')
        assert host.call('start', domain='example.com', text='hello')['success']
        assert policies[1] is None
        monkeypatch.delenv('POPPY_CONVERSATION_DESTINATIONS')
        assert host.call('start', domain='example.com', text='hello')['success']
        assert policies[2] is None
    finally:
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
    host.sessions["session"] = _wrap_state(conversation)
    assert host.call("read", session="session")["error"] == "response_too_large"
    assert conversation.cursor == "before"
    assert host.call("close", session="session")["error"] == "response_pending"
    assert host.call("send", session="session", text="next")["error"] == "response_unavailable"
    Page.events = [{"text": "small"}]
    assert host.call("read", session="session")["needs_read"] is True
    assert host.sessions["session"].output_pending is False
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
    host.sessions["session"] = _wrap_state(conversation)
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
        host.sessions['session'] = _wrap_state(Conversation())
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
    host.sessions['session'] = _wrap_state(Conversation())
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
        async def call_locked(action, *, domain=None, text=None, session=None, retry=False):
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


def test_hermes_search_uses_profile_scoped_configuration(monkeypatch):
    import sys
    import types
    import poppy_hermes as module

    scope = types.ModuleType("agent.secret_scope")
    scope.get_secret = lambda name: "https://profile.example" if name == "POPPY_SEARCH_URL" else None
    monkeypatch.setitem(sys.modules, "agent", types.ModuleType("agent"))
    monkeypatch.setitem(sys.modules, "agent.secret_scope", scope)
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://other-profile.example")
    assert module._search_url() == "https://profile.example"
    scope.get_secret = lambda name: None
    assert module._search_url() is None


def test_hermes_empty_search_guides_retry_and_unverified_sites(monkeypatch):
    import poppy_hermes as module
    class Context:
        def register_tool(self, **kwargs):
            if kwargs["name"] == "poppy_search":
                self.search = kwargs["handler"]
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv("POPPY_SEARCH_URL", "http://localhost")
    monkeypatch.setattr(module, "search", lambda *args, **kwargs: {"results": []})
    result = json.loads(ctx.search({"query": "lodging"}))
    assert result["success"] and not result["results"]
    assert "Retry once" in result["guidance"]
    assert "only" in result["guidance"].lower() and "unverified" in result["guidance"]
    later_page = json.loads(ctx.search({"query": "lodging", "offset": 5}))
    assert later_page["success"] and not later_page["results"]
    assert "guidance" not in later_page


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
        organization={"name": "Example", "domain": "example.com"}, source_url="https://example.com/.well-known/poppy.json", protocol_version="0.4",
        interfaces={"agent": {"protocols": [{"type": "ucp", "description": "Product questions"}]}, "apis": [{"type": "mcp", "description": "Catalog"}], "web": {"disabled": True}},
        document={"extensions": {"ucp": [{"version": "1"}]}}))
    data = json.loads(ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"}))
    assert data["interfaces"] == {"conversation_protocols": ["ucp"], "api_types": ["mcp"], "openapi": [], "web_advertised": True, "web_disabled": True, "web_unscoped": False, "browser_mode": "disabled", "hermes_browser_join_implemented": False}
    assert data["agent_protocols"][0]["description"] == "Product questions"
    assert data["apis"][0] == {"type": "mcp", "description": "Catalog"}
    assert data["extensions"] == [{"name": "ucp", "versions": ["1"]}]
    assert data["poppy_conversation_supported"] is False
    assert data["interface_access"] == "not_checked"


@pytest.mark.parametrize(('version', 'tasks', 'expected'), [
    ('1.0', {'endpoint': 'https://example.com/tasks'}, True),
    ('0.4', {'endpoint': 'https://example.com/tasks'}, False),
    ('1.0', None, False), ('1.0', {}, False), ('1.0', {'endpoint': '/tasks'}, False),
    ('1.0', {'endpoint': 'https://user:pass@example.com/tasks'}, False),
    ('1.0', {'endpoint': 'https://example.com:99999/tasks'}, False),
])
def test_discovery_routes_only_advertised_valid_task_endpoint(monkeypatch, version, tasks, expected):
    import poppy_hermes as module
    from poppy_agent import DiscoveryResult
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    document = {'organization': {'domain': 'example.com'}, 'tasks': tasks}
    result = DiscoveryResult('example.com', 'https://example.com/.well-known/poppy.json', version,
                             {'name': 'Example', 'domain': 'example.com'}, {'apis': []}, document)
    seen = []
    monkeypatch.setattr(module, 'discover', lambda domain: seen.append(domain) or result)
    payload = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))
    assert seen == ['example.com']
    assert ('task_coverage' in payload) is expected
    if expected:
        assert payload['task_coverage']['next_action'] == {'tool': 'poppy_api', 'action': 'prepare_skills', 'domain': 'example.com'}
        assert 'unknown' in payload['task_coverage']['message']
        assert 'https://example.com/tasks' not in json.dumps(payload)


@pytest.mark.parametrize('version', ['0.4', '1.0'])
@pytest.mark.parametrize(('web', 'advertised', 'mode'), [
    (None, False, 'ordinary_signed_out'),
    ({}, True, 'ordinary_signed_out'),
    ({'disabled': True}, True, 'disabled'),
    ({'browser_session_endpoint': 'https://example.com/join'}, True, 'join_required'),
])
def test_hermes_discovery_browser_mode(monkeypatch, version, web, advertised, mode):
    import json
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    interfaces = {} if web is None else {'web': web}
    monkeypatch.setattr(module, 'discover', lambda _: SimpleNamespace(
        organization={'name': 'Example', 'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
        protocol_version=version, interfaces=interfaces, document={}))
    result = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))['interfaces']
    assert result['web_advertised'] is advertised
    assert result['browser_mode'] == mode
    assert result['hermes_browser_join_implemented'] is False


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


@pytest.mark.parametrize('limit', [1, 2])
def test_hermes_search_rejects_oversized_first_result(monkeypatch, limit):
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs['handler']
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    monkeypatch.setattr(module, 'search', lambda *a, **kw: {'results': [
        {'domain': 'large.example', 'description': 'x' * 17000}, {'domain': 'small.example'}][:limit]})
    result = json.loads(ctx.tools['poppy_search']({'query': 'coffee', 'limit': limit}))
    assert result['error'] == 'search_result_too_large' and not result['success']
    assert 'next_offset' not in result


def test_catalog_uses_operator_identity_and_separate_destination_policy(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as hermes

    key = ec.generate_private_key(ec.SECP256R1())
    path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client.json',
                        'POPPY_KEY_PATH': str(path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'user',
                        'POPPY_STATE_DIR': str(tmp_path / 'state'), 'POPPY_UCP_PROFILE_URL': 'https://agent.example/.well-known/ucp',
                        'POPPY_CONVERSATION_DESTINATIONS': 'shop.example=conversation.example',
                        'POPPY_CATALOG_DESTINATIONS': 'shop.example=catalog.example'}.items():
        monkeypatch.setenv(name, value)
    calls = []
    async def search(domain, query, **kwargs):
        calls.append((domain, query, kwargs, await kwargs['pairwise_user_id']('issuer')))
        return {'products': [{'name': 'shoe'}]}
    monkeypatch.setattr(hermes, 'search_catalog', search)
    host = hermes.Host()
    try:
        assert host.catalog('shop.example', 'shoe')['success']
        assert host.catalog('shop.example', 'shoe')['success']
        _, _, kwargs, first_id = calls[0]
        assert calls[1][3] == first_id
        assert kwargs['client_id'] == 'https://agent.example/client.json'
        assert kwargs['platform_profile_url'] == 'https://agent.example/.well-known/ucp'
        assert kwargs['authorize_destination']('https://catalog.example/mcp')
        assert not kwargs['authorize_destination']('https://conversation.example/mcp')
        assert not kwargs['authorize_destination']('https://catalog.example.evil/mcp')
        monkeypatch.delenv('POPPY_CATALOG_DESTINATIONS')
        assert host.catalog('shop.example', 'shoe')['success']
        assert calls[-1][2]['authorize_destination'] is None
        monkeypatch.delenv('POPPY_SINGLE_USER')
        assert host.catalog('shop.example', 'shoe')['error'] == 'identity_not_configured'
        assert len(calls) == 3
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_catalog_tool_bounds_output_and_model_inputs(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.host as hermes
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs['handler']
    ctx = Context()
    module.register(ctx)
    calls = []
    class FakeCatalogHost:
        def catalog(self, *args):
            calls.append(args)
            return {'success': True}
    monkeypatch.setattr(module, 'Host', lambda **kw: FakeCatalogHost())
    handler = ctx.tools['poppy_catalog']
    assert json.loads(handler({'domain': 'shop.example', 'query': 'shoes', 'client_id': 'attacker'}))['success']
    assert calls == [('shop.example', 'shoes')]
    assert json.loads(handler({'domain': 'shop.example', 'query': ''}))['error'] == 'invalid_input'

    async def search(*args, **kwargs): return {'products': ['x' * 16000]}
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        assert host.catalog('shop.example', 'shoes')['error'] == 'response_too_large'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize("delay,expected", [(2.2, 3), (float("inf"), None)])
def test_catalog_preserves_rate_limit(monkeypatch, delay, expected):
    import poppy_hermes.host as hermes
    async def search(*args, **kwargs):
        raise hermes.RetryLater(delay)
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        assert host.catalog('shop.example', 'shoes') == {'success': False, 'error': 'retry_later', 'retry_after': expected}
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_catalog_truncates_complete_products_preserving_messages_and_actions(monkeypatch):
    import poppy_hermes.host as hermes
    result = {'ucp': {'version': '2026-08-25'}, 'messages': [{'content': 'Check availability'}],
              'actions': [{'type': 'review'}], 'next_cursor': 'upstream-next', 'products': [{'id': str(i), 'description': 'x' * 8500} for i in range(10)]}
    async def search(*args, **kwargs): return result
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        output = host.catalog('shop.example', 'socks')
        assert output['success'] and output['products_truncated']
        assert output['result']['products'] == result['products'][:1]
        assert output['result']['messages'] == result['messages']
        assert output['result']['actions'] == result['actions']
        assert 'cannot be retrieved' in output['message']
        assert output['result']['next_cursor'] == 'upstream-next'
        assert len(json.dumps(output, ensure_ascii=True)) <= 16000
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_search_forwards_and_reports_agent_protocol(monkeypatch):
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    calls = []
    monkeypatch.setattr(module, 'search', lambda query, **kwargs: calls.append(kwargs) or {
        'results': [], 'applied_filters': {'agent_protocol': 'ucp'}})
    tool = ctx.tools['poppy_search']
    assert 'agent_protocol' in tool['schema']['parameters']['properties']
    result = json.loads(tool['handler']({'query': 'coffee', 'agent_protocol': 'ucp'}))
    assert calls[0]['agent_protocol'] == 'ucp'
    assert result['applied_filters'] == {'agent_protocol': 'ucp'}


def test_hermes_search_uses_sdk_validation(monkeypatch):
    import httpx
    import poppy_hermes as module
    from poppy_agent.search import search
    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'results': [], 'applied_filters': {'agent_protocol': 'ucp'}})
    monkeypatch.setattr(module, 'search', lambda *args, **kwargs: search(*args, **kwargs, transport=httpx.MockTransport(handler)))
    tool = ctx.tools['poppy_search']
    assert 'anyOf' not in tool['schema']['parameters']
    assert tool['schema']['parameters']['additionalProperties'] is False
    assert 'Provide query, agent_protocol, or both.' in tool['schema']['description']
    result = json.loads(tool['handler']({'agent_protocol': 'ucp', 'offset': 2}))
    assert result['success'] and result['applied_filters'] == {'agent_protocol': 'ucp'}
    assert 'q' not in requests[0].url.params and requests[0].url.params['offset'] == '2'
    assert json.loads(tool['handler']({}))['error'] == 'search_failed'
    for query, message in (('x' * 201, '200 characters'), (' '.join(['word'] * 33), '32 words')):
        result = json.loads(tool['handler']({'query': query}))
        assert result['error'] == 'search_failed' and message in result['message']
    assert len(requests) == 1


def test_pairwise_database_contention_does_not_block_host_loop(monkeypatch, tmp_path):
    import concurrent.futures
    import sqlite3
    import threading
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as hermes

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    state = tmp_path / 'state'
    state.mkdir(mode=0o700)
    db = state / 'pairwise.sqlite3'
    db.touch(mode=0o600)
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/agent.json',
                        'POPPY_KEY_PATH': str(key_path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'local-user',
                        'POPPY_STATE_DIR': str(state)}.items():
        monkeypatch.setenv(name, value)
    entered = threading.Event()
    store_id = hermes._pairwise_user_id

    def notify_when_storing(*args):
        entered.set()
        return store_id(*args)

    monkeypatch.setattr(hermes, '_pairwise_user_id', notify_when_storing)
    ids = []
    class Conversation:
        def __init__(self, *args, pairwise_user_id, **kwargs):
            self.pairwise = pairwise_user_id
        async def __aenter__(self):
            ids.append(await self.pairwise('https://company.example'))
            return self
        async def send(self, *args, **kwargs):
            class Reply:
                def model_dump(self, **kwargs):
                    return {}
            return Reply()
    monkeypatch.setattr(hermes, 'SignedOutConversation', Conversation)
    host = hermes.Host()
    connection = sqlite3.connect(db)
    connection.execute('BEGIN EXCLUSIVE')
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            starts = [executor.submit(host.call, 'start', domain='company.example', text='hello') for _ in range(2)]
            assert entered.wait(2)
            async def progress():
                return 'progress'
            assert asyncio.run_coroutine_threadsafe(progress(), host.loop).result(timeout=1) == 'progress'
            connection.commit()
            assert all(start.result(timeout=5)['success'] for start in starts)
        assert ids[0] == ids[1] and ids[0] != 'local-user'
        assert hermes._pairwise_user_id(db, 'local-user', 'https://company.example') == ids[0]
        assert db.stat().st_mode & 0o077 == 0 and state.stat().st_mode & 0o077 == 0
    finally:
        connection.close()
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize("status,delay,expected", [(429, 12, 'retry_later'), (429, None, 'retry_later'), (503, 12, 'catalog_failed')])
def test_catalog_maps_discovery_rate_limit_without_exposing_errors(monkeypatch, status, delay, expected):
    import poppy_hermes.host as hermes
    async def search(*args, **kwargs):
        raise DiscoveryError('remote_error', 'secret business detail', status_code=status, retry_after=delay)
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        output = host.catalog('shop.example', 'shoes')
        assert output['error'] == expected
        assert 'secret' not in json.dumps(output)
        if status == 429:
            assert output['retry_after'] == delay
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_api_host_surfaces_coverage_before_dispatch_and_bounds_response(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from poppy_hermes import api as module

    seen = []
    class Session:
        def __init__(self, *args, **kwargs):
            assert kwargs['allow_legacy_openapi'] is True
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            seen.append('discard')
        async def task_coverage(self):
            seen.append('coverage')
            return {'excluded_tasks': [{'task': 'Purchase'}]}
    class API:
        @classmethod
        async def load(cls, session, **kwargs):
            seen.append('load')
            return cls()
        def operations(self):
            return [{'operation_id': 'browse'}]
        async def get(self, operation_id, parameters, **kwargs):
            seen.append((operation_id, parameters))
            return SimpleNamespace(status_code=200, data={'results': [{'name': 'x' * 1000} for _ in range(100)]})
    for key in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(module, '_identity', lambda domain, **kwargs: ('id', None, 'user', None))
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'ReadOnlyAPI', API)
    host = module.APIHost()
    prepared = host.call('prepare', domain='example.com')
    assert prepared['task_coverage']['excluded_tasks'][0]['task'] == 'Purchase'
    assert seen == ['coverage', 'load']
    result = host.call('get', session=prepared['session'], operation_id='browse', parameters={})
    assert result['success'] and result['truncated'] and len(result['data']['results']) == 4
    assert host.call('discard', session=prepared['session'])['success']
    assert seen[-1] == 'discard'


def test_api_host_explicitly_proceeds_after_unavailable_coverage(monkeypatch):
    from poppy_agent.conversation import ProtocolError
    from poppy_hermes import api as module
    class Session:
        def __init__(self, *args, **kwargs): self.allowed = False
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): raise ProtocolError('unavailable', code='coverage_unavailable')
        def continue_without_task_coverage(self): self.allowed = True
    class API:
        @classmethod
        async def load(cls, session, **kwargs):
            result = cls()
            result.session = session
            return result
        def operations(self): return [{'operation_id': 'browse'}]
        async def get(self, *args, **kwargs):
            if not self.session.allowed: raise ProtocolError('coverage required', code='coverage_required')
            from types import SimpleNamespace
            return SimpleNamespace(status_code=200, data={'ok': True})
    for key in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(module, '_identity', lambda domain, **kwargs: ('id', None, 'user', None))
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'ReadOnlyAPI', API)
    host = module.APIHost()
    prepared = host.call('prepare', domain='example.com')
    assert prepared['coverage_state'] == 'unavailable'
    handle = prepared['session']
    assert host.call('get', session=handle, operation_id='browse')['error'] == 'coverage_required'
    assert host.call('proceed_without_coverage', session=handle)['coverage_state'] == 'unavailable'
    assert host.call('get', session=handle, operation_id='browse')['success']


@pytest.mark.parametrize("version,protocols,supported", [
    ("1.0", [{"type": "ucp"}], False),
    ("1.0", [], False),
    ("1.0", [{"type": "poppy", "access": "signed_in"}], False),
    ("0.4", [{"type": "poppy"}], False),
    ("1.0", [{"type": "poppy", "access": "signed_out"}], True),
])
def test_conversation_start_routes_only_supported_protocol(monkeypatch, version, protocols, supported):
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = _session_ctx()
    module.register(ctx)
    company = SimpleNamespace(protocol_version=version, interfaces={"agent": {"protocols": protocols}})
    monkeypatch.setattr(module, "discover", lambda domain: company)
    calls = []
    class FakeHost:
        def call(self, action, **kwargs):
            calls.append(((action,), kwargs))
            return {"success": True}
    monkeypatch.setattr(module, "Host", lambda **kw: FakeHost())
    result = json.loads(ctx.tools["poppy_conversation"]["handler"]({"action": "start", "domain": "example.com", "text": "hello"}, session_id="test-sid"))
    assert bool(calls) is supported
    assert result["success"] is supported
    if not supported:
        assert result["error"] == "unsupported_conversation"


def test_discovery_limits_untrusted_descriptions(monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    protocols = [{"type": "ucp", "description": "x" * 5000}] * 100
    monkeypatch.setattr(module, "discover", lambda domain: SimpleNamespace(
        organization={"name": "Example", "domain": "example.com"}, source_url="https://example.com/.well-known/poppy.json",
        protocol_version="1.0", interfaces={"agent": {"protocols": protocols}}, document={"extensions": {}}))
    data = json.loads(ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"}))
    assert len(data["agent_protocols"]) == 20
    assert len(data["agent_protocols"][0]["description"]) == 500


def test_tool_routing_hides_unconfigured_directory(monkeypatch):
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    search_tool = ctx.tools["poppy_search"]
    monkeypatch.delenv("POPPY_SEARCH_URL", raising=False)
    assert search_tool["check_fn"]() is False
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://index.example")
    assert search_tool["check_fn"]() is True
    assert "not products" in search_tool["schema"]["description"]
    assert "do not claim Poppy support" in search_tool["schema"]["description"]
    assert "retry once with a few distinctive terms" in search_tool["schema"]["parameters"]["properties"]["query"]["description"]
    assert "poppy_catalog" in ctx.tools["poppy_discover"]["schema"]["description"]
    assert "poppy_catalog" in ctx.tools
    assert "not UCP Ask or MCP" in ctx.tools["poppy_conversation"]["schema"]["description"]


@pytest.mark.parametrize('kind,expected,calls', [('supported', None, 1), ('ucp', 'unsupported_conversation', 1), ('limit', 'session_limit', 0)])
def test_configured_start_discovers_once_through_sdk(monkeypatch, tmp_path, kind, expected, calls):
    from types import SimpleNamespace
    import httpx
    import poppy_agent
    import poppy_hermes as module
    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/agent.json',
                        'POPPY_KEY_PATH': str(key_path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'local',
                        'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(name, value)
    discoveries = []
    async def discover(domain):
        discoveries.append(domain)
        protocol = 'ucp' if kind == 'ucp' else 'poppy'
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'domain': 'example.com'},
            'agent': {'protocols': [{'type': protocol, 'endpoint': 'https://example.com/conversations'}]}})
    async def safe_url(url):
        pass
    def handler(request):
        return httpx.Response(201, json={'conversation_id': 'cnv', 'cursor': None, 'events': [], 'has_more': False,
                                         'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe_url)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(module, 'discover', lambda domain: pytest.fail('unexpected adapter discovery'))
    host = hermes.Host()
    monkeypatch.setattr(module, 'Host', lambda **kw: host)
    if kind == 'limit':
        host.sessions.update({str(i): object() for i in range(32)})
    ctx = _session_ctx()
    module.register(ctx)
    try:
        result = json.loads(ctx.tools['poppy_conversation']['handler']({'action': 'start', 'domain': 'example.com', 'text': 'hello'}, session_id='test-sid'))
        assert result.get('error') == expected
        assert len(discoveries) == calls
        if kind == 'supported':
            assert result['success']
            assert json.loads(ctx.tools['poppy_conversation']['handler']({'action': 'discard', 'session': result['session']}, session_id='test-sid'))['success']

    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_conversation_coverage_requires_review_before_execute(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(hermes, '_identity', lambda domain: ('client', 'signer', 'user', None))
    calls = []
    class Conversation:
        coverage = {'excluded_tasks': [{'task': 'Close account'}], 'skill_index': {'skills': [{'name': 'guide'}]}}
        sid = 'original'
        uncertain_message_id = None
        cursor = None
        approved = False
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def approve_task_coverage(self, callback, *, task):
            assert callback(self.coverage) is True and task == 'Find opening hours'
            self.approved = True
        async def send(self, text, wait):
            if not self.approved:
                raise ProtocolError('review', status_code=400, code='coverage_required')
            calls.append(text)
            class Reply:
                def model_dump(self, **kwargs): return {}
            return Reply()
    monkeypatch.setattr(hermes, 'SignedOutConversation', Conversation)
    decision = [False]
    host = hermes.Host()
    try:
        pending = host.call('start', domain='example.com', text='Find opening hours')
        assert pending['error'] == 'coverage_review_required'
        assert 'prepare_skills' in pending['skill_guidance'] and 'differ between sessions' in pending['skill_guidance']
        assert pending['task_coverage']['excluded_tasks'][0]['task'] == 'Close account'
        assert calls == []
        assert host.call('execute', session=pending['session'])['error'] == 'coverage_authorization_unavailable'
        host.authorize_coverage = lambda task, coverage: decision[0] and task == 'Find opening hours'
        assert host.call('execute', session=pending['session'])['error'] == 'coverage_not_authorized'
        assert calls == []
        decision[0] = True
        result = host.call('execute', session=pending['session'])
        assert result['success'] and calls == ['Find opening hours']
        assert host.call('execute', session=pending['session'])['error'] == 'no_pending_coverage'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_conversation_skill_hint_preserves_near_limit_coverage(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    class Conversation:
        sid = 'sid'
        cursor = None
        uncertain_message_id = None
        coverage = {'skill_index': {'skills': []}, 'text': 'x' * 15630}
        async def send(self, *args, **kwargs):
            raise ProtocolError('review', code='coverage_required')
    host = hermes.Host()
    host.sessions['session'] = _wrap_state(Conversation())
    try:
        result = host.call('send', session='session', text='test')
        assert result['error'] == 'coverage_review_required'
        assert len(json.dumps(result, ensure_ascii=True)) <= 16000
        assert 'skill_guidance' not in result
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_conversation_review_is_delivered_current_and_replaced(monkeypatch):
    import poppy_hermes.host as hermes
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(hermes, '_identity', lambda domain: ('client', 'signer', 'user', None))
    class Conversation:
        sid = 'first'
        coverage = {'excluded_tasks': [{'task': 'x' * 16000}]}
        uncertain_message_id = cursor = None
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def approve_task_coverage(self, callback, *, task): raise AssertionError('unexpected approval')
        async def send(self, text, wait):
            raise ProtocolError('review', status_code=400, code='coverage_required')
    monkeypatch.setattr(hermes, 'SignedOutConversation', Conversation)
    host = hermes.Host(authorize_coverage=lambda *_: True)
    try:
        result = host.call('start', domain='example.com', text='first task')
        handle = result['session']
        assert result['error'] == 'coverage_too_large'
        assert host.call('execute', session=handle)['error'] == 'no_pending_coverage'
        conversation = host.sessions[handle].conversation
        conversation.coverage = {'excluded_tasks': [{'task': 'Close account'}]}
        assert host.call('send', session=handle, text='first task')['error'] == 'coverage_review_required'
        conversation.sid = 'second'
        assert host.call('execute', session=handle)['error'] == 'coverage_review_stale'
        assert host.call('send', session=handle, text='second task')['error'] == 'coverage_review_required'
        conversation.coverage['excluded_tasks'][0]['task'] = 'Change account'
        assert host.call('execute', session=handle)['error'] == 'coverage_review_stale'
        assert host.call('send', session=handle, text='callback task')['error'] == 'coverage_review_required'
        def change_sid(*_):
            conversation.sid = 'third'
            return True
        host.authorize_coverage = change_sid
        assert host.call('execute', session=handle)['error'] == 'coverage_review_stale'
        host.authorize_coverage = lambda *_: True
        assert host.call('send', session=handle, text='third task')['error'] == 'coverage_review_required'
        conversation.coverage = {'excluded_tasks': [{'task': 'x' * 16000}]}
        assert host.call('send', session=handle, text='new task')['error'] == 'coverage_too_large'
        assert host.call('execute', session=handle)['error'] == 'no_pending_coverage'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize(('name', 'version', 'auth', 'grants', 'expected'), [
    ('Holla', '1.0', {'disabled': True}, None, (None, None, True)),
    ('Stacktree', '1.0', {}, ['refresh_token', 'authorization_code', 'urn:ietf:params:oauth:grant-type:device_code'], (True, True, True)),
    ('Himalayas', '1.0', {}, ['refresh_token', 'authorization_code'], (True, False, True)),
    ('Unknown', '1.0', {}, None, (None, None, True)),
    ('Legacy', '0.4', {}, ['refresh_token', 'authorization_code'], (True, False, False)),
])
def test_discovery_reports_sign_in_capabilities_without_urls(monkeypatch, name, version, auth, grants, expected):
    import json
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    metadata = None if grants is None else {'issuer': 'https://issuer.example', 'grant_types_supported': grants,
                                             'authorization_endpoint': 'https://issuer.example/secret-url'}
    result = SimpleNamespace(organization={'name': name, 'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
        protocol_version=version, interfaces={'web': {}}, document={'auth': auth},
        identifier='https://issuer.example', issuer_metadata=metadata)
    monkeypatch.setattr(module, 'discover', lambda domain: result)
    raw = ctx.tools['poppy_discover']['handler']({'domain': 'example.com'})
    data = json.loads(raw)['sign_in']
    assert (data['direct']['advertised'], data['device']['advertised'], data['poppy_1x']) == expected
    assert data['sign_in_disabled'] is (name == 'Holla')
    if name == 'Holla':
        assert data['direct']['enabled'] is False and data['device']['enabled'] is False
    else:
        assert data['direct']['enabled'] == data['direct']['advertised']
        assert data['device']['enabled'] == data['device']['advertised']
    assert data['direct']['sdk_flow_implemented'] and data['device']['sdk_flow_implemented']
    assert data['direct']['hermes_operator_flow_implemented'] and data['device']['hermes_operator_flow_implemented']
    assert data['account_authorization'] == 'not_checked'
    assert 'issuer.example' not in raw and 'secret-url' not in raw


def test_discovery_scope_metadata_is_bounded_and_not_authorization(monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    company = SimpleNamespace(organization={'name': 'Cliffside', 'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', protocol_version='1.0', interfaces={},
        document={'auth': {'scopes': {'orders:read': 'Read orders', 'x' * 201: 'invalid',
                                       'profile': 'a' * 501, **{f'scope{i}': 'description' for i in range(20)}}}},
        identifier='https://issuer.example', issuer_metadata={'issuer': 'https://issuer.example',
            'scopes_supported': ['orders:read', 'bad scope', 'y' * 201] + ['other'] * 20})
    monkeypatch.setattr(module, 'discover', lambda _: company)
    data = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))['sign_in']
    assert data['scope_descriptions'][0] == {'name': 'orders:read', 'description': 'Read orders', 'description_truncated': False}
    assert data['scope_descriptions'][1]['description_truncated'] and len(data['scope_descriptions'][1]['description']) == 500
    assert data['scope_descriptions_incomplete'] and data['issuer_scopes_incomplete']
    assert data['issuer_scopes_supported'][0] == 'orders:read' and 'bad scope' not in data['issuer_scopes_supported']
    assert all(len(item['name']) <= 200 for item in data['scope_descriptions'])
    assert data['account_authorization'] == 'not_checked'
    company.issuer_metadata['issuer'] = 'https://other.example'
    data = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))['sign_in']
    assert data['issuer_scopes_supported'] is None
    company.document['auth']['scopes'] = {}
    assert module._sign_in_capabilities(company)['scope_descriptions'] == []
    company.document['auth']['scopes'] = 'invalid'
    assert module._sign_in_capabilities(company)['scope_descriptions'] is None


def test_discover_surfaces_session_access_resource_scopes_scope_hints_and_web_unscoped(monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    company = SimpleNamespace(
        organization={'name': 'Shop', 'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json',
        protocol_version='1.0',
        interfaces={
            'agent': {'protocols': [
                {'type': 'poppy', 'description': 'Support', 'access': 'session'},
                {'type': 'poppy', 'description': 'Private', 'access': 'signed_in'},
                {'type': 'poppy', 'description': 'Legacy', 'access': 'signed_out'},
            ]},
            'web': {'unscoped': True, 'browser_session_endpoint': 'https://example.com/join'},
        },
        document={'auth': {'scope_hints': {
            'orders:read': {'changes': 'none', 'personal_data': True, 'extra': 'ignored'},
            'orders:future': {'changes': 'custom_level', 'personal_data': False},
            'bad scope': {'changes': 'none', 'personal_data': False},
            'bad': {'changes': 'none', 'personal_data': 'yes'},
        }}},
        identifier='https://issuer.example',
        issuer_metadata={'issuer': 'https://issuer.example', 'grant_types_supported': ['refresh_token']},
        protected_resource_metadata={'resource': 'https://example.com', 'scopes_supported': ['orders:read', 'bad scope']},
    )
    monkeypatch.setattr(module, 'discover', lambda _: company)
    data = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))
    assert data['agent_protocols'][0]['access'] == 'session'
    assert data['agent_protocols'][1]['access'] == 'signed_in'
    assert data['agent_protocols'][2]['access'] is None
    assert data['interfaces']['web_unscoped'] is True
    assert data['sign_in']['resource_scopes_supported'] == ['orders:read']
    assert data['sign_in']['resource_scopes_incomplete'] is True
    assert data['sign_in']['scope_hints'] == {
        'orders:read': {'changes': 'none', 'personal_data': True},
        'orders:future': {'changes': 'irreversible', 'personal_data': False},
    }
    assert data['sign_in']['scope_hints_incomplete'] is True
    many = {f's{i}': {'changes': 'none', 'personal_data': False} for i in range(25)}
    hints, incomplete = module._normalize_scope_hints(many)
    assert len(hints) == 20 and incomplete is True
    company.protected_resource_metadata = {'resource': 'https://other.example', 'scopes_supported': ['orders:read']}
    assert module._sign_in_capabilities(company)['resource_scopes_supported'] is None


def test_sign_in_capabilities_ignore_unverified_issuer_and_preserve_disabled():
    from types import SimpleNamespace
    from poppy_hermes import _sign_in_capabilities
    company = SimpleNamespace(protocol_version='1.0', document={'auth': {}}, identifier='https://company.example',
                              issuer_metadata={'issuer': 'https://other.example', 'grant_types_supported': ['authorization_code']})
    value = _sign_in_capabilities(company)
    assert value['issuer_metadata_verified'] is False and value['direct']['advertised'] is None
    company.document['auth']['disabled'] = True
    company.issuer_metadata['issuer'] = company.identifier
    value = _sign_in_capabilities(company)
    assert value['direct']['advertised'] is True and value['direct']['enabled'] is False
    assert value['device']['advertised'] is False and value['device']['enabled'] is False


def test_api_inspection_tool_returns_published_scopes_without_identity(monkeypatch):
    from types import SimpleNamespace
    import poppy_agent
    import poppy_hermes as plugin
    import poppy_hermes.api as module

    company = SimpleNamespace(
        organization={'domain': 'stacktr.ee'}, source_url='https://stacktr.ee/.well-known/poppy.json',
        identifier='https://api.stacktr.ee', protocol_version='1.0',
        document={'auth': {}}, issuer_metadata={'issuer': 'https://api.stacktr.ee',
                                              'grant_types_supported': ['authorization_code']})
    async def discover(domain):
        assert domain == 'stacktr.ee'
        return company
    async def inspect(selected, *, api_index, operation_id, authorize_destination=None):
        assert selected is company and api_index == 0 and operation_id == 'getSitesByIdOrSlugActivity'
        assert authorize_destination is None
        return {'anonymous_operations': [], 'account_operations': [{'operation_id': operation_id,
                 'scope_options': [['sites:read']], 'other_auth_options_present': True}], 'truncated': False}
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(module.ReadOnlyAPI, 'inspect', inspect)
    monkeypatch.setattr(module, '_identity', lambda *args, **kwargs: pytest.fail('identity must not load'))
    monkeypatch.setattr(module, 'SignedOutSession', lambda *args, **kwargs: pytest.fail('session must not start'))
    monkeypatch.delenv('POPPY_API_DESTINATIONS', raising=False)
    for key in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.delenv(key, raising=False)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions, host.profile_name = asyncio.Lock(), {}, None
    host.call = lambda action, **kw: asyncio.run(host._call(action, **kw))
    monkeypatch.setattr(module, 'APIHost', lambda **kw: host)
    class Context:
        tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    context = Context()
    plugin.register(context)
    raw = context.tools['poppy_api']['handler']({'action': 'inspect', 'domain': 'stacktr.ee',
                                                  'operation_id': 'getSitesByIdOrSlugActivity'})
    result = json.loads(raw)
    assert result['success'] and result['sign_in']['account_authorization'] == 'not_checked'
    assert result['lookup_status'] == 'matched'
    assert 'inconclusive' in context.tools['poppy_api']['schema']['description']
    assert result['inspection']['account_operations'][0]['scope_options'] == [['sites:read']]
    assert result['inspection']['account_operations'][0]['other_auth_options_present']
    assert not result['inspection']['truncated'] and not host.sessions
    assert 'does not authorize' in result['message']


def test_api_inspection_preserves_truncation_and_invalid_input(monkeypatch):
    from types import SimpleNamespace
    import poppy_agent
    import poppy_hermes.api as module
    company = SimpleNamespace(organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
                              identifier='https://example.com', protocol_version='1.0', document={}, issuer_metadata=None)
    async def discover(domain): return company
    async def inspect(*args, **kwargs):
        return {'anonymous_operations': [], 'account_operations': [], 'truncated': True}
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(module.ReadOnlyAPI, 'inspect', inspect)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions = asyncio.Lock(), {}
    async def run():
        result = await host._call('inspect', domain='example.com', operation_id='unknown')
        assert result['success'] and result['inspection']['truncated'] is True
        assert result['lookup_status'] == 'inconclusive' and 'unsupported or omitted' in result['message']
        for args in ({'domain': ''}, {'domain': 'example.com', 'api_index': True},
                     {'domain': 'example.com', 'operation_id': ''}):
            assert (await host._call('inspect', **args))['error'] == 'invalid_input'
    asyncio.run(run())


def test_api_inspection_accepts_verified_discovery_redirect_without_operator_policy(monkeypatch):
    from types import SimpleNamespace
    import poppy_agent
    import poppy_hermes.api as module
    company = SimpleNamespace(organization={'domain': 'new.example'}, source_url='https://new.example/.well-known/poppy.json',
                              identifier='https://new.example', protocol_version='1.0', document={}, issuer_metadata=None)
    async def discover(domain): return company
    async def inspect(*args, **kwargs):
        assert kwargs.get('authorize_destination') is None
        return {'anonymous_operations': [], 'account_operations': [], 'truncated': False}
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(module.ReadOnlyAPI, 'inspect', inspect)
    monkeypatch.delenv('POPPY_API_DESTINATIONS', raising=False)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions = asyncio.Lock(), {}
    async def run():
        result = await host._call('inspect', domain='old.example')
        assert result['success'] and result['domain'] == 'new.example'
    asyncio.run(run())


@pytest.mark.parametrize("version", ["0.4", "1.0"])
@pytest.mark.parametrize('method,security', [
    ('post', None),
    ('get', [{'apiKey': []}]),
])
def test_exact_inspection_missing_supported_operation_is_inconclusive(monkeypatch, method, security, version):
    from types import SimpleNamespace
    import poppy_agent
    import poppy_agent.openapi as sdk
    import poppy_hermes.api as module
    company = SimpleNamespace(organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
                              identifier='https://example.com', protocol_version=version, issuer_metadata=None,
                              document={'apis': [{'type': 'openapi', 'url': 'https://example.com/schema'}]})
    descriptor = {'openapi': '3.1.0', 'paths': {'/action': {method: {'operationId': 'doAction', 'security': security}}}}
    async def discover(_): return company
    async def fetch(*args, **kwargs): return descriptor, 'https://example.com/schema'
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(sdk, '_fetch', fetch)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions = asyncio.Lock(), {}
    async def run():
        result = await host._call('inspect', domain='example.com', operation_id='doAction')
        assert result['success'] and result['lookup_status'] == 'inconclusive'
        assert result['inspection']['anonymous_operations'] == []
        assert result['inspection']['account_operations'] == []
        assert 'unsupported or omitted' in result['message']
    asyncio.run(run())


@pytest.mark.parametrize(('version', 'document', 'expected'), [
    ('0.4', {}, 'unsupported_protocol'),
    ('1.0', {}, 'coverage_not_advertised'),
    ('1.0', {'tasks': {'endpoint': 'https://user:secret@example.com/tasks'}}, 'invalid_tasks_endpoint'),
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}, 'identity_not_configured'),
])
def test_prepare_skills_without_identity_checks_public_route(monkeypatch, version, document, expected):
    import poppy_agent
    import poppy_hermes.api as api
    from types import SimpleNamespace
    calls = []
    async def discover(domain):
        calls.append(domain)
        return SimpleNamespace(protocol_version=version, document=document)
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(api, 'identity_configured', lambda: False)
    monkeypatch.setattr(api, 'identity_error', lambda: {'success': False, 'error': 'identity_not_configured'})
    monkeypatch.setattr(api, 'SignedOutSession', lambda *a, **kw: pytest.fail('must not create session'))
    host = api.APIHost()
    try:
        result = host.call('prepare_skills', domain='example.com')
        assert result['error'] == expected and calls == ['example.com']
        assert 'secret' not in json.dumps(result) and not host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_skills_without_identity_discovery_failure_is_inconclusive(monkeypatch):
    import poppy_agent
    import poppy_hermes.api as api
    async def discover(domain): raise ValueError('secret')
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(api, 'identity_configured', lambda: False)
    host = api.APIHost()
    try:
        result = host.call('prepare_skills', domain='example.com')
        assert result['error'] == 'discovery_failed' and 'unknown' in result['message']
        assert 'secret' not in json.dumps(result) and not host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_skills_configured_unsupported_version_uses_session_discovery(monkeypatch):
    import poppy_agent.session as session_module
    import poppy_hermes.api as api
    from types import SimpleNamespace
    seen = []
    async def discover(domain):
        seen.append(domain)
        return SimpleNamespace(protocol_version='0.4')
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    monkeypatch.setattr(api, '_identity', lambda *a, **kw: ('https://agent.example/client', None, 'user', None))
    host = api.APIHost()
    try:
        result = host.call('prepare_skills', domain='example.com')
        assert result['error'] == 'unsupported_protocol'
        assert seen == ['example.com'] and not host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_private_continuation_requires_delivered_event_and_parks_handle(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as host_module
    from poppy_hermes.continuation import claim
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client',
                        'POPPY_KEY_PATH': str(key_path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'user',
                        'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(name, value)
    class Page:
        working = False
        has_more = False
        events = [{'id': 'ev1', 'type': 'authorization', 'scope': 'orders:read', 'error': 'insufficient_scope'}]
        def model_dump(self, **kwargs): return {'events': self.events, 'working': False, 'has_more': False}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain = domain
            self.cursor = 'cur1'
            self.conversation_id = 'cnv'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name': 'Example'}, document={'auth': {'scopes': {'orders:read': 'Read orders'}}})
            self.acked = False
        async def __aenter__(self): return self
        async def __aexit__(self, *_): self.closed = True
        async def send(self, text, **kwargs): return Page()
        def acknowledge_events(self): self.acked = True
        def export_checkpoint(self):
            assert self.acked
            return {'conversation_id': 'private-cid', 'cursor': self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        start = host.call('start', domain='example.com', text='Where is my order?')
        assert start['success'] and 'do not resend' in start['message'].lower()
        session = start['session']
        assert host.call('send', session=session, text='Where is my order?')['error'] == 'message_already_accepted'
        result = host.call('continue_privately', session=session)
        assert result['success'] and result['command'] == f"poppy-hermes-auth continue-conversation example.com --reference {result['reference']}"
        assert 'private-cid' not in json.dumps(result)
        assert host.call('read', session=session)['error'] == 'unknown_session'
        with claim('example.com', result['reference']) as item:
            assert item.data['checkpoint']['conversation_id'] == 'private-cid'
            assert item.data['authorization']['task'] == 'Where is my order?'
            assert item.data['authorization']['scope_descriptions'] == {'orders:read': 'Read orders'}
            item.update({**item.data, 'account_key': 'test-account'})
        with claim('example.com', result['reference']) as item:
            assert item.data['account_key'] == 'test-account'
            item.consume()
        with pytest.raises(ValueError):
            with claim('example.com', result['reference']): pass
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_receipts_bind_identity_expire_and_updates_survive_exception(monkeypatch, tmp_path):
    import sqlite3
    from poppy_hermes.continuation import save, claim
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client',
                        'POPPY_USER_ID': 'one', 'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(name, value)
    ref = save('example.com', {'cursor': 'private'}, {'scope': 'orders:read'})
    with pytest.raises(RuntimeError):
        with claim('example.com', ref) as item:
            item.update({**item.data, 'account_key': 'bound'})
            raise RuntimeError('process interrupted')
    with claim('example.com', ref) as item:
        assert item.data['account_key'] == 'bound'
    monkeypatch.setenv('POPPY_USER_ID', 'two')
    with pytest.raises(ValueError):
        with claim('example.com', ref): pass
    monkeypatch.setenv('POPPY_USER_ID', 'one')
    with sqlite3.connect(tmp_path / 'state' / 'continuations.sqlite3') as db:
        db.execute('UPDATE receipts SET expires = 0')
    with pytest.raises(ValueError):
        with claim('example.com', ref): pass


@pytest.mark.parametrize('error,working,has_more', [('new_error', True, True), ('insufficient_scope', False, False)])
def test_private_handoff_unknown_error_and_incomplete_page(monkeypatch, tmp_path, error, working, has_more):
    from types import SimpleNamespace
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as host_module
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(key_path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        events = [{'id':'event', 'type':'authorization', 'error':error, 'scope':'orders:read'}]
        def __init__(self): self.working, self.has_more = working, has_more
        def model_dump(self, **kwargs): return {'events':self.events, 'working':working, 'has_more':has_more}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.cursor = domain, 'cursor'
            self.conversation_id = 'cnv'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs): return Page()
        def acknowledge_events(self): self.acked = True
        def export_checkpoint(self):
            assert self.acked
            return {'cursor':self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        response = host.call('start', domain='example.com', text='Track order')
        assert response['success'] and 'do not resend' in response['message'].lower()
        if error == 'new_error': assert 'unrecognized' in response['message']
        assert host.call('continue_privately', session=response['session'])['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_rejected_auth_challenge_never_creates_receipt_or_retries(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as host_module
    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(key_path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    calls = []
    class Conversation:
        def __init__(self, domain, **kwargs): self.domain = domain
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs):
            calls.append(text)
            raise ProtocolError('Rejected', status_code=401, code='invalid_token')
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        response = host.call('start', domain='example.com', text='Track order')
        assert response['error'] == 'invalid_token' and 'not a delivered authorization event' in response['message']
        assert host.call('continue_privately', session=response['session'])['error'] == 'no_delivered_authorization'
        assert calls == ['Track order']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('advance,closed', [(True, False), (False, True)])
def test_private_handoff_invalidated_after_conversation_progress(monkeypatch, tmp_path, advance, closed):
    from types import SimpleNamespace
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as host_module
    key = ec.generate_private_key(ec.SECP256R1())
    path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        working = has_more = False
        def __init__(self, events, closed=False): self.events, self.closed = events, closed
        def model_dump(self, **kwargs): return {'events':self.events, 'closed':self.closed}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.conversation_id, self.cursor = domain, 'cnv', 'cur1'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs):
            return Page([{'id':'event','type':'authorization','error':'insufficient_scope','scope':'orders:read'}])
        async def read_events(self, **kwargs):
            if advance: self.cursor = 'cur2'
            return Page([], closed)
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor':self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        start = host.call('start', domain='example.com', text='Track order')
        assert host.call('read', session=start['session'])['success']
        assert host.call('continue_privately', session=start['session'])['error'] == 'no_delivered_authorization'
        assert not (tmp_path / 'state' / 'continuations.sqlite3').exists()
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_rejected_followup_preserves_delivered_authorization(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as host_module
    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        events = [{'id':'event','type':'authorization','error':'insufficient_scope','scope':'orders:read'}]
        working = has_more = False
        def model_dump(self, **kwargs): return {'events':self.events}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.conversation_id, self.cursor = domain, 'cnv', 'cur1'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs):
            if text == 'Other question': raise ProtocolError('rejected', code='invalid_token')
            return Page()
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor':self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        start = host.call('start', domain='example.com', text='Track order')
        assert host.call('send', session=start['session'], text='Other question')['error'] == 'invalid_token'
        assert host.call('continue_privately', session=start['session'])['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_closed_page_authorization_cannot_create_continuation(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from cryptography.hazmat.primitives import serialization
    import poppy_hermes.host as host_module
    key = ec.generate_private_key(ec.SECP256R1())
    path = _write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        working = has_more = False
        events = [{'id':'event','type':'authorization','error':'insufficient_scope','scope':'orders:read'}]
        def model_dump(self, **kwargs): return {'events':self.events, 'closed':True}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.conversation_id, self.cursor = domain, 'cnv', 'cur1'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs): return Page()
        def acknowledge_events(self): pass
        def export_checkpoint(self): pytest.fail('closed conversation must not export')
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        result = host.call('start', domain='example.com', text='Track order')
        assert result['success'] and result['reply']['closed'] is True
        assert host.call('continue_privately', session=result['session'])['error'] == 'no_delivered_authorization'
        assert not (tmp_path / 'state' / 'continuations.sqlite3').exists()
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.fixture
def local_coverage_host(monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes.host as module
    from poppy_agent.conversation import ProtocolError
    monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setattr(module, '_identity', lambda domain: ('client', 'signer', 'user', None))
    class Conversation:
        def __init__(self, *args, **kwargs):
            self.sid = 'sid'
            self.cursor = self.conversation_id = self.uncertain_message_id = self.uncertain_handoff = None
            self.endpoint = 'https://example.com/conversation'
            self.company = SimpleNamespace(organization={'name':'Example', 'domain':'example.com'})
            self.coverage = {'excluded_tasks':[{'task':'Account closure', 'alternative':{'instructions':'Phone support'}}]}
            self.approved = None
            self.sent = []
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        def approve_task_coverage(self, callback, *, task):
            assert callback(self.coverage) is True
            self.approved = task
        async def send(self, text, wait):
            if self.approved != text:
                raise ProtocolError('review', code='coverage_required')
            self.sent.append(text)
            class Reply:
                def model_dump(self, **kwargs): return {}
            return Reply()
        async def read_events(self, **kwargs):
            self.cursor = 'new_cursor'
            class Page:
                events = []
                working = has_more = False
                def model_dump(self, **kwargs): return {'events': []}
            return Page()
    monkeypatch.setattr(module, 'SignedOutConversation', Conversation)
    host = module.Host()
    yield host
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_local_review_confirms_one_original_request_and_not_model_visible(local_coverage_host):
    host = local_coverage_host
    origin = ('local:session', 'session-id')
    pending = host.call('start', domain='example.com', text='Check order', origin=origin)
    assert pending['error'] == 'coverage_review_required'
    assert 'confirmation_code' not in pending and not host.sessions[pending['session']].conversation.sent
    handle = pending['session']
    review = host.review(handle, None, origin=origin)
    assert review['review']['task'] == 'Check order'
    assert review['review']['coverage'] == pending['task_coverage']
    code = review['confirmation_code']
    assert host.review(handle, code, origin=origin)['success']
    assert not host.sessions[handle].conversation.sent
    assert host.call('execute', session=handle, origin=origin)['success']
    assert host.sessions[handle].conversation.sent == ['Check order']
    assert not host.review(handle, code, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    again = host.call('send', session=handle, text='Check order', origin=origin)
    assert not again['success'] and host.sessions[handle].conversation.sent == ['Check order']


@pytest.mark.parametrize('wrong', [None, ('local:other', 'session-id'), ('local:session', 'other-id')])
def test_local_review_rejects_wrong_origin_and_unconfirmed_execution(local_coverage_host, wrong):
    host, origin = local_coverage_host, ('local:session', 'session-id')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    assert not host.review(handle, None, origin=wrong)['success']
    assert not host.call('execute', session=handle, origin=wrong)['success']
    assert host.sessions[handle].conversation.sent == []


@pytest.mark.parametrize('change', ['sid', 'coverage', 'pending', 'same_pending', 'cursor', 'conversation_id'])
def test_local_review_does_not_execute_stale_snapshot(local_coverage_host, change):
    host, origin = local_coverage_host, ('local:session', 'session-id')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    state = host.sessions[handle]
    conversation = state.conversation
    if change == 'cursor':
        conversation.conversation_id = 'existing'
        assert host.call('send', session=handle, text='Check order', origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    if change == 'sid': conversation.sid = 'changed'
    if change == 'cursor':
        assert host.call('read', session=handle, origin=origin)['success']
    if change == 'conversation_id': conversation.conversation_id = 'new_conversation'
    if change == 'coverage': conversation.coverage['excluded_tasks'][0]['task'] = 'Changed'
    if change == 'pending': state.pending_coverage = ('send', 'Different', *state.pending_coverage[2:])
    if change == 'same_pending': state.pending_coverage = tuple(list(state.pending_coverage))
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert conversation.sent == []


def test_local_review_invalid_expired_and_replayed_codes(local_coverage_host, monkeypatch):
    import poppy_hermes.host as module
    host, origin = local_coverage_host, ('local:session', 'session-id')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    code = host.review(handle, None, origin=origin)['confirmation_code']
    assert not host.review(handle, 'wrong', origin=origin)['success']
    assert not host.review(handle, code, origin=origin)['success']
    code = host.review(handle, None, origin=origin)['confirmation_code']
    expiry = host.sessions[handle].local_coverage_review['expires']
    monkeypatch.setattr(module.time, 'monotonic', lambda: expiry + 1)
    assert not host.review(handle, code, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert host.sessions[handle].conversation.sent == []


def test_local_review_command_rejects_environment_only_and_other_surfaces(local_coverage_host, monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes as module
    host = local_coverage_host
    ident = {'platform': 'local', 'key': 'local:session', 'origin': None}
    delegated = {'child': False, 'fork': ''}
    class Context:
        profile_name = 'default'
        def __init__(self):
            self.tools, self.commands = {}, {}
            self.sessions = SimpleNamespace(identity=lambda: dict(ident))
        def session_surface(self): return 'gateway'
        def in_delegated_child(self): return delegated['child']
        def fork_origin(self): return delegated['fork']
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
        def register_command(self, name, handler, **kwargs): self.commands[name] = handler
    monkeypatch.setattr(module, 'Host', lambda **kw: host)
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setenv('HERMES_SESSION_ID', 'session-id')
    ctx = Context()
    module.register(ctx)
    command = ctx.commands['poppy-review']
    origin = ('local:session', 'session-id', 'default')
    handle = json.loads(ctx.tools['poppy_conversation']['handler'](
        {'action': 'start', 'domain': 'example.com', 'text': 'Check order'}, session_id='session-id'
    ))['session']
    source = SimpleNamespace(platform=SimpleNamespace(value='local'), profile='default')
    kwargs = dict(source=source, session_id='session-id', session_key='local:session', platform='local')
    remote_err = json.loads(command(handle, **{**kwargs, 'platform': 'telegram'}))
    assert not remote_err['success'] and 'messaging chats' in remote_err['message']
    assert not json.loads(command(handle, **{**kwargs, 'session_id': ''}))['success']
    assert not json.loads(command(handle, **{**kwargs, 'session_key': 'wrong'}))['success']
    remote_source = SimpleNamespace(platform=SimpleNamespace(value='telegram'), profile='')
    assert not json.loads(command(handle, **{**kwargs, 'source': remote_source}))['success']
    delegated['child'] = True
    assert not json.loads(command(handle, **kwargs))['success']
    delegated['child'] = False
    ident['platform'] = ''
    assert not json.loads(command(handle, **kwargs))['success']
    ident['platform'] = 'local'
    review = json.loads(command(handle, **kwargs))
    assert review['success'] and review['confirmation_code']
    assert host.sessions[handle].conversation.sent == []


def test_local_review_cannot_be_adopted_by_foreign_origin(local_coverage_host):
    host = local_coverage_host
    owner, foreign = ('local:owner', 'one', ''), ('local:foreign', 'two', '')
    handle = host.call('start', domain='example.com', text='Original', origin=owner)['session']
    result = host.call('send', session=handle, text='Original', origin=foreign)
    assert not result['success']
    assert not host.review(handle, None, origin=foreign)['success']
    assert host.review(handle, None, origin=owner)['success']
    assert host.sessions[handle].conversation.sent == []


def test_local_review_disabled_and_bounded_full_display(local_coverage_host, monkeypatch):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    monkeypatch.delenv('POPPY_LOCAL_COVERAGE_REVIEW')
    handle = host.call('start', domain='example.com', text='Check', origin=origin)['session']
    assert not host.review(handle, None, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    handle = host.call('start', domain='example.com', text='Fresh', origin=origin)['session']
    conversation = host.sessions[handle].conversation
    conversation.coverage = {'excluded_tasks':[{'task':'Unsafe\x1b[31m\nline'}]}
    assert host.call('send', session=handle, text='Next', origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    rendered = json.dumps(review, ensure_ascii=True)
    assert '\\u001b' in rendered and '\\n' in rendered
    assert review['review']['coverage'] == conversation.coverage
    conversation.company.organization['name'] = 'x' * 16000
    assert host.call('send', session=handle, text='Oversized', origin=origin)['error'] == 'coverage_review_required'
    assert host.review(handle, None, origin=origin)['error'] == 'coverage_review_too_large'
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert conversation.sent == []


def test_local_review_model_execute_without_confirmation_is_refused(local_coverage_host):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    pending = host.call('start', domain='example.com', text='Check order', origin=origin)
    assert 'confirmation_code' not in pending
    assert not host.call('execute', session=pending['session'], origin=origin)['success']
    assert host.sessions[pending['session']].conversation.sent == []


def _prepare_uncertain_retry(host, origin, *, followup=False):
    from poppy_agent.conversation import OutcomeUnknown
    handle = host.call('start', domain='example.com', text='Original request', origin=origin)['session']
    conversation = host.sessions[handle].conversation
    if followup:
        conversation.conversation_id = 'cnv'
        assert host.call('send', session=handle, text='Original request', origin=origin)['error'] == 'coverage_review_required'
    async def lose_response(text, wait):
        conversation.uncertain_message_id = 'original-id'
        conversation.uncertain_text = text
        conversation.uncertain_send_kind = ('agent', None, None)
        conversation.uncertain_endpoint = conversation.endpoint
        conversation.uncertain_cursor = 'cursor1' if followup else None
        conversation.uncertain_wait = wait
        raise OutcomeUnknown('original-id')
    conversation.send = lose_response
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert host.call('execute', session=handle, origin=origin)['error'] == 'outcome_unknown'
    conversation._account_tokens = None
    conversation.retried = []
    def retryable_message():
        if (not conversation.uncertain_message_id or conversation.uncertain_send_kind != ('agent', None, None)
                or conversation._account_tokens is not None or conversation.uncertain_endpoint != conversation.endpoint):
            return None
        return {'id': conversation.uncertain_message_id, 'text': conversation.uncertain_text,
                'destination': conversation.uncertain_endpoint + ('/' + conversation.conversation_id + '/messages' if conversation.conversation_id else ''),
                'cursor': conversation.uncertain_cursor, 'wait': conversation.uncertain_wait}
    conversation.retryable_message = retryable_message
    async def retry_message():
        conversation.retried.append((conversation.uncertain_message_id, conversation.uncertain_text,
                                     conversation.uncertain_endpoint, conversation.uncertain_cursor))
        conversation.uncertain_message_id = None
        class Page:
            events = []
            working = has_more = False
            def model_dump(self, **kwargs): return {'events': []}
        return Page()
    conversation.retry_message = retry_message
    return handle, conversation


@pytest.mark.parametrize('followup', [False, True])
def test_local_review_explicit_uncertain_retry_reuses_original(local_coverage_host, followup):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin, followup=followup)
    held = host.call('retry_message', session=handle, origin=origin)
    assert held['error'] == 'coverage_review_required' and not conversation.retried
    review = host.review(handle, None, origin=origin)
    assert review['success']
    details = review['review']
    assert details['operation'] == 'retry_message' and details['task'] == 'Original request'
    assert details['message_id'] == 'original-id' and details['request_cursor'] == ('cursor1' if followup else None)
    assert details['wait'] == 10
    assert details['destination'] == 'https://example.com/conversation' + ('/cnv/messages' if followup else '')
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert not conversation.retried
    assert host.call('execute', session=handle, origin=origin)['success']
    assert conversation.retried == [('original-id', 'Original request', 'https://example.com/conversation', 'cursor1' if followup else None)]
    assert not host.call('execute', session=handle, origin=origin)['success']


@pytest.mark.parametrize('drift', ['id', 'text', 'endpoint', 'cursor', 'wait'])
def test_local_review_uncertain_retry_snapshot_drift_is_refused(local_coverage_host, drift):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin, followup=True)
    assert host.call('retry_message', session=handle, origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    field = {'id':'uncertain_message_id', 'text':'uncertain_text', 'endpoint':'uncertain_endpoint',
             'cursor':'uncertain_cursor', 'wait':'uncertain_wait'}[drift]
    setattr(conversation, field, 9 if drift == 'wait' else 'changed')
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert not conversation.retried


@pytest.mark.parametrize('kind', ['missing', 'human', 'account'])
def test_local_review_uncertain_retry_cannot_authorize_other_sends(local_coverage_host, kind):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin)
    if kind == 'missing': conversation.uncertain_message_id = None
    if kind == 'human': conversation.uncertain_send_kind = ('human', None, None)
    if kind == 'account': conversation._account_tokens = object()
    host.call('retry_message', session=handle, origin=origin)
    assert not host.review(handle, None, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert not conversation.retried


def test_local_review_uncertain_retry_wrong_origin_cannot_confirm(local_coverage_host):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin)
    assert host.call('retry_message', session=handle, origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    assert not host.review(handle, review['confirmation_code'], origin=('other', 'other', ''))['success']
    assert not conversation.retried
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert host.call('execute', session=handle, origin=origin)['success']
    assert len(conversation.retried) == 1


def test_local_review_consumed_does_not_block_no_exclusion_handoff(local_coverage_host, monkeypatch):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert host.call('execute', session=handle, origin=origin)['success']
    conversation = host.sessions[handle].conversation
    conversation.coverage = {'excluded_tasks': []}
    conversation.company_host = 'example.com'
    calls = []
    async def handoff(*, request_id=None): calls.append(request_id)
    conversation.request_handoff = handoff
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'example.com')
    assert host.call('handoff', session=handle, origin=origin)['success']
    assert calls == [None]


@pytest.mark.parametrize('invited', [False, True])
def test_direct_receipt_protects_parent_until_terminal_and_refresh(monkeypatch, invited):
    import poppy_hermes.host as hermes
    import poppy_hermes.continuation as store
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    checkpoint = {'account_key': None, 'conversation_id': 'parent', 'client_id': 'client'}
    calls = []
    data = {'kind': 'direct', 'status': 'pending', 'parent_checkpoint': checkpoint, 'child_id': None}
    def save(domain, parent, invitation):
        calls.append((domain, parent, invitation))
        return 'reference'
    monkeypatch.setattr(store, 'save_direct', save)
    monkeypatch.setattr(store, 'get_direct', lambda *args: data)
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = 'cursor'
        parent_closed = False
        parent_has_more = False
        parent_working = False
        pending_coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None
        output_pending = False
        direct_invitation = {'id': 'event', 'reason': 'Please join'} if invited else None
        def export_checkpoint(self): return dict(checkpoint)
        async def read_events(self, **kwargs):
            return SimpleNamespace(events=[], working=False, has_more=False, closed=False,
                                   model_dump=lambda **kwargs: {'events': [], 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
    from types import SimpleNamespace
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(Parent())
    try:
        result = host.call('talk_directly', session='handle')
        assert result['success'] and result['reference'] == 'reference'
        assert calls[0][2] == ({'id': 'event', 'reason': 'Please join'} if invited else None)
        assert host.call('talk_directly', session='handle')['reference'] == 'reference' and len(calls) == 1
        for action in ('send', 'close', 'discard', 'handoff', 'execute', 'continue_privately'):
            assert host.call(action, session='handle', text='hello')['error'] == 'direct_conversation_pending'
        assert host.call('read', session='handle')['success']
        data.update(status='closed_confirmed', child_id='child')
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_parent_refresh_required'
        assert host.call('read', session='handle')['success']
        assert host.sessions['handle'].direct_reference is None
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_direct_terminal_is_explicit_opt_in(monkeypatch):
    import poppy_hermes.host as hermes
    monkeypatch.delenv('POPPY_TRUSTED_OPERATOR_TERMINAL', raising=False)
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(object())
    try:
        assert host.call('talk_directly', session='handle')['error'] == 'direct_terminal_not_configured'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_direct_model_action_never_accepts_human_text_or_event(monkeypatch):
    import json
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    context = Context()
    module.register(context)
    class FailHost:
        def call(self, *a, **kw):
            pytest.fail('invalid direct input reached host')
    monkeypatch.setattr(module, 'Host', lambda **kw: FailHost())
    handler = context.tools['poppy_conversation']['handler']
    for extra in ({'text': 'hello'}, {'event_id': 'made-up'}, {'domain': 'other.example'}, {'retry': True}):
        result = json.loads(handler({'action': 'talk_directly', 'session': 'handle', **extra}))
        assert result['error'] == 'invalid_input'


def test_direct_missing_receipt_allows_only_safe_read_or_local_abandon(monkeypatch):
    import poppy_hermes.host as hermes
    import poppy_hermes.continuation as store
    from types import SimpleNamespace
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(store, 'get_direct', lambda *args: (_ for _ in ()).throw(ValueError('missing')))
    closed = []
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        direct_reference = 'reference'
        direct_parent_checkpoint = {'conversation_id': 'parent'}
        output_pending = False
        uncertain_message_id = None
        uncertain_handoff = None
        async def read_events(self, **kwargs):
            return SimpleNamespace(events=[], working=False, has_more=False, closed=False,
                model_dump=lambda **kwargs: {'events': [], 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
        async def __aexit__(self, *args): closed.append('local only')
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(Parent())
    try:
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_status_unavailable'
        assert host.call('read', session='handle')['success']
        result = host.call('discard', session='handle')
        assert result['success'] and 'outcome remains unknown' in result['message']
        assert closed == ['local only'] and 'handle' not in host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


@pytest.mark.parametrize('oversized', [False, True])
def test_direct_invitation_must_be_delivered_before_receipt(monkeypatch, oversized):
    import poppy_hermes.host as hermes
    import poppy_hermes.continuation as store
    from types import SimpleNamespace
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    saved = []
    monkeypatch.setattr(store, 'save_direct', lambda domain, checkpoint, invitation: saved.append(invitation) or 'ref')
    event = {'type': 'user_requested', 'id': 'event', 'reason': 'Please join'}
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        pending_coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None
        output_pending = False
        async def read_events(self, **kwargs):
            reply = {'events': [event], 'working': False, 'has_more': False, 'closed': False}
            if oversized: reply['padding'] = 'x' * 17000
            return SimpleNamespace(events=[event], working=False, has_more=False, closed=False,
                                   model_dump=lambda **kwargs: reply)
        def acknowledge_events(self): pass
        def discard_pending_events(self): pass
        def export_checkpoint(self): return {'account_key': None, 'conversation_id': 'parent'}
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(Parent())
    try:
        result = host.call('read', session='handle')
        if oversized:
            assert result['error'] == 'response_too_large'
            assert host.call('talk_directly', session='handle')['error'] == 'direct_parent_not_ready'
            assert not saved
        else:
            assert result['success'] and host.call('talk_directly', session='handle')['success']
            assert saved == [{'id': 'event', 'reason': 'Please join'}]
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_direct_parent_reads_confirm_only_matching_child(monkeypatch):
    import poppy_hermes.host as hermes
    import poppy_hermes.continuation as store
    from types import SimpleNamespace
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    data = {'kind': 'direct', 'status': 'open', 'parent_checkpoint': {'id': 'parent'}, 'child_id': 'child'}
    monkeypatch.setattr(store, 'get_direct', lambda *args: data)
    confirmations = []
    def confirm(domain, reference, child):
        if child != data['child_id']: raise ValueError('wrong child')
        confirmations.append(child)
        data['status'] = 'draining'
    monkeypatch.setattr(store, 'confirm_direct_closed', confirm)
    acknowledgements = []
    monkeypatch.setattr(store, 'retire_direct', lambda *args: acknowledgements.append(args))
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        direct_reference = 'reference'
        direct_parent_checkpoint = {'id': 'parent'}
        output_pending = False
        uncertain_message_id = None
        uncertain_handoff = None
        event = 'other'
        async def read_events(self, **kwargs):
            events = [{'type': 'direct_closed', 'conversation_id': self.event}]
            return SimpleNamespace(events=events, working=False, has_more=False, closed=False,
                model_dump=lambda **kwargs: {'events': events, 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
    host = hermes.Host()
    parent = Parent()
    host.sessions['handle'] = _wrap_state(parent)
    try:
        assert host.call('read', session='handle')['success'] and not confirmations
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_conversation_pending'
        parent.event = 'child'
        assert host.call('read', session='handle')['success'] and confirmations == ['child']
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_parent_refresh_required'
        assert acknowledgements == [('example.com', 'reference', {'id': 'parent'})] and data['status'] == 'draining'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


@pytest.mark.parametrize('condition', ['closed', 'working', 'more', 'uncertain', 'coverage', 'account'])
def test_direct_parent_preflight_fails_closed(monkeypatch, condition):
    import poppy_hermes.host as hermes
    import poppy_hermes.continuation as store
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(store, 'save_direct', lambda *args: pytest.fail('invalid parent must not create receipt'))
    class Parent:
        parent_closed = False
        parent_working = False
        parent_has_more = False
        output_pending = False
        pending_coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None
        def export_checkpoint(self): return {'account_key': 'bound' if condition == 'account' else None}
    parent = Parent()
    if condition == 'closed': parent.parent_closed = True
    if condition == 'working': parent.parent_working = True
    if condition == 'more': parent.parent_has_more = True
    if condition == 'uncertain': parent.uncertain_message_id = 'unknown'
    if condition == 'coverage': parent.pending_coverage = ('send',)
    host = hermes.Host()
    host.sessions['handle'] = _wrap_state(parent)
    try:
        result = host.call('talk_directly', session='handle')
        assert result['error'] in ('direct_parent_not_ready', 'direct_parent_not_signed_out')
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_expired_unstarted_direct_reference_preserves_invitation(monkeypatch):
    import poppy_hermes.host as hermes
    import poppy_hermes.continuation as store
    from types import SimpleNamespace
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(store, 'get_direct', lambda *args: (_ for _ in ()).throw(ValueError('expired')))
    data = {'kind': 'direct', 'status': 'not_created', 'parent_checkpoint': {'id': 'parent'},
            'child_id': None, 'parent_notification': 'none'}
    monkeypatch.setattr(store, 'cancel_expired_direct', lambda *args: data)
    monkeypatch.setattr(store, 'retire_direct', lambda *args: None)
    invitation = {'id': 'event', 'reason': 'Please join'}
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        direct_reference = 'reference'
        direct_parent_checkpoint = {'id': 'parent'}
        direct_invitation = invitation
        output_pending = False
        uncertain_message_id = None
        uncertain_handoff = None
        async def read_events(self, **kwargs):
            return SimpleNamespace(events=[], working=False, has_more=False, closed=False,
                model_dump=lambda **kwargs: {'events': [], 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
    host = hermes.Host()
    parent = Parent()
    host.sessions['handle'] = _wrap_state(parent)
    try:
        reply = host.call('read', session='handle')
        assert reply['success'] and reply['direct_settlement']['status'] == 'not_created'
        assert 'Ask the user' in reply['direct_settlement']['message']
        assert host.sessions['handle'].direct_reference is None and host.sessions['handle'].direct_invitation == invitation
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


@pytest.mark.parametrize('renewed_coverage', ['excluded', 'unavailable'])
def test_page_renewal_holds_without_replaying(monkeypatch, renewed_coverage):
    import httpx
    from types import SimpleNamespace
    from cryptography.hazmat.primitives.asymmetric import ec
    from poppy_agent.conversation import Signer
    import poppy_agent.session as session_module
    import poppy_hermes.api as api

    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'tasks': {'endpoint': 'https://example.com/tasks'}}, issuer_metadata={})
    async def discover(_): return company
    async def safe(_): pass
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_rate_limited', lambda *args: args[1] if len(args) > 1 else 0)
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('https://agent.example/client', signer, 'person', None))
    monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': ['https://example.com/help']}))
    calls = []
    def handle(request):
        calls.append(request.url.path)
        if request.url.path == '/tasks':
            if calls.count('/tasks') == 1:
                return httpx.Response(200, json={'excluded_tasks': []})
            if renewed_coverage == 'unavailable':
                raise httpx.ConnectError('task service unavailable')
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Read help'}]})
        return httpx.Response(400, json={'error': 'session_ended'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    host = api.APIHost()
    try:
        prepared = host.call('prepare_page', domain='example.com')
        assert prepared['task_coverage']['excluded_tasks'] == []
        held = host.call('read_page', session=prepared['session'], url='https://example.com/help')
        if renewed_coverage == 'excluded':
            assert held['error'] == 'coverage_required'
            assert held['task_coverage']['excluded_tasks'] == [{'task': 'Read help'}]
            assert 'do not perform excluded tasks' in held['message']
        else:
            assert held['error'] == 'coverage_unavailable'
            assert 'exclusions are unknown' in held['message']
            assert 'decide explicitly' in held['message']
            assert held['next_action'] == {'tool': 'poppy_api', 'action': 'prepare_page', 'domain': 'example.com'}
        assert calls == ['/tasks', '/help', '/tasks']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_ask_tool_uses_trusted_origin_and_rejects_continuation_ids(monkeypatch):
    import poppy_hermes as module
    calls = []
    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setattr(module, '_local_origin', lambda session_id, **kw: ('trusted', session_id, 'profile'))
    class FakeAskHost:
        def ask(self, domain, question, **kwargs):
            calls.append((domain, question, kwargs))
            return {'success': True}
    monkeypatch.setattr(module, 'Host', lambda **kw: FakeAskHost())
    handler = ctx.tools['poppy_ask']['handler']
    assert json.loads(handler({'domain': 'example.com', 'question': 'hello', 'followup': True}, session_id='chat'))['success']
    assert calls == [('example.com', 'hello', {'followup': True, 'origin': ('trusted', 'chat', 'profile')})]
    assert json.loads(handler({'domain': 'example.com', 'question': 'hello', 'conversation': 'merchant-id'}))['error'] == 'invalid_input'
    assert len(calls) == 1


def test_ask_host_continuation_is_scoped_and_private(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace
    import poppy_hermes.host as host_module
    calls = []
    continuation = object()
    module = ModuleType('poppy_agent.ask')
    async def ask_business(domain, question, **kwargs):
        calls.append((domain, question, kwargs))
        return SimpleNamespace(answer='May be available.', links=[{'url': 'https://example.com/info', 'id': 'private-id', 'unknown': 'secret'}],
                               messages=[{'type': 'notice', 'unknown': 'secret'}], continuation=continuation)
    module.ask_business = ask_business
    monkeypatch.setitem(sys.modules, 'poppy_agent.ask', module)
    key = tmp_path / 'key'
    key.write_text('key')
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'client', 'POPPY_KEY_PATH': str(key),
                        'POPPY_KEY_ID': 'kid', 'POPPY_USER_ID': 'user', 'POPPY_UCP_ASK_PROFILE_URL': 'https://agent.example/ask',
                        'POPPY_ASK_DESTINATIONS': 'example.com=shop.example'}.items():
        monkeypatch.setenv(name, value)
    signer = SimpleNamespace(key=ec.generate_private_key(ec.SECP256R1()))
    monkeypatch.setattr(host_module, '_identity', lambda domain, **kwargs: ('client', signer, 'pairwise', kwargs['destinations_env']))
    host = host_module.Host()
    origin = ('local:chat', 'chat', 'profile')
    first = host.ask('example.com', 'Question?', followup=False, origin=origin)
    assert first['success'] and first['answer'] == 'May be available.' and first['followup_available']
    assert first['links'] == [{'url': 'https://example.com/info'}] and first['messages'] == [{'type': 'notice'}]
    assert 'continuation' not in first and 'private-id' not in json.dumps(first)
    assert calls[0][2]['platform_profile_url'] == 'https://agent.example/ask'
    assert calls[0][2]['authorize_destination'] == 'POPPY_ASK_DESTINATIONS'
    for other_origin, domain in [(('local:other', 'other', 'profile'), 'example.com'), (origin, 'other.com'), (None, 'example.com')]:
        assert host.ask(domain, 'Follow up?', followup=True, origin=other_origin)['error'] == 'followup_unavailable'
    assert len(calls) == 1
    assert host.ask('EXAMPLE.COM', 'Follow up?', followup=True, origin=origin)['success']
    assert calls[-1][2]['continuation'] is continuation
    monkeypatch.setenv('POPPY_ASK_DESTINATIONS', 'example.com=other.example')
    assert host.ask('example.com', 'Follow up?', followup=True, origin=origin)['error'] == 'followup_unavailable'
    assert len(calls) == 2
    assert host.ask('example.com', 'Single turn', followup=False, origin=None)['followup_available'] is False
    host.loop.call_soon_threadsafe(host.loop.stop)


def test_ask_host_requires_profile_and_forgets_failed_continuation(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace
    import poppy_hermes.host as host_module
    key = tmp_path / 'key'
    key.write_text('key')
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'client', 'POPPY_KEY_PATH': str(key),
                        'POPPY_KEY_ID': 'kid', 'POPPY_USER_ID': 'user'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('POPPY_UCP_ASK_PROFILE_URL', raising=False)
    monkeypatch.delenv('POPPY_UCP_PROFILE_URL', raising=False)
    signer_key = ec.generate_private_key(ec.SECP256R1())
    monkeypatch.setattr(host_module, '_identity', lambda *args, **kwargs: ('client', SimpleNamespace(key=signer_key), 'pairwise', None))
    host = host_module.Host()
    origin = ('local:chat', 'chat', '')
    result = host.ask('example.com', 'Question?', followup=False, origin=origin)
    assert 'POPPY_UCP_ASK_PROFILE_URL or POPPY_UCP_PROFILE_URL' in result['missing_configuration']
    monkeypatch.setenv('POPPY_UCP_PROFILE_URL', 'https://agent.example/ucp')
    module = ModuleType('poppy_agent.ask')
    async def ask_business(domain, question, **kwargs):
        if kwargs['continuation'] is not None:
            raise RuntimeError('uncertain result')
        return SimpleNamespace(answer='Answer', links=[], messages=[], continuation=object())
    module.ask_business = ask_business
    monkeypatch.setitem(sys.modules, 'poppy_agent.ask', module)
    assert host.ask('example.com', 'Question?', followup=False, origin=origin)['success']
    assert host.ask('example.com', 'Follow up?', followup=True, origin=origin)['error'] == 'ask_failed'
    assert host.ask('example.com', 'Retry?', followup=True, origin=origin)['error'] == 'followup_unavailable'
    host.loop.call_soon_threadsafe(host.loop.stop)


def test_ask_admission_and_output_bounds(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    import poppy_hermes.host as host_module
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'client', 'POPPY_KEY_PATH': 'key',
                        'POPPY_KEY_ID': 'kid', 'POPPY_USER_ID': 'user', 'POPPY_UCP_PROFILE_URL': 'https://agent.example/profile'}.items():
        monkeypatch.setenv(name, value)
    signer = SimpleNamespace(key=ec.generate_private_key(ec.SECP256R1()))
    monkeypatch.setattr(host_module, '_identity', lambda *args, **kwargs: ('client', signer, 'pairwise', None))
    module = ModuleType('poppy_agent.ask')
    host = host_module.Host()
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        async def pending(domain, question, **kwargs):
            entered.set()
            await release.wait()
            return SimpleNamespace(answer='x' * 17000, links=[], messages=[], continuation=object())
        module.ask_business = pending
        monkeypatch.setitem(sys.modules, 'poppy_agent.ask', module)
        origin = ('local:key', 'chat', '')
        first = asyncio.create_task(host._ask('example.com', 'Question?', followup=False, origin=origin))
        await entered.wait()
        assert (await host._ask('example.com', 'Again?', followup=False, origin=origin))['error'] == 'ask_busy'
        others = [asyncio.create_task(host._ask('example.com', 'Question?', followup=False,
                            origin=('local:' + str(i), str(i), ''))) for i in range(3)]
        await asyncio.sleep(0)
        assert (await host._ask('example.com', 'Extra?', followup=False, origin=None))['error'] == 'ask_busy'
        release.set()
        results = await asyncio.gather(first, *others)
        assert all(result['error'] == 'response_too_large' for result in results)
        assert not host.ask_sessions
    asyncio.run(exercise())
    host.loop.call_soon_threadsafe(host.loop.stop)

@pytest.fixture
def local_operation_host(monkeypatch):
    import copy
    import poppy_hermes.host as module
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    class Conversation:
        sid = 'sid'
        cursor = 'cursor'
        conversation_id = 'conversation'
        company_host = 'example.com'
        parent_closed = parent_has_more = parent_working = needs_read = False
        operation_origin = ('local:key', 'session', 'profile')
        local_origin = None
        def __init__(self):
            self.proposal = {'company': 'Example', 'operation_id': 'op', 'revision': 'rev',
                             'terms': {'amount': 42}, 'expires_at': '2030-01-01T00:00:00Z'}
            self.sent = []
        def pending_operation(self): return copy.deepcopy(self.proposal)
        async def approve_operation(self, operation_id, revision, *, authorize, input_type):
            assert authorize(self.pending_operation()) is True
            assert (operation_id, revision, input_type) == ('op', 'rev', 'typed')
            self.sent.append((operation_id, revision))
        def discard_pending_events(self): pass
    host = module.Host()
    host.sessions['handle'] = _wrap_state(Conversation())
    yield host
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_operation_human_review_sends_once_and_is_not_model_callable(local_operation_host):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    preview = host.call('operation_preview', session='handle', origin=origin)
    assert preview['success'] and 'confirmation_code' not in preview
    review = host.operation_review('handle', None, origin=origin)
    assert review['review'] == {'company_domain': 'example.com', 'proposal': host.sessions['handle'].conversation.proposal}
    assert not host.sessions['handle'].conversation.sent
    assert host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert host.sessions['handle'].conversation.sent == [('op', 'rev')]
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert not host.call('approve_operation', session='handle', origin=origin)['success']


@pytest.mark.parametrize('decision', ['deny', 'allow', 'local', 'unconfigured'])
def test_operation_confirmation_checks_coverage_of_actual_terms(local_operation_host, monkeypatch, decision):
    host = local_operation_host
    state = host.sessions['handle']
    conversation = state.conversation
    origin = state.operation_origin
    coverage = {'excluded_tasks': [{'task': 'Cancel appointments'}]}
    conversation.proposal.update(task='Check my appointment', coverage=coverage)
    conversation.proposal['terms'] = {'action': 'reschedule', 'time': '16:30'}
    calls = []
    if decision in ('allow', 'deny'):
        def policy(task, exclusions):
            calls.append((json.loads(task), exclusions))
            return decision == 'allow'
        host.authorize_coverage = policy
    elif decision == 'local':
        state.local_origin = origin
        monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    review = host.operation_review('handle', None, origin=origin)
    assert review['review']['proposal']['coverage'] == coverage
    result = host.operation_review('handle', review['confirmation_code'], origin=origin)
    assert result['success'] == (decision in ('allow', 'local'))
    assert bool(conversation.sent) == result['success']
    if calls:
        [(actual, exclusions)] = calls
        assert actual['terms'] == conversation.proposal['terms'] and exclusions == coverage


@pytest.mark.parametrize('change', ['proposal', 'sid', 'cursor', 'conversation_id', 'company_host', 'origin'])
def test_operation_review_rejects_changed_proposal_and_context(local_operation_host, change):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    review = host.operation_review('handle', None, origin=origin)
    state = host.sessions['handle']
    conversation = state.conversation
    if change == 'proposal': conversation.proposal['terms']['amount'] = 43
    elif change == 'origin': state.operation_origin = ('other', 'session', 'profile')
    else: setattr(conversation, change, 'changed')
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert not conversation.sent


def test_operation_review_decline_invalid_code_and_wrong_origin(local_operation_host):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    other = ('local:key', 'other', 'profile')
    assert not host.call('operation_preview', session='handle', origin=other)['success']
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    assert not host.operation_review('handle', None, origin=other)['success']
    review = host.operation_review('handle', None, origin=origin)
    assert not host.operation_review('handle', review['confirmation_code'], origin=other)['success']
    assert not host.operation_review('handle', 'bad-code', origin=origin)['success']
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert not host.sessions['handle'].conversation.sent


def test_operation_command_requires_trusted_local_human(local_operation_host, monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes as module
    origin = ('local:key', 'session', 'profile')
    ident = {'platform': 'local', 'key': origin[0], 'origin': None}
    delegated = {'child': False}
    class Context:
        profile_name = origin[2]
        def __init__(self):
            self.commands = {}; self.tools = {}
            self.sessions = SimpleNamespace(identity=lambda: dict(ident))
        def session_surface(self): return 'gateway'
        def in_delegated_child(self): return delegated['child']
        def fork_origin(self): return ''
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
        def register_command(self, name, handler, **kwargs): self.commands[name] = handler
    monkeypatch.setattr(module, 'Host', lambda **kw: local_operation_host)
    ctx = Context(); module.register(ctx)
    assert json.loads(ctx.tools['poppy_conversation']['handler'](
        {'action': 'operation_preview', 'session': 'handle'}, session_id='session'
    ))['success']
    source = SimpleNamespace(platform=SimpleNamespace(value='local'), profile='profile')
    kwargs = dict(source=source, session_id='session', session_key='local:key', platform='local')
    command = ctx.commands['poppy-operation']
    for wrong in ({'platform': 'telegram'}, {'session_id': ''}, {'session_key': 'other'},
                  {'source': SimpleNamespace(platform=SimpleNamespace(value='telegram'), profile='profile')},
                  {'source': SimpleNamespace(platform=SimpleNamespace(value='local'), profile='other')}):
        assert not json.loads(command('handle', **{**kwargs, **wrong}))['success']
    delegated['child'] = True
    assert not json.loads(command('handle', **kwargs))['success']
    delegated['child'] = False
    display = 'Cambiar la cita al miércoles a las 16:30, 25 € · 予約変更 [click](https://evil.test) www.evil.test \x1b[31m\u202e'
    local_operation_host.sessions['handle'].operation_review['snapshot']['terms']['display'] = display
    local_operation_host.sessions['handle'].conversation.proposal['terms']['display'] = display
    raw = command('handle', **kwargs)
    assert 'miércoles a las 16:30, 25 € · 予約変更' in raw and '"company_domain"' in raw
    assert '\x1b' not in raw and r'\u001b' in raw and '\u202e' not in raw
    assert 'https://' not in raw and '[click]' not in raw and 'www.evil.test' not in raw
    assert json.loads(raw)['review']['proposal']['terms']['display'] == display
    review = json.loads(raw)
    assert review['review']['proposal']['terms']['amount'] == 42
    assert json.loads(command('handle ' + review['confirmation_code'], **kwargs))['success']
    assert local_operation_host.sessions['handle'].conversation.sent == [('op', 'rev')]


def test_operation_uncertain_submission_cannot_replay_review(local_operation_host):
    from poppy_agent.conversation import OutcomeUnknown
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    conversation = host.sessions['handle'].conversation
    async def uncertain(*args, **kwargs): raise OutcomeUnknown('message')
    conversation.approve_operation = uncertain
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    code = host.operation_review('handle', None, origin=origin)['confirmation_code']
    assert host.operation_review('handle', code, origin=origin)['error'] == 'operation_outcome_unknown'
    assert not host.operation_review('handle', code, origin=origin)['success']


def test_operation_expired_and_oversized_reviews_are_refused(local_operation_host, monkeypatch):
    import poppy_hermes.host as module
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    review = host.operation_review('handle', None, origin=origin)
    deadline = host.sessions['handle'].operation_review['expires']
    monkeypatch.setattr(module.time, 'monotonic', lambda: deadline + 1)
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    host.sessions['handle'].conversation.proposal['terms']['large'] = 'x' * 16000
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    assert host.operation_review('handle', None, origin=origin)['error'] == 'operation_review_too_large'
    assert not host.sessions['handle'].conversation.sent


@pytest.mark.parametrize('field,value', [('needs_read', True), ('parent_has_more', True),
    ('parent_working', True), ('parent_closed', True), ('pending_authorization', {'scope': 'read'}),
    ('observed_direct_child', 'child'), ('direct_reference', 'child')])
def test_operation_waits_for_all_events_and_blocks_changed_state(local_operation_host, field, value):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    state = host.sessions['handle']
    setattr(state, field, value)
    assert host.call('operation_preview', session='handle', origin=origin)['error'] == 'operation_not_ready'
    setattr(state, field, False if field.startswith('parent_') or field == 'needs_read' else None)
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    code = host.operation_review('handle', None, origin=origin)['confirmation_code']
    setattr(state, field, value)
    assert not host.operation_review('handle', code, origin=origin)['success']
    assert not state.conversation.sent


def test_bundled_known_company_skill_only_when_supported(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import poppy_hermes

    class OldContext:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs

    class SkillContext(OldContext):
        def register_skill(self, name, path):
            self.skill = (name, path)

    old = OldContext()
    poppy_hermes.register(old)
    assert 'poppy:known-company' not in old.tools['poppy_discover']['schema']['description']
    monkeypatch.setattr(poppy_hermes, '_local_origin', lambda *a, **kw: ('key', 'session', 'profile'))
    monkeypatch.setattr(poppy_hermes, '_session_owner', lambda *a, **kw: ('local', 'key', 'session', 'profile', False, ''))
    monkeypatch.setattr(poppy_hermes, 'identity_configured', lambda: True)
    class CaptureHost:
        def call(self, action, **kwargs):
            return kwargs
    monkeypatch.setattr(poppy_hermes, 'Host', lambda **kw: CaptureHost())
    start_args = json.loads(old.tools['poppy_conversation']['handler']({'action': 'start', 'domain': 'example.com', 'text': 'Help'}, session_id='session'))
    assert start_args['origin'] and not start_args.get('enable_operations')
    current = SkillContext()
    poppy_hermes.register(current)
    name, path = current.skill
    assert name == 'known-company' and Path(path).is_file()
    for context in (old, current):
        assert 'cite source_url' in context.tools['poppy_discover']['schema']['description']
    assert 'skill_view on poppy:known-company' in current.tools['poppy_discover']['schema']['description']
    assert "do NOT call tools" in current.tools['poppy_discover']['schema']['description']
    # The skill is registered but skill_view is absent from this session's tools.
    assert 'skill_view' not in current.tools
    monkeypatch.setattr(poppy_hermes, 'discover', lambda domain: SimpleNamespace(
        organization={'name': 'Example', 'domain': domain}, source_url='https://example.com/.well-known/poppy.json',
        protocol_version='0.4', interfaces={}, document={}))
    for context in (old, current):
        result = json.loads(context.tools['poppy_discover']['handler']({'domain': 'example.com'}))
        assert result['success'] and result['domain'] == 'example.com'


def test_hermes_search_projects_legacy_results_and_keeps_next_page(monkeypatch):
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs['handler']
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    def search(*args, **kwargs):
        assert kwargs['view'] == 'simple'
        return {'results': [{'domain': 'example.com', 'organization': {'name': 'Example'},
                             'homepage': {'description': 'Coffee', 'source_url': 'https://example.com/'},
                             'discovery_source_url': 'https://example.com/.well-known/poppy.json',
                             'match_evidence': ['internal']}], 'next_offset': 5}
    monkeypatch.setattr(module, 'search', search)
    result = json.loads(ctx.tools['poppy_search']({'query': 'coffee'}))
    assert result == {'success': True, 'results': [{'name': 'Example', 'domain': 'example.com',
        'url': 'https://example.com/', 'description': 'Coffee',
        'poppy_url': 'https://example.com/.well-known/poppy.json'}], 'truncated': True, 'next_offset': 5}


def test_hermes_local_origin_prefers_public_bound_session_env(monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes as module

    ident = {'platform': 'local', 'key': 'local:session-1', 'origin': None}
    surface = {'value': 'gateway'}
    ctx = SimpleNamespace(
        profile_name='work',
        sessions=SimpleNamespace(identity=lambda: dict(ident)),
        session_surface=lambda: surface['value'],
        in_delegated_child=lambda: False,
        fork_origin=lambda: '',
    )
    assert module._local_origin('session-1', ctx=ctx) == ('local:session-1', 'session-1', 'work')
    assert module._local_origin('', ctx=ctx) is None
    ident['platform'] = 'telegram'
    assert module._local_origin('session-1', ctx=ctx) is None
    # Standalone CLI surface works when gateway identity is empty
    ident.update(platform='', key='', origin=None)
    surface['value'] = 'cli'
    assert module._local_origin('cli-1', ctx=ctx) == ('cli-1', 'cli-1', 'work')
    # Non-CLI unbound context fails closed
    surface['value'] = 'api'
    assert module._local_origin('cli-1', ctx=ctx) is None


def test_hermes_search_url_fails_closed_on_unscoped_multiplex_secret(monkeypatch):
    import sys
    import types
    import poppy_hermes as module

    class UnscopedSecretError(RuntimeError):
        pass

    scope = types.ModuleType('agent.secret_scope')
    scope.UnscopedSecretError = UnscopedSecretError

    def raise_unscoped(_name):
        raise UnscopedSecretError('no secret scope')

    scope.get_secret = raise_unscoped
    monkeypatch.setitem(sys.modules, 'agent', types.ModuleType('agent'))
    monkeypatch.setitem(sys.modules, 'agent.secret_scope', scope)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'https://must-not-leak.example')
    assert module._search_url() is None


def test_hermes_review_and_operation_commands_expose_explicit_dispatch_signatures():
    import inspect
    import poppy_hermes as module

    class Context:
        def __init__(self):
            self.commands = {}

        def register_tool(self, **kwargs):
            pass

        def register_command(self, name, handler, **kwargs):
            self.commands[name] = handler

    ctx = Context()
    module.register(ctx)
    expected = {'raw_args', 'source', 'session_id', 'session_key', 'platform'}
    for name in ('poppy-review', 'poppy-operation'):
        params = inspect.signature(ctx.commands[name]).parameters
        assert set(params) == expected
        assert all(p.kind is not inspect.Parameter.VAR_KEYWORD for p in params.values())


def test_identity_error_omits_manual_vars_when_hosted_identity_configured(monkeypatch):
    import poppy_hermes.host as host_module
    for var in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL', 'POPPY_UCP_ASK_PROFILE_URL'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)
    error = host_module.identity_error(catalog=True)
    assert error['missing_configuration'] == ['POPPY_UCP_PROFILE_URL']
    host = host_module.Host()
    monkeypatch.setattr(host_module, '_ask_profile', lambda: None)
    ask_err = host.ask('example.com', 'Hours?', followup=False, origin=None)
    assert ask_err['missing_configuration'] == ['POPPY_UCP_ASK_PROFILE_URL or POPPY_UCP_PROFILE_URL']


def test_read_only_pages_normalizes_domain_keys_and_fails_closed_on_duplicates(monkeypatch):
    import poppy_hermes.api as api_module
    from poppy_agent import DiscoveryError
    host = api_module.APIHost()
    class FakeSession:
        company_host = 'example.com'
        async def read_page(self, url, *, authorize_page):
            if not authorize_page(url):
                raise DiscoveryError('url_not_authorized', 'denied')
            return {'url': url, 'title': 'Help', 'text': 'Allowed page'}
    from poppy_hermes.host import _current_scope_key, _remote_policy_key
    monkeypatch.setattr(api_module, 'identity_configured', lambda: True)
    host.sessions['s'] = (FakeSession(), None, None, _current_scope_key(), _remote_policy_key('POPPY_API_DESTINATIONS'))
    monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'Example.COM.': ['https://example.com/help']}))
    assert host.call('read_page', session='s', url='https://example.com/help')['success'] is True
    for raw_policy in (
        json.dumps({'example.com': ['https://example.com/help'], 'EXAMPLE.COM': ['https://example.com/other']}),
        '{"example.com": [], "example.com": ["https://example.com/help"]}',
    ):
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', raw_policy)
        assert host.call('read_page', session='s', url='https://example.com/help')['error'] == 'page_not_authorized'


def test_host_normalizes_scope_hints_on_authorization_event(monkeypatch):
    from types import SimpleNamespace
    import poppy_hermes.host as host_module
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)
    host = host_module.Host()
    long_scope = 'x' * 205
    class FakeConversation:
        domain = 'example.com'
        company_host = 'example.com'
        conversation_id = 'conv'
        cursor = 'c1'
        sid = 'sid'
        coverage_task = 'Check order'
        company = SimpleNamespace(organization={'name': 'Shop', 'domain': 'example.com'}, document={'auth': {
            'scopes': {'orders:read': 'Read orders'},
            'scope_hints': {
                'orders:read': {'changes': 'none', 'personal_data': True, 'extra': 'ignored'},
                'orders:future': {'changes': 'unknown_level', 'personal_data': False},
                long_scope: {'changes': 'irreversible', 'personal_data': True},
                'bad': {'changes': 'none', 'personal_data': 'yes'},
            },
        }})
        def acknowledge_events(self): pass
        async def read_events(self, **kw):
            event = {'id': 'e1', 'type': 'authorization', 'scope': f'orders:read orders:future {long_scope} bad', 'error': 'insufficient_scope'}
            return SimpleNamespace(events=[event], model_dump=lambda **dump_kw: {
                'conversation_id': 'conv', 'cursor': 'c2', 'has_more': False, 'working': False, 'closed': False, 'handoff': 'none',
                'events': [event],
            })
    conv = FakeConversation()
    host.sessions['h'] = _wrap_state(conv)
    result = host.call('read', session='h')
    assert result['success'] is True
    assert host.sessions['h'].pending_authorization['scope_hints'] == {
        'orders:read': {'changes': 'none', 'personal_data': True},
        'orders:future': {'changes': 'irreversible', 'personal_data': False},
        long_scope: {'changes': 'irreversible', 'personal_data': True},
    }


def test_hermes_hosts_close_cleanly_and_idempotently():
    import warnings
    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    for cls in (host_module.Host, api_module.APIHost, mcp_module.MCPHost):
        host = cls()
        assert host.loop.is_running()
        assert host.thread.is_alive()
        host.close()
        assert host.loop.is_closed()
        assert not host.thread.is_alive()
        host.close()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            async def noop():
                return None
            with pytest.raises(RuntimeError):
                host._run(noop())
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_hermes_hosts_close_unblocks_concurrent_callers():
    import concurrent.futures
    import threading
    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    for cls in (host_module.Host, api_module.APIHost, mcp_module.MCPHost):
        host = cls()
        started = threading.Event()
        events = []
        errors = []

        async def sleeper():
            try:
                started.set()
                await asyncio.sleep(10)
            finally:
                events.append('cleanup_started')
                await asyncio.sleep(0.01)
                events.append('cleanup_done')

        def caller():
            try:
                host._run(sleeper())
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=caller)
        worker.start()
        assert started.wait(timeout=2.0)
        host.close(timeout=2.0)
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert host.loop.is_closed()
        assert not host.thread.is_alive()
        assert events == ['cleanup_started', 'cleanup_done']
        assert len(errors) == 1
        assert isinstance(errors[0], concurrent.futures.CancelledError)


def test_hermes_hosts_close_handles_same_thread_delayed_and_idle_sessions():
    import threading
    import poppy_agent
    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    # Same-thread close scheduled on the host's own loop closes the loop cleanly.
    same_thread = host_module.Host()
    same_thread.loop.call_soon_threadsafe(same_thread.close)
    same_thread.thread.join(timeout=2.0)
    assert not same_thread.thread.is_alive()
    assert same_thread.loop.is_closed()

    # Delayed shutdown past close(timeout) still closes the loop once unblocked.
    delayed = api_module.APIHost()
    blocked = threading.Event()
    release = threading.Event()
    def hold_loop():
        blocked.set()
        release.wait(timeout=2.0)
    delayed.loop.call_soon_threadsafe(hold_loop)
    assert blocked.wait(timeout=2.0)
    delayed.close(timeout=0.05)
    release.set()
    delayed.thread.join(timeout=2.0)
    assert not delayed.thread.is_alive()
    assert delayed.loop.is_closed()

    # Idle SDK sessions and HTTP clients are closed and registries cleared on shutdown.
    api_host = api_module.APIHost()
    async def make_client():
        return poppy_agent._safe_client()
    http_client = api_host._run(make_client())
    class FakeSession:
        def __init__(self, http):
            self.http = http
        async def __aexit__(self, *args):
            await self.http.aclose()
    api_host.sessions['s1'] = (FakeSession(http_client), None, None, host_module._current_scope_key(), host_module._remote_policy_key('POPPY_API_DESTINATIONS'))
    api_host.close(timeout=2.0)
    assert api_host.sessions == {}
    assert http_client.is_closed

    conv_host = host_module.Host()
    conv_http = conv_host._run(make_client())
    conv_host.sessions['c1'] = FakeSession(conv_http)
    conv_host.close(timeout=2.0)
    assert conv_host.sessions == {}
    assert conv_http.is_closed

    mcp_host = mcp_module.MCPHost()
    mcp_http = mcp_host._run(make_client())
    mcp_actions = []
    class FakeMCPClient:
        async def release_local(self):
            mcp_actions.append('release_local')
        async def close(self):
            mcp_actions.append('remote_close')
    mcp_host.sessions['m1'] = (FakeSession(mcp_http), FakeMCPClient(), host_module._current_scope_key(), host_module._remote_policy_key('POPPY_API_DESTINATIONS'))
    mcp_host.close(timeout=2.0)
    assert mcp_host.sessions == {}
    assert mcp_http.is_closed
    assert mcp_actions == ['release_local']


def test_hermes_same_thread_shutdown_timeout_unblocks_caller_and_prepare_cancellation_closes_http(monkeypatch, caplog):
    import concurrent.futures
    import gc
    import logging
    import threading
    from cryptography.hazmat.primitives.asymmetric import ec
    from poppy_agent import DiscoveryResult
    from poppy_agent.conversation import Signer
    from poppy_agent.session import SignedOutSession
    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    caplog.set_level(logging.ERROR)

    # Same-thread shutdown whose drain deadline expires must still unblock pending callers cleanly.
    host = host_module.Host()
    started = threading.Event()
    errors = []

    async def slow_cleanup():
        try:
            started.set()
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(0.2)

    def caller():
        try:
            host._run(slow_cleanup())
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=caller)
    worker.start()
    assert started.wait(timeout=2.0)
    host.loop.call_soon_threadsafe(lambda: host.close(timeout=0.02))
    host.thread.join(timeout=2.0)
    worker.join(timeout=2.0)
    gc.collect()
    assert not host.thread.is_alive()
    assert host.loop.is_closed()
    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], concurrent.futures.CancelledError)
    assert not [r for r in caplog.records if r.name in ('asyncio', 'concurrent.futures') and r.levelno >= logging.ERROR]

    # Cancellation during APIHost / MCPHost prepare closes the entered SignedOutSession HTTP client.
    company = DiscoveryResult(
        'example.com', 'https://example.com/.well-known/poppy.json', '1.0',
        {'name': 'Example', 'domain': 'example.com'}, {},
        {'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
         'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]},
        identifier='https://example.com',
    )
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'kid')

    async def fake_discover(domain):
        return company

    async def fake_pairwise(issuer):
        return 'user-1'

    monkeypatch.setattr('poppy_agent.session.discover_async', fake_discover)
    for mod in (api_module, mcp_module):
        monkeypatch.setattr(mod, 'identity_configured', lambda: True)
        monkeypatch.setattr(mod, '_identity', lambda domain, **kw: ('https://agent.example/client.json', signer, fake_pairwise, None))

    for host_cls, call_kwargs in (
        (api_module.APIHost, {'action': 'prepare_skills', 'domain': 'example.com'}),
        (mcp_module.MCPHost, {'action': 'prepare', 'domain': 'example.com', 'task': 'Check status'}),
    ):
        prep_host = host_cls()
        entered = threading.Event()
        clients = []
        prep_errors = []

        async def suspended_coverage(self):
            clients.append(self.http)
            entered.set()
            await asyncio.sleep(10)

        monkeypatch.setattr(SignedOutSession, 'task_coverage', suspended_coverage)

        def run_prepare():
            try:
                prep_host.call(**call_kwargs)
            except BaseException as exc:
                prep_errors.append(exc)

        prep_worker = threading.Thread(target=run_prepare)
        prep_worker.start()
        assert entered.wait(timeout=2.0)
        prep_host.close(timeout=2.0)
        prep_worker.join(timeout=2.0)
        assert not prep_worker.is_alive()
        assert prep_host.loop.is_closed()
        assert prep_host.sessions == {}
        assert len(clients) == 1
        assert clients[0].is_closed
        assert len(prep_errors) == 1
        assert isinstance(prep_errors[0], concurrent.futures.CancelledError)
