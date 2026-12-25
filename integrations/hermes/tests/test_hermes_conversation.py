import asyncio
import json

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent import DiscoveryError


def test_hermes_session_can_read_after_receipt_and_freezes_after_unknown(monkeypatch, tmp_path, write_private_key):
    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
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


def test_remote_close_unknown_can_be_retried_and_read(monkeypatch, tmp_path, write_private_key):
    from types import SimpleNamespace

    import httpx
    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    import poppy_agent

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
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
def test_retry_message_reuses_original_sdk_request(monkeypatch, followup, session_ctx):
    from types import SimpleNamespace

    import httpx
    import poppy_hermes as module
    import poppy_hermes.host as hermes

    import poppy_agent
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
    ctx = session_ctx()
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
def test_message_retry_coverage_review_binds_original_message(monkeypatch, changed, wrap_state):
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
    host.sessions['handle'] = wrap_state(conversation)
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


def test_message_retry_rate_limit_and_undeliverable_reply(monkeypatch, wrap_state):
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
    host.sessions['handle'] = wrap_state(conversation)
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
def test_handoff_requires_explicit_same_action_retry(monkeypatch, action, operation, wrap_state, session_ctx):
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
    host.sessions['handle'] = wrap_state(Conversation())
    monkeypatch.setattr(module, 'Host', lambda **kw: host)
    ctx = session_ctx()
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


def test_handoff_retry_survives_coverage_review(monkeypatch, wrap_state):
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
    host.sessions['handle'] = wrap_state(Conversation())
    try:
        assert host.call('handoff', session='handle', retry=True)['error'] == 'coverage_review_required'
        result = host.call('execute', session='handle')
        assert result['handoff_request_accepted'] and result['needs_read']
        assert host.sessions['handle'].conversation.calls == ['original-id', 'original-id']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_handoff_review_rejects_changed_uncertain_id(monkeypatch, wrap_state):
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
    host.sessions['handle'] = wrap_state(conversation)
    try:
        assert host.call('handoff', session='handle', retry=True)['error'] == 'coverage_review_required'
        assert host.call('execute', session='handle')['error'] == 'coverage_review_stale'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_read_coverage_review_can_continue_while_handoff_unknown(monkeypatch, wrap_state):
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
    host.sessions['handle'] = wrap_state(Conversation())
    try:
        assert host.call('read', session='handle')['error'] == 'coverage_review_required'
        assert host.call('execute', session='handle')['success']
        assert host.sessions['handle'].conversation.uncertain_handoff == ('request', 'original-id')
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('policy', ['', 'other.example', '*.example.com', 'example.com,', 'example.com,*.evil'])
def test_handoff_policy_fails_closed_even_on_retry(monkeypatch, policy, wrap_state):
    import poppy_hermes.host as hermes
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', policy)
    class Conversation:
        company_host = 'example.com'
        uncertain_handoff = ('request', 'original-id')
        async def request_handoff(self, **kwargs): pytest.fail('unauthorized handoff sent')
    host = hermes.Host()
    host.sessions['handle'] = wrap_state(Conversation())
    try:
        for retry in (False, True):
            assert host.call('handoff', session='handle', domain='other.example', retry=retry)['error'] == 'handoff_not_authorized'
        assert host.sessions['handle'].conversation.uncertain_handoff == ('request', 'original-id')
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_handoff_policy_uses_verified_exact_company_host(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes.host as hermes
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'EXAMPLE.COM.')
    assert hermes._handoff_authorized(SimpleNamespace(company_host='example.com'))
    assert not hermes._handoff_authorized(SimpleNamespace(company_host='sub.example.com'))
    assert not hermes._handoff_authorized(SimpleNamespace(domain='example.com'))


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


def test_hermes_destination_policy_comes_from_operator_environment(monkeypatch, tmp_path, write_private_key):
    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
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


def test_oversized_page_keeps_cursor_and_more_pages_need_read(monkeypatch, wrap_state):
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
    host.sessions["session"] = wrap_state(conversation)
    assert host.call("read", session="session")["error"] == "response_too_large"
    assert conversation.cursor == "before"
    assert host.call("close", session="session")["error"] == "response_pending"
    assert host.call("send", session="session", text="next")["error"] == "response_unavailable"
    Page.events = [{"text": "small"}]
    assert host.call("read", session="session")["needs_read"] is True
    assert host.sessions["session"].output_pending is False
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_hermes_serialization_failure_preserves_cursor_and_blocks_send(monkeypatch, wrap_state):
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
    host.sessions["session"] = wrap_state(conversation)
    try:
        result = host.call("read", session="session")
        assert result["error"] == "response_unavailable" and "untrusted" not in str(result)
        assert conversation.cursor == "before"
        assert host.call("send", session="session", text="next")["error"] == "response_unavailable"
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_redacts_untrusted_protocol_error(monkeypatch, wrap_state):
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
        host.sessions['session'] = wrap_state(Conversation())
        result = host.call('read', session='session')
        assert result['error'] == 'protocol_error'
        assert 'secret-content' not in str(result)
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_hermes_reports_rate_limit_without_blocking(monkeypatch, wrap_state):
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
    host.sessions['session'] = wrap_state(Conversation())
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


def test_pairwise_database_contention_does_not_block_host_loop(monkeypatch, tmp_path, write_private_key):
    import concurrent.futures
    import sqlite3
    import threading

    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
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


@pytest.mark.parametrize("version,protocols,supported", [
    ("1.0", [{"type": "ucp"}], False),
    ("1.0", [], False),
    ("1.0", [{"type": "poppy", "access": "signed_in"}], False),
    ("0.4", [{"type": "poppy"}], False),
    ("1.0", [{"type": "poppy", "access": "signed_out"}], True),
])
def test_conversation_start_routes_only_supported_protocol(monkeypatch, version, protocols, supported, session_ctx):
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = session_ctx()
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


@pytest.mark.parametrize('kind,expected,calls', [('supported', None, 1), ('ucp', 'unsupported_conversation', 1), ('limit', 'session_limit', 0)])
def test_configured_start_discovers_once_through_sdk(monkeypatch, tmp_path, kind, expected, calls, write_private_key, session_ctx):
    from types import SimpleNamespace

    import httpx
    import poppy_hermes as module
    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    import poppy_agent

    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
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
    ctx = session_ctx()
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


def test_conversation_skill_hint_preserves_near_limit_coverage(monkeypatch, wrap_state):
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
    host.sessions['session'] = wrap_state(Conversation())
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


def test_host_normalizes_scope_hints_on_authorization_event(monkeypatch, wrap_state):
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
    host.sessions['h'] = wrap_state(conv)
    result = host.call('read', session='h')
    assert result['success'] is True
    assert host.sessions['h'].pending_authorization['scope_hints'] == {
        'orders:read': {'changes': 'none', 'personal_data': True},
        'orders:future': {'changes': 'irreversible', 'personal_data': False},
        long_scope: {'changes': 'irreversible', 'personal_data': True},
    }

