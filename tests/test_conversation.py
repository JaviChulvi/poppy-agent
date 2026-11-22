import asyncio
import json

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent.conversation import SignedOutConversation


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



def _verify_es256(token, public_key):
    """Verify JOSE's raw ECDSA signature with cryptography, independently of the signer."""
    import base64
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

    def decode(value):
        return base64.urlsafe_b64decode(value + '=' * (-len(value) % 4))

    header, claims, signature = token.split('.')
    raw = decode(signature)
    assert len(raw) == 64
    public_key.verify(encode_dss_signature(int.from_bytes(raw[:32], 'big'), int.from_bytes(raw[32:], 'big')),
                      (header + '.' + claims).encode(), ec.ECDSA(hashes.SHA256()))
    return json.loads(decode(header)), json.loads(decode(claims))


def _install_company(monkeypatch, handler, *, endpoint='https://example.com/conversations'):
    import poppy_agent
    from types import SimpleNamespace

    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': endpoint}]}})

    async def safe_url(url):
        assert url.startswith('https://example.com/')

    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe_url)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def _page(cid='cnv', cursor=None, events=None):
    return {'conversation_id': cid, 'cursor': cursor, 'events': events or [], 'has_more': False,
            'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'}


def _conversation(key):
    from poppy_agent.conversation import Signer
    return SignedOutConversation('example.com', client_id='https://agent.example/agent.json',
                                 pairwise_user_id='user-1', signer=Signer(key, 'identity-key'))


def test_signed_requests_have_independently_verifiable_delegation_and_session(monkeypatch):
    import base64
    import time

    key = ec.generate_private_key(ec.SECP256R1())
    requests = []

    async def handler(request):
        header, claims, _ = request.headers['poppy-session'].split('.')
        unverified = json.loads(base64.urlsafe_b64decode(header + '=' * (-len(header) % 4)))
        delegation_header, delegation = _verify_es256(unverified['poppy_dlg'], key.public_key())
        assert delegation_header['kid'] == 'identity-key'
        assert delegation['iss'] == 'https://agent.example/agent.json'
        assert delegation['iat'] <= time.time() < delegation['exp']
        jwk = delegation['cnf']['jwk']
        def number(value):
            return int.from_bytes(base64.urlsafe_b64decode(value + '=' * (-len(value) % 4)), 'big')
        delegated_key = ec.EllipticCurvePublicNumbers(number(jwk['x']), number(jwk['y']), ec.SECP256R1()).public_key()
        session_header, session = _verify_es256(request.headers['poppy-session'], delegated_key)
        assert session_header['typ'] == 'poppy-session+jwt'
        assert session['iss'] == 'https://agent.example/agent.json'
        assert session['aud'] == 'https://example.com'
        assert session['sub'] == 'user-1'
        assert session['htm'] == request.method
        assert session['htu'] == str(request.url).split('?')[0]
        assert abs(time.time() - session['iat']) < 10
        assert 'authorization' not in request.headers
        requests.append((request, session))
        if request.method == 'GET':
            return httpx.Response(200, json={'conversation_id': 'cnv_1', 'cursor': 'cur_2', 'events': [], 'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
        return httpx.Response(201 if request.url.path == '/conversations' else 202, json=_page('cnv_1', 'cur_1'))

    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('Hello', wait=0, message_id='msg_1')
            await conversation.read_events(wait=0)
            await conversation.send('Follow up', wait=0, message_id='msg_2')
    asyncio.run(exercise())
    assert [r.method for r, _ in requests] == ['POST', 'GET', 'POST']
    assert len({session['jti'] for _, session in requests}) == 3
    assert len({session['sid'] for _, session in requests}) == 1
    assert json.loads(requests[0][0].content)['message']['text'] == 'Hello'
    assert json.loads(requests[2][0].content)['message']['as_of_cursor'] == 'cur_2'


def test_unknown_send_can_only_retry_identical_request_and_does_not_rewind_cursor(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    calls = []
    async def handler(request):
        calls.append((request.method, str(request.url), request.content))
        if len(calls) == 1:
            return httpx.Response(201, json=_page(cursor='before'))
        if len(calls) == 2:
            raise httpx.ReadTimeout('lost response', request=request)
        if request.method == 'GET':
            return httpx.Response(200, json={'conversation_id': 'cnv', 'cursor': 'after', 'events': [], 'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
        return httpx.Response(201 if request.url.path == '/conversations' else 202, json=_page(cursor='before'))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0, message_id='start')
            with pytest.raises(OutcomeUnknown):
                await conversation.send('follow', wait=0, message_id='fixed')
            await conversation.read_events(wait=0)
            with pytest.raises(OutcomeUnknown):
                await conversation.send('changed', wait=0, message_id='fixed')
            with pytest.raises(OutcomeUnknown):
                await conversation.send('follow', wait=1, message_id='fixed')
            await conversation.send('follow', wait=0, message_id='fixed')
            assert conversation.cursor == 'after'
            assert conversation.uncertain_message_id is None
    asyncio.run(exercise())
    assert len(calls) == 4
    assert calls[1] == calls[3]


@pytest.mark.parametrize('status,unknown', [(401, True), (408, True), (429, True), (500, True)])
def test_send_http_errors_preserve_outcome_semantics(monkeypatch, status, unknown):
    from poppy_agent.conversation import ProtocolError, OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        return httpx.Response(status, json={'error': 'unauthorized'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(OutcomeUnknown if unknown else ProtocolError):
                await conversation.send('hello', wait=0, message_id='fixed')
            assert conversation.uncertain_message_id == ('fixed' if unknown else None)
    asyncio.run(exercise())


def test_external_conversation_endpoint_is_rejected(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    requests = []
    async def handler(request):
        requests.append(request)
        return httpx.Response(200)
    _install_company(monkeypatch, handler, endpoint='https://evil.example/conversations')
    async def exercise():
        with pytest.raises(ValueError):
            async with _conversation(key):
                pass
    asyncio.run(exercise())
    assert not requests


def test_invalid_response_after_send_is_unknown_and_bad_page_keeps_cursor(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown, ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    calls = 0
    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(201 if request.url.path == '/conversations' else 202, json=_page(cursor='before'))
        if request.method == 'GET':
            return httpx.Response(200, json={'conversation_id': 'cnv', 'cursor': 'after', 'events': 'invalid'})
        return httpx.Response(200, content=b'{broken')
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0, message_id='start')
            with pytest.raises(ProtocolError):
                await conversation.read_events(wait=0)
            assert conversation.cursor == 'before'
            with pytest.raises(OutcomeUnknown):
                await conversation.send('follow', wait=0, message_id='next')
            assert conversation.uncertain_message_id == 'next'
    asyncio.run(exercise())


def test_cancelled_dispatched_send_freezes_other_messages(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    dispatched = asyncio.Event()
    async def handler(request):
        dispatched.set()
        await asyncio.Event().wait()
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            task = asyncio.create_task(conversation.send('first', wait=0, message_id='fixed'))
            await dispatched.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert conversation.uncertain_message_id == 'fixed'
            with pytest.raises(OutcomeUnknown):
                await conversation.send('second', wait=0, message_id='other')
    asyncio.run(exercise())


@pytest.mark.parametrize('bad_page', [
    {'conversation_id': 'cnv', 'cursor': 'after', 'events': []},
    {'conversation_id': 'cnv', 'cursor': 'after', 'events': [], 'has_more': 'yes',
     'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'},
    {'conversation_id': 'other', 'cursor': 'after', 'events': [], 'has_more': False,
     'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'},
])
def test_invalid_event_page_never_advances_cursor(monkeypatch, bad_page):
    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        if request.method == 'POST':
            return httpx.Response(201 if request.url.path == '/conversations' else 202, json=_page(cursor='before'))
        return httpx.Response(200, json=bad_page)
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0, message_id='start')
            with pytest.raises(ProtocolError):
                await conversation.read_events(wait=0)
            assert conversation.cursor == 'before'
    asyncio.run(exercise())


def test_oversized_wire_response_is_unknown(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        return httpx.Response(200, content=b'x' * (1024 * 1024 + 1))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(OutcomeUnknown):
                await conversation.send('hello', wait=0, message_id='fixed')
            assert conversation.uncertain_message_id == 'fixed'
    asyncio.run(exercise())


def test_concurrent_sends_start_one_conversation(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    paths = []
    async def handler(request):
        paths.append(request.url.path)
        await asyncio.sleep(0)
        return httpx.Response(201 if request.url.path == '/conversations' else 202, json=_page())
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await asyncio.gather(conversation.send('first', wait=0, message_id='one'),
                                 conversation.send('second', wait=0, message_id='two'))
    asyncio.run(exercise())
    assert paths == ['/conversations', '/conversations/cnv/messages']


def test_hermes_redacts_untrusted_protocol_error(monkeypatch):
    from poppy_agent import hermes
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


def test_expired_cursor_restarts_and_deduplicates_previously_delivered_events(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    event = {'id': 'evt_1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
             'message': {'id': 'msg_1', 'role': 'company', 'author': {'type': 'agent'}, 'text': 'Hello'}}
    next_event = dict(event, id='evt_2')
    queries = []
    async def handler(request):
        if request.method == 'POST':
            return httpx.Response(201, json=_page(cursor='first', events=[event]))
        queries.append(request.url.params.get('cursor'))
        if len(queries) == 1:
            return httpx.Response(410, json={'error': 'cursor_expired'})
        return httpx.Response(200, json=_page(cursor='recovered', events=[event, next_event]))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            first = await conversation.send('start', wait=0, message_id='start')
            assert [e['id'] for e in first.events] == ['evt_1']
            page = await conversation.read_events(wait=0)
            assert [e['id'] for e in page.events] == ['evt_2']
            assert conversation.cursor == 'recovered'
    asyncio.run(exercise())
    assert queries == ['first', None]


def test_events_returned_by_uncertain_retry_are_not_delivered_twice(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    event = {'id': 'evt_retry', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
             'message': {'id': 'msg_company', 'role': 'company', 'author': {'type': 'agent'}, 'text': 'Hello'}}
    calls = 0
    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(201, json=_page(cursor='before'))
        if calls == 2:
            raise httpx.ReadTimeout('lost response', request=request)
        if calls == 3:
            return httpx.Response(200, json=_page(cursor='read'))
        if calls == 4:
            assert request.url.params['cursor'] == 'before'
            return httpx.Response(202, json=_page(cursor='retry', events=[event]))
        assert request.url.params['cursor'] == 'read'
        return httpx.Response(200, json=_page(cursor='new', events=[event]))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0, message_id='start')
            with pytest.raises(OutcomeUnknown):
                await conversation.send('follow', wait=0, message_id='fixed')
            await conversation.read_events(wait=0)
            retry = await conversation.send('follow', wait=0, message_id='fixed')
            assert [e['id'] for e in retry.events] == ['evt_retry']
            assert conversation.cursor == 'read'
            page = await conversation.read_events(wait=0)
            assert page.events == []
    asyncio.run(exercise())


@pytest.mark.parametrize(('retry_after', 'malformed'), [('1', False), ('http-date', False), ('1', True)])
def test_retry_after_delays_next_request(monkeypatch, retry_after, malformed):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    requests = []
    if retry_after == 'http-date':
        retry_after = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=2), usegmt=True)
    async def handler(request):
        requests.append(request.method)
        if request.method == 'POST':
            return httpx.Response(201, json=_page(cursor='first'))
        if requests.count('GET') == 1:
            return httpx.Response(429, headers={'Retry-After': retry_after}, content=b'{broken' if malformed else b'{"error":"rate_limited"}')
        return httpx.Response(200, json=_page(cursor='second'))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0, message_id='start')
            with pytest.raises(ProtocolError):
                await conversation.read_events(wait=0)
            from poppy_agent.conversation import RetryLater
            with pytest.raises(RetryLater) as error:
                await conversation.read_events(wait=0)
            assert error.value.retry_after >= 1
            assert requests == ['POST', 'GET']
            await asyncio.sleep(error.value.retry_after)
            page = await conversation.read_events(wait=0)
            assert page.cursor == 'second'
            assert requests == ['POST', 'GET', 'GET']
    asyncio.run(exercise())


def test_discarding_failed_delivery_allows_event_to_be_returned_again(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    event = {'id': 'evt_1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
             'message': {'id': 'msg_1', 'role': 'company', 'author': {'type': 'agent'}, 'text': 'Hello'}}
    async def handler(request):
        if request.method == 'POST':
            return httpx.Response(201, json=_page(cursor='before'))
        assert request.url.params['cursor'] == 'before'
        return httpx.Response(200, json=_page(cursor='after', events=[event]))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0, message_id='start')
            page = await conversation.read_events(wait=0)
            assert [e['id'] for e in page.events] == ['evt_1']
            # The host could not display this page and restores its previous cursor.
            conversation.cursor = 'before'
            conversation.discard_pending_events()
            page = await conversation.read_events(wait=0)
            assert [e['id'] for e in page.events] == ['evt_1']
    asyncio.run(exercise())


def test_compressed_conversation_response_is_rejected(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())

    async def handler(request):
        assert request.headers['accept-encoding'] == 'identity'
        return httpx.Response(201, headers={'Content-Encoding': 'gzip'}, content=b'not-gzip')

    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(OutcomeUnknown):
                await conversation.send('start', wait=0, message_id='start')
    asyncio.run(exercise())


def test_hermes_reports_rate_limit_without_blocking(monkeypatch):
    from poppy_agent import hermes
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

@pytest.mark.parametrize('code', ['cursor_expired', 'invalid_cursor'])
def test_post_cursor_error_keeps_message_outcome_unknown(monkeypatch, code):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        return httpx.Response(400, json={'error': code})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(OutcomeUnknown) as exc:
                await conversation.send('hello', wait=0, message_id='fixed')
            assert exc.value.message_id == conversation.uncertain_message_id == 'fixed'
    asyncio.run(exercise())


def test_cursor_recovery_with_null_cursor_does_not_reuse_expired_cursor(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    queries = []
    async def handler(request):
        if request.method == 'POST':
            return httpx.Response(201, json=_page(cursor='expired'))
        queries.append(request.url.params.get('cursor'))
        if len(queries) == 1:
            return httpx.Response(410, json={'error': 'cursor_expired'})
        return httpx.Response(200, json=_page(cursor=None))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0)
            await conversation.read_events(wait=0)
            assert conversation.cursor is None
            await conversation.read_events(wait=0)
    asyncio.run(exercise())
    assert queries == ['expired', None, None]


def test_hermes_concurrent_sessions_and_start_limit(monkeypatch):
    from poppy_agent import hermes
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


@pytest.mark.parametrize('status,content', [(410, b'not json'), (410, b'{"error":"other"}'),
                                             (400, b'not json'), (400, b'{"error":"untrusted detail"}'),
                                             (400, b'{"error":"bad_gateway"}'),
                                             (422, b'{"error":"cursor_expired"}')])
def test_ambiguous_client_error_preserves_message_id(monkeypatch, status, content):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        return httpx.Response(status, content=content)
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(OutcomeUnknown) as exc:
                await conversation.send('hello', wait=0, message_id='fixed')
            assert exc.value.message_id == conversation.uncertain_message_id == 'fixed'
    asyncio.run(exercise())


@pytest.mark.parametrize('status,code', [
    (400, 'invalid_session'), (400, 'session_ended'), (400, 'version_unsupported'),
    (400, 'invalid_request'), (403, 'extension_required'), (404, 'conversation_not_found'),
    (409, 'conversation_closed'), (409, 'direct_conversation_open'),
    (409, 'request_id_conflict'), (409, 'version_mismatch'),
])
def test_post_definitive_protocol_rejections(monkeypatch, status, code):
    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        return httpx.Response(status, json={'error': code})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(ProtocolError) as exc:
                await conversation.send('hello', wait=0, message_id='fixed')
            assert exc.value.code == code
            assert conversation.uncertain_message_id is None
    asyncio.run(exercise())
