import asyncio
import base64
import hashlib
import json

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.oauth as openapi_module
from poppy_agent.conversation import (
    ProtocolError,
    SignedOutConversation,
    Signer,
    UnsupportedConversation,
)
from poppy_agent.oauth import Tokens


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
    from types import SimpleNamespace

    import poppy_agent

    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': endpoint}]}})

    async def safe_url(url):
        assert url.startswith('https://example.com/')

    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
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


@pytest.mark.parametrize('role,author_type,expected_role,expected_author', [
    ('future_role', 'future_author', 'company', 'agent'),
    ('company', 'human', 'company', 'human'),
    ('user', 'agent', 'user', 'agent'),
])
def test_message_roles_and_authors_use_conservative_fallbacks(monkeypatch, role, author_type, expected_role, expected_author):
    event = {'id': 'evt_1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
             'message': {'id': 'msg_1', 'role': role, 'author': {'type': author_type}, 'text': 'Hello'}}

    async def handler(request):
        return httpx.Response(201, json=_page(cursor='evt_1', events=[event]))

    _install_company(monkeypatch, handler)

    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            response = await conversation.send('Hello', wait=0)
            message = response.events[0]['message']
            assert message['role'] == expected_role
            assert message['author']['type'] == expected_author

    asyncio.run(exercise())


def test_signed_requests_have_independently_verifiable_delegation_and_session(monkeypatch):
    import base64
    import time

    key = ec.generate_private_key(ec.SECP256R1())
    requests = []

    async def handler(request):
        header, _claims, _ = request.headers['poppy-session'].split('.')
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


@pytest.mark.parametrize('status,unknown', [(401, True), (408, True), (429, False), (500, True)])
def test_send_http_errors_preserve_outcome_semantics(monkeypatch, status, unknown):
    from poppy_agent.conversation import OutcomeUnknown, ProtocolError, RetryLater
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        return httpx.Response(status, json={'error': 'unauthorized'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            expected = OutcomeUnknown if unknown else (RetryLater if status == 429 else ProtocolError)
            with pytest.raises(expected):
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


@pytest.mark.parametrize('allowed', [True, False])
def test_external_endpoint_requires_host_authorization(monkeypatch, allowed):
    import poppy_agent
    from poppy_agent import DiscoveryError
    from poppy_agent.conversation import Signer

    requests, decisions = [], []
    async def handler(request):
        requests.append(request)
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler, endpoint='https://api.example.net/conversations')
    async def safe_url(url):
        assert url == 'https://api.example.net/conversations'
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe_url)
    def authorize(url):
        decisions.append(url)
        return allowed
    async def exercise():
        conversation = SignedOutConversation('example.com', client_id='https://agent.example/client.json',
            pairwise_user_id='user-1', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key'),
            authorize_destination=authorize)
        if allowed:
            async with conversation:
                await conversation.send('hello', wait=0)
        else:
            with pytest.raises(DiscoveryError):
                async with conversation:
                    pass
    asyncio.run(exercise())
    assert decisions == ['https://api.example.net/conversations']
    assert len(requests) == (1 if allowed else 0)
    if requests:
        import base64
        assert requests[0].url.host == 'api.example.net'
        payload = requests[0].headers['poppy-session'].split('.')[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
        assert claims['htu'] == 'https://api.example.net/conversations'
        assert claims['aud'] == 'https://example.com'


def test_redirected_company_requires_authorization(monkeypatch):
    from types import SimpleNamespace

    import poppy_agent
    from poppy_agent import DiscoveryError
    from poppy_agent.conversation import Signer

    async def discover(_domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0',
            source_url='https://example.com/.well-known/poppy.json', document={
                'organization': {'name': 'Example', 'domain': 'example.com'},
                'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    decisions = []
    def make(authorize=None):
        return SignedOutConversation('www.example.com', client_id='https://agent.example/client.json',
            pairwise_user_id='user-1', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key'),
            authorize_destination=authorize)
    async def exercise():
        with pytest.raises(ValueError):
            async with make():
                pass
        with pytest.raises(DiscoveryError):
            async with make(lambda _url: False):
                pass
        async with make(lambda url: decisions.append(url) or True):
            pass
    asyncio.run(exercise())
    assert decisions == ['https://example.com/.well-known/poppy.json']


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

    import poppy_agent
    from poppy_agent.conversation import ProtocolError
    clock = [1000.0]
    monkeypatch.setattr(poppy_agent.time, 'monotonic', lambda: clock[0])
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
            clock[0] += error.value.retry_after + 0.1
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


def test_close_retries_same_request_after_lost_response_and_keeps_reads(monkeypatch):
    from poppy_agent.conversation import CloseOutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    closes = []

    async def handler(request):
        if request.url.path.endswith('/close'):
            closes.append((str(request.url), request.content))
            if len(closes) == 1:
                raise httpx.ReadTimeout('lost response', request=request)
            return httpx.Response(202, json={'conversation_id': 'cnv'})
        if request.method == 'GET':
            return httpx.Response(200, json=_page(cursor='after'))
        return httpx.Response(201, json=_page(cursor='before'))

    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0)
            with pytest.raises(CloseOutcomeUnknown) as error:
                await conversation.close(request_id='close_1')
            assert error.value.request_id == conversation.uncertain_close_id == 'close_1'
            with pytest.raises(CloseOutcomeUnknown):
                await conversation.send('follow', wait=0)
            with pytest.raises(CloseOutcomeUnknown):
                await conversation.close(request_id='different')
            await conversation.read_events(wait=0)
            receipt = await conversation.close(request_id='close_1')
            assert receipt.conversation_id == 'cnv'
            assert conversation.uncertain_close_id is None
            assert conversation.cursor == 'after'
            with pytest.raises(ValueError):
                await conversation.send('too late', wait=0)
            page = await conversation.read_events(wait=0)
            assert page.closed is False
    asyncio.run(exercise())
    assert closes == [('https://example.com/conversations/cnv/close', b'{"id":"close_1"}')] * 2


def test_cancelled_close_retains_request_id(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    dispatched = asyncio.Event()
    async def handler(request):
        if request.url.path.endswith('/close'):
            dispatched.set()
            await asyncio.Event().wait()
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0)
            task = asyncio.create_task(conversation.close(request_id='close_1'))
            await dispatched.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert conversation.uncertain_close_id == 'close_1'
    asyncio.run(exercise())


def test_close_rejection_and_unresolved_send(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown, ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    async def handler(request):
        if request.url.path.endswith('/close'):
            return httpx.Response(404, json={'error': 'conversation_not_found'})
        if request.url.path.endswith('/messages'):
            raise httpx.ReadTimeout('lost response', request=request)
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(ValueError):
                await conversation.close()
            await conversation.send('start', wait=0)
            with pytest.raises(ProtocolError) as error:
                await conversation.close(request_id='close_1')
            assert error.value.code == 'conversation_not_found'
            assert conversation.uncertain_close_id is None
            with pytest.raises(OutcomeUnknown):
                await conversation.send('follow', wait=0, message_id='msg_1')
            with pytest.raises(OutcomeUnknown):
                await conversation.close(request_id='close_2')
    asyncio.run(exercise())


@pytest.mark.parametrize('operation', ['create', 'send', 'read', 'close'])
def test_session_ended_retries_same_request_in_new_session(monkeypatch, operation):
    import base64
    key = ec.generate_private_key(ec.SECP256R1())
    calls = []
    async def handler(request):
        claims = request.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(claims + '=' * (-len(claims) % 4)))['sid']
        calls.append((request.method, str(request.url), request.content, sid))
        if (operation == 'create' and len(calls) == 1) or (operation != 'create' and len(calls) == 2):
            return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(200 if request.method == 'GET' else (201 if request.url.path == '/conversations' else 202),
                              json=_page(cursor='cursor'))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            if operation != 'create':
                await conversation.send('start', wait=0, message_id='start')
            if operation == 'read':
                await conversation.read_events(wait=0)
            elif operation == 'close':
                await conversation.close(request_id='close_1')
                assert conversation.uncertain_close_id is None
            else:
                await conversation.send('hello', wait=0, message_id='fixed')
            assert conversation.conversation_id == 'cnv'
            assert conversation.cursor == 'cursor'
            assert conversation.uncertain_message_id is None
    asyncio.run(exercise())
    before, after = calls[-2:]
    assert before[:3] == after[:3]
    assert before[3] != after[3]


def test_session_recovery_unknown_send_preserves_id(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    calls = []
    async def handler(request):
        calls.append(request.content)
        if len(calls) == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        if len(calls) == 2:
            raise httpx.ReadTimeout('lost response', request=request)
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(OutcomeUnknown):
                await conversation.send('hello', wait=0, message_id='fixed')
            assert conversation.uncertain_message_id == 'fixed'
            await conversation.send('hello', wait=0, message_id='fixed')
    asyncio.run(exercise())
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]


def test_session_ended_retry_stops_after_second_rejection(monkeypatch):
    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    calls = []
    async def handler(request):
        calls.append(request)
        return httpx.Response(400, json={'error': 'session_ended'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            with pytest.raises(ProtocolError) as exc:
                await conversation.send('hello', wait=0, message_id='fixed')
            assert exc.value.code == 'session_ended'
            assert conversation.uncertain_message_id is None
    asyncio.run(exercise())
    assert len(calls) == 2


def test_session_recovery_unknown_close_preserves_id(monkeypatch):
    from poppy_agent.conversation import CloseOutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    closes = []
    async def handler(request):
        if not request.url.path.endswith('/close'):
            return httpx.Response(201, json=_page())
        closes.append(request.content)
        if len(closes) == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        if len(closes) == 2:
            raise httpx.ReadTimeout('lost response', request=request)
        return httpx.Response(202, json={'conversation_id': 'cnv'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(key) as conversation:
            await conversation.send('start', wait=0)
            with pytest.raises(CloseOutcomeUnknown):
                await conversation.close(request_id='close_1')
            assert conversation.uncertain_close_id == 'close_1'
            await conversation.close(request_id='close_1')
    asyncio.run(exercise())
    assert closes == [b'{"id":"close_1"}'] * 3

@pytest.mark.parametrize('operation', ['create', 'send', 'read', 'close'])
def test_version_recovery_rediscover_and_retry_once(monkeypatch, operation):
    import base64

    import poppy_agent
    requests = []
    async def handler(request):
        claims = request.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(claims + '=' * (-len(claims) % 4)))['sid']
        requests.append((request.method, request.url.path, request.content, sid))
        if len(requests) == (1 if operation == 'create' else 2):
            return httpx.Response(400, json={'error': 'version_unsupported'})
        return httpx.Response(200 if request.method == 'GET' else (201 if request.url.path == '/conversations' else 202), json=_page())
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    discoveries = []
    async def discover(domain):
        company = await original(domain)
        discoveries.append(domain)
        company.protocol_version = '1.1' if len(discoveries) == 1 else '1.0'
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            if operation != 'create':
                await conversation.send('start', wait=0)
            if operation == 'read':
                await conversation.read_events(wait=0)
            elif operation == 'close':
                await conversation.close(request_id='close_1')
            else:
                await conversation.send('hello', wait=0, message_id='fixed')
    asyncio.run(exercise())
    assert len(discoveries) == 2
    before, after = requests[-2:]
    assert before[:3] == after[:3]
    assert before[3] != after[3]


def test_version_recovery_stops_if_version_unchanged(monkeypatch):
    from poppy_agent.conversation import ProtocolError
    requests = []
    async def handler(request):
        requests.append(request)
        return httpx.Response(400, json={'error': 'version_unsupported'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            with pytest.raises(ProtocolError, match='Company rejected') as exc:
                await conversation.send('hello', wait=0)
            assert exc.value.code == 'version_unsupported'
            assert conversation.uncertain_message_id is None
    asyncio.run(exercise())
    assert len(requests) == 1


def test_version_recovery_does_not_send_to_untrusted_endpoint(monkeypatch):
    import poppy_agent
    from poppy_agent.conversation import ProtocolError
    requests = []
    async def handler(request):
        requests.append(request)
        return httpx.Response(400, json={'error': 'version_unsupported'})
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        if requests:
            company.protocol_version = '1.1'
            company.document['agent']['protocols'][0]['endpoint'] = 'https://other.example/conversations'
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            with pytest.raises(ProtocolError) as exc:
                await conversation.send('private', wait=0)
            assert exc.value.code == 'version_unsupported'
            assert conversation.uncertain_message_id is None
    asyncio.run(exercise())
    assert len(requests) == 1


def test_version_recovery_retry_unknown_preserves_message_id(monkeypatch):
    import poppy_agent
    from poppy_agent.conversation import OutcomeUnknown
    requests = []
    async def handler(request):
        requests.append(request.content)
        if len(requests) == 1:
            return httpx.Response(400, json={'error': 'version_unsupported'})
        raise httpx.ReadTimeout('lost response', request=request)
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        if requests:
            company.protocol_version = '1.1'
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            with pytest.raises(OutcomeUnknown):
                await conversation.send('hello', wait=0, message_id='fixed')
            assert conversation.uncertain_message_id == 'fixed'
    asyncio.run(exercise())
    assert len(requests) == 2 and requests[0] == requests[1]


def test_handoff_unknown_requires_identical_retry_and_reads_state(monkeypatch):
    from poppy_agent.conversation import HandoffOutcomeUnknown
    calls = []
    async def handler(request):
        calls.append((request.url.path, request.content))
        if len(calls) == 1:
            return httpx.Response(201, json=_page(cursor='evt_1'))
        if len(calls) == 2:
            raise httpx.ReadTimeout('lost', request=request)
        if request.method == 'GET':
            return httpx.Response(200, json=dict(_page(cursor='evt_2'), handoff='pending', responder='human'))
        return httpx.Response(202, json={'conversation_id': 'cnv'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('start', wait=0)
            with pytest.raises(HandoffOutcomeUnknown):
                await c.request_handoff(request_id='h1')
            with pytest.raises(HandoffOutcomeUnknown):
                await c.cancel_handoff(request_id='h1')
            with pytest.raises(HandoffOutcomeUnknown):
                await c.send('next')
            page = await c.read_events(wait=0)
            assert page.handoff == 'pending' and page.responder == 'human'
            await c.request_handoff(request_id='h1')
            await c.cancel_handoff(request_id='h2')
    asyncio.run(exercise())
    assert calls[1] == calls[3]
    assert calls[4][0] == '/conversations/cnv/handoff/cancel'
    assert json.loads(calls[4][1]) == {'id': 'h2'}


@pytest.mark.parametrize('opening', ['text', 'event'])
def test_direct_conversation_and_user_authorship(monkeypatch, opening):
    calls = []
    async def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(201 if len(calls) == 1 else 202, json=_page('direct', 'evt_1'))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.start_direct('parent', text='Exact user words' if opening == 'text' else None,
                                 user_requested_event_id='evt_request' if opening == 'event' else None, wait=0, request_id='start')
            await c.send_user('Unchanged reply', wait=0, message_id='follow')
    asyncio.run(exercise())
    assert calls[0]['parent_conversation_id'] == 'parent'
    if opening == 'event':
        assert calls[0]['user_requested_event_id'] == 'evt_request' and 'message' not in calls[0]
    else:
        assert calls[0]['message'] == {'author': {'type': 'human'}, 'text': 'Exact user words'}
    assert calls[1]['message'] == {'author': {'type': 'human'}, 'text': 'Unchanged reply'}


def test_direct_start_unknown_retries_only_identical_user_request(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    requests = []
    async def handler(request):
        requests.append(request.content)
        if len(requests) == 1:
            raise httpx.ReadTimeout('lost', request=request)
        return httpx.Response(201, json=_page('direct'))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(OutcomeUnknown):
                await c.start_direct('parent', user_requested_event_id='evt', request_id='start', wait=0)
            with pytest.raises(OutcomeUnknown):
                await c.start_direct('other', user_requested_event_id='evt', request_id='start', wait=0)
            with pytest.raises(OutcomeUnknown):
                await c.send('not the same', message_id='start', wait=0)
            await c.start_direct('parent', user_requested_event_id='evt', request_id='start', wait=0)
    asyncio.run(exercise())
    assert requests[0] == requests[1]


@pytest.mark.parametrize('kind', ['send', 'direct', 'handoff', 'cancel'])
@pytest.mark.parametrize('rejection', [False, True])
def test_replay_rejection_resolves_only_definitive_mutation(monkeypatch, kind, rejection):
    from poppy_agent.conversation import (
        HandoffOutcomeUnknown,
        OutcomeUnknown,
        ProtocolError,
    )
    requests = []
    async def handler(request):
        requests.append((str(request.url), request.content))
        if kind != 'direct' and len(requests) == 1:
            return httpx.Response(201, json=_page(cursor='original'))
        attempt = len(requests) - (kind != 'direct')
        if attempt == 1:
            raise httpx.ReadTimeout('lost', request=request)
        if attempt == 2:
            return httpx.Response(409 if rejection else 503, json={'error': 'direct_conversation_open' if rejection else 'unavailable'})
        return httpx.Response(201 if kind == 'direct' else 202, json=_page('cnv', 'next'))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            if kind != 'direct':
                await c.send('start', wait=0, message_id='initial')
            async def mutation():
                if kind == 'direct':
                    return await c.start_direct('parent', user_requested_event_id='evt', wait=0, request_id='same')
                if kind == 'send':
                    return await c.send('exact', wait=0, message_id='same')
                return await (c.request_handoff(request_id='same') if kind == 'handoff' else c.cancel_handoff(request_id='same'))
            unknown = HandoffOutcomeUnknown if kind in ('handoff', 'cancel') else OutcomeUnknown
            with pytest.raises(unknown):
                await mutation()
            with pytest.raises(ProtocolError if rejection else unknown):
                await mutation()
            assert (c.uncertain_handoff is not None if kind in ('handoff', 'cancel') else c.uncertain_message_id is not None) is not rejection
            if rejection:
                await c.send('next', wait=0, message_id='next')
            else:
                with pytest.raises(unknown):
                    await c.send('different', wait=0, message_id='different')
    asyncio.run(exercise())
    offset = kind != 'direct'
    assert requests[offset] == requests[offset + 1]


@pytest.mark.parametrize('kind', ['send', 'handoff'])
def test_replay_invalid_session_does_not_resolve_prior_uncertainty(monkeypatch, kind):
    from poppy_agent.conversation import (
        HandoffOutcomeUnknown,
        OutcomeUnknown,
        ProtocolError,
    )
    calls = []
    async def handler(request):
        calls.append(request.content)
        if len(calls) == 1:
            return httpx.Response(201, json=_page())
        if len(calls) == 2:
            raise httpx.ReadTimeout('lost', request=request)
        return httpx.Response(400, json={'error': 'invalid_session'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('start', wait=0)
            async def mutation():
                return await (c.send('text', wait=0, message_id='fixed') if kind == 'send' else c.request_handoff(request_id='fixed'))
            unknown = OutcomeUnknown if kind == 'send' else HandoffOutcomeUnknown
            with pytest.raises(unknown):
                await mutation()
            with pytest.raises(ProtocolError):
                await mutation()
            with pytest.raises(unknown):
                await c.send('different', wait=0)
    asyncio.run(exercise())
    assert calls[1] == calls[2]


def test_conversation_coverage_same_session_and_renewal(monkeypatch):
    import base64

    import poppy_agent
    import poppy_agent.session as sessions
    from poppy_agent.conversation import ProtocolError
    seen = []
    sent = 0
    async def handler(request):
        nonlocal sent
        claims = request.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(claims + '=' * (-len(claims) % 4)))['sid']
        seen.append((request.url.path, sid))
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Close account'}]})
        sent += 1
        if sent == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        company.document['tasks'] = {'endpoint': 'https://example.com/tasks'}
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def safe(url): pass
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            with pytest.raises(ProtocolError, match='host review'):
                await conversation.send('Find business details', wait=0)
            assert conversation.uncertain_message_id is None
            assert conversation.coverage['excluded_tasks'][0]['task'] == 'Close account'
            conversation.approve_task_coverage(lambda coverage: True, task="Find business details")
            with pytest.raises(ProtocolError) as exc:
                await conversation.send('Find business details', wait=0)
            assert exc.value.code == 'coverage_required' and conversation.uncertain_message_id is None
            assert seen[0][1] == seen[1][1] and seen[2][1] != seen[1][1]
            assert seen[2][0] == '/tasks' and len(seen) == 3
            conversation.approve_task_coverage(lambda coverage: True, task="Find business details")
            await conversation.send('Find business details', wait=0)
            assert seen[-1][1] == seen[2][1]
            with pytest.raises(ProtocolError, match='host review'):
                await conversation.send('Close account', wait=0)
            assert len(seen) == 4
    asyncio.run(run())


def test_coverage_itself_recovers_after_session_ends(monkeypatch):
    import base64

    import poppy_agent
    import poppy_agent.session as sessions
    seen = []
    async def handler(request):
        part = request.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(part + '=' * (-len(part) % 4)))['sid']
        seen.append((request.url.path, sid))
        if len(seen) == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': []})
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        company.document['tasks'] = {'endpoint': 'https://example.com/tasks'}
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def safe(url): pass
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            await conversation.send('Hello', wait=0)
    asyncio.run(run())
    assert [path for path, _ in seen] == ['/tasks', '/tasks', '/conversations']
    assert seen[0][1] != seen[1][1] == seen[2][1]


def test_coverage_cross_host_requires_operator_authorization(monkeypatch):
    import poppy_agent
    import poppy_agent.session as sessions
    calls = []
    async def handler(request):
        calls.append(request)
        return httpx.Response(200, json={'excluded_tasks': []})
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        company.document['tasks'] = {'endpoint': 'https://other.example/tasks'}
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def safe(url): pass
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            with pytest.raises(ValueError, match='Destination'):
                await conversation.send('Hello', wait=0)
            assert conversation.uncertain_message_id is None
    asyncio.run(run())
    assert not calls


def test_coverage_preserves_unknown_send_outcome(monkeypatch):
    import poppy_agent
    import poppy_agent.session as sessions
    from poppy_agent.conversation import OutcomeUnknown
    async def handler(request):
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': []})
        raise httpx.ReadTimeout('lost response', request=request)
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        company.document['tasks'] = {'endpoint': 'https://example.com/tasks'}
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def safe(url): pass
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as conversation:
            with pytest.raises(OutcomeUnknown) as error:
                await conversation.send('Hello', wait=0, message_id='fixed')
            assert error.value.message_id == conversation.uncertain_message_id == 'fixed'
    asyncio.run(run())




def decode(token):
    value = token.split('.')[1]
    return json.loads(base64.urlsafe_b64decode(value + '=' * (-len(value) % 4)))


def conversation(key, **kwargs):
    return SignedOutConversation('example.com', client_id='https://agent.example/agent.json',
                                 pairwise_user_id='user-1', signer=Signer(key, 'identity'), **kwargs)


def tokens(key, *, kind='Bearer', user='user-1', resource=None):
    return Tokens('private-access', kind, 'private-refresh', frozenset({'read'}), key,
                  issuer='https://example.com', client_id='https://agent.example/agent.json',
                  user_id=user, resource=resource)


@pytest.mark.parametrize('kind', ['Bearer', 'DPoP'])
def test_signed_in_continuity_and_detach(monkeypatch, kind):
    key = ec.generate_private_key(ec.SECP256R1())
    requests = []
    async def handler(req):
        requests.append(req)
        if len(requests) == 1:
            return httpx.Response(201, json=_page(cursor='one'))
        if len(requests) == 2 and kind == 'DPoP':
            return httpx.Response(401, headers={'www-authenticate': 'DPoP error="use_dpop_nonce"', 'dpop-nonce': 'nonce'})
        if 'authorization' not in req.headers:
            return httpx.Response(401, headers={'www-authenticate': 'Bearer scope="read"'}, content=b'')
        return httpx.Response(200, json=_page(cursor='two'))
    async def metadata(*args, **kwargs): return None, None
    _install_company(monkeypatch, handler)
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            await c.send('question', wait=0)
            original_sid, original_id = c.sid, c.conversation_id
            await c.attach_account(tokens(key, kind=kind), account_key='verified-account', required_scopes={'read'}, authorize_account=lambda method, url, body: url.startswith('https://example.com/conversations/'))
            await c.read_events(wait=0)
            assert (c.sid, c.conversation_id) == (original_sid, original_id)
            await c.detach_account()
            with pytest.raises(ProtocolError) as exc:
                await c.read_events(wait=0)
            assert (exc.value.status_code, exc.value.code, exc.value.required_scope) == (401, 'insufficient_scope', 'read')
            assert (c.sid, c.conversation_id) == (original_sid, original_id)
    asyncio.run(run())
    claims = [decode(r.headers['poppy-session']) for r in requests]
    assert len({claim['sid'] for claim in claims}) == 1
    assert 'ath' not in claims[0] and 'ath' not in claims[-1]
    expected = base64.urlsafe_b64encode(hashlib.sha256(b'private-access').digest()).rstrip(b'=').decode()
    assert all(c['ath'] == expected for c in claims[1:-1])
    assert 'authorization' not in requests[0].headers and 'authorization' not in requests[-1].headers
    if kind == 'DPoP':
        _, proof = _verify_es256(requests[-2].headers['dpop'], key.public_key())
        assert proof['nonce'] == 'nonce' and proof['ath'] == expected
        assert proof['htm'] == 'GET' and proof['htu'] == 'https://example.com/conversations/cnv/events'
    for req in requests:
        header = json.loads(base64.urlsafe_b64decode(req.headers['poppy-session'].split('.')[0] + '=='))
        _, delegation = _verify_es256(header['poppy_dlg'], key.public_key())
        jwk = delegation['cnf']['jwk']
        number = lambda v: int.from_bytes(base64.urlsafe_b64decode(v + '=' * (-len(v) % 4)), 'big')
        public = ec.EllipticCurvePublicNumbers(number(jwk['x']), number(jwk['y']), ec.SECP256R1()).public_key()
        _verify_es256(req.headers['poppy-session'], public)


def test_wrong_user_scope_and_account_are_rejected(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    _install_company(monkeypatch, lambda req: httpx.Response(500))
    async def run():
        async with conversation(key) as c:
            for token, scopes in [(tokens(key, user='other'), {'read'}), (tokens(key), {'write'})]:
                with pytest.raises(ValueError):
                    await c.attach_account(token, account_key='account-a', required_scopes=scopes, authorize_account=lambda method, url, body: True)
            await c.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            await c.detach_account()
            with pytest.raises(ValueError):
                await c.attach_account(tokens(key), account_key='account-b', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
    asyncio.run(run())


def test_signed_in_only_requires_explicit_opt_in_and_credentials(monkeypatch):
    from types import SimpleNamespace

    import poppy_agent
    key = ec.generate_private_key(ec.SECP256R1())
    requests = []
    async def discover(_):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'domain': 'example.com'}, 'agent': {'protocols': [
                {'type': 'poppy', 'endpoint': 'https://example.com/conversations', 'access': 'signed_in'}]}})
    async def safe(_): pass
    async def metadata(*args, **kwargs): return None, None
    def handler(req):
        requests.append(req)
        return httpx.Response(201, json=_page())
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        with pytest.raises(UnsupportedConversation):
            async with conversation(key): pass
        async with conversation(key, allow_signed_in_only=True) as c:
            with pytest.raises(ProtocolError) as exc: await c.send('question', wait=0)
            assert exc.value.code == 'account_required' and c.uncertain_message_id is None and not requests
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            await c.send('question', wait=0)
            assert requests[-1].headers['authorization'] == 'Bearer private-access'
    asyncio.run(run())


def test_resource_and_per_request_denial_do_not_dispatch(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    sent = []
    _install_company(monkeypatch, lambda req: sent.append(req) or httpx.Response(201, json=_page()))
    async def custom_resource(*args, **kwargs):
        return {'resource': 'https://example.com/conversations', 'authorization_servers': ['https://example.com']}, None
    monkeypatch.setattr(openapi_module, '_fetch', custom_resource)
    async def run():
        async with conversation(key) as c:
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            with pytest.raises(ProtocolError) as exc: await c.send('question', wait=0)
            assert exc.value.code == 'account_preflight_failed' and c.uncertain_message_id is None and not sent
            await c.attach_account(tokens(key, resource='https://example.com/conversations'), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: False)
            with pytest.raises(ProtocolError): await c.send('question', wait=0)
            assert c.uncertain_message_id is None and not sent
    asyncio.run(run())


def test_server_ended_session_rotates_sid_and_keeps_conversation(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    requests = []
    def handler(req):
        requests.append(req)
        if len(requests) == 1: return httpx.Response(201, json=_page(cursor='one'))
        if len(requests) == 2: return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(200, json=_page(cursor='two'))
    _install_company(monkeypatch, handler)
    async def metadata(*args, **kwargs): return None, None
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            await c.send('question', wait=0)
            old_sid = c.sid
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            await c.read_events(wait=0)
            assert c.sid != old_sid and c.conversation_id == 'cnv'
    asyncio.run(run())
    assert decode(requests[1].headers['poppy-session'])['sid'] != decode(requests[2].headers['poppy-session'])['sid']


def test_account_challenge_surfaces_safe_scope_and_resource(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    async def metadata(*args, **kwargs): return None, None
    def handler(req):
        return httpx.Response(401, headers={'www-authenticate': 'Bearer error="invalid_token", scope="read", resource_metadata="https://example.com/.well-known/oauth-protected-resource/conversations"'}, content=b'<html>ignored</html>')
    _install_company(monkeypatch, handler)
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            with pytest.raises(ProtocolError) as exc: await c.send('question', wait=0)
            assert (exc.value.code, exc.value.required_scope) == ('invalid_token', 'read')
            assert exc.value.resource_metadata == 'https://example.com/.well-known/oauth-protected-resource/conversations'
            assert c.uncertain_message_id is None
    asyncio.run(run())


def test_revoking_all_held_refresh_tokens_then_detach_preserves_open_conversation(monkeypatch):
    from types import SimpleNamespace

    from poppy_agent.oauth import DeviceSignIn
    key = ec.generate_private_key(ec.SECP256R1())
    revoked = []
    conversation_requests = []
    def conversation_handler(req):
        conversation_requests.append(req)
        if len(conversation_requests) == 1: return httpx.Response(201, json=_page())
        if 'authorization' not in req.headers:
            return httpx.Response(401, headers={'www-authenticate': 'Bearer scope="read"'})
        return httpx.Response(200, json=_page())
    def issuer_handler(req):
        from urllib.parse import parse_qs
        data = parse_qs(req.content.decode())
        revoked.append(data['token'][0])
        return httpx.Response(200)
    _install_company(monkeypatch, conversation_handler)
    async def metadata(*args, **kwargs): return None, None
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    issuer = SimpleNamespace(identifier='https://example.com', issuer_metadata={
        'issuer': 'https://example.com', 'revocation_endpoint': 'https://example.com/revoke'},
        organization={'domain': 'example.com'}, document={})
    issuer_http = httpx.AsyncClient(transport=httpx.MockTransport(issuer_handler))
    async def run():
        async with conversation(key) as c:
            await c.send('question', wait=0)
            sid, cid = c.sid, c.conversation_id
            first, second = tokens(key), tokens(key)
            second.refresh_token = 'another-refresh'
            await c.attach_account(first, account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            await c.read_events(wait=0)
            flow = DeviceSignIn(issuer, c.client_id, Signer(key, 'identity'), http=issuer_http)
            await flow.revoke(first)
            await flow.revoke(second)
            await c.detach_account()
            with pytest.raises(ProtocolError) as exc: await c.read_events(wait=0)
            assert exc.value.status_code == 401 and (c.sid, c.conversation_id) == (sid, cid)
        await issuer_http.aclose()
    asyncio.run(run())
    assert revoked == ['private-refresh', 'another-refresh']
    assert 'authorization' not in conversation_requests[-1].headers


@pytest.mark.parametrize('change', ['issuer', 'client_id', 'revoked', 'invalid_scheme'])
def test_credentials_fail_closed_for_wrong_identity_or_status(monkeypatch, change):
    key = ec.generate_private_key(ec.SECP256R1())
    _install_company(monkeypatch, lambda req: pytest.fail('unexpected network request'))
    token = tokens(key)
    if change == 'issuer': token.issuer = 'https://other.example'
    elif change == 'client_id': token.client_id = 'https://other-agent.example/client'
    elif change == 'revoked': token.refresh_status = 'revoked'
    else: token.token_type = 'custom'
    async def run():
        async with conversation(key) as c:
            with pytest.raises(ValueError):
                await c.attach_account(token, account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
    asyncio.run(run())


def test_revocation_waits_for_inflight_account_request(monkeypatch):
    from types import SimpleNamespace

    from poppy_agent.oauth import DeviceSignIn
    key = ec.generate_private_key(ec.SECP256R1())
    entered, release = asyncio.Event(), asyncio.Event()
    revoked = []
    async def conversation_handler(req):
        if req.method == 'POST': return httpx.Response(201, json=_page())
        entered.set()
        await release.wait()
        return httpx.Response(200, json=_page())
    def issuer_handler(req):
        revoked.append(True)
        return httpx.Response(200)
    _install_company(monkeypatch, conversation_handler)
    async def metadata(*args, **kwargs): return None, None
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    issuer = SimpleNamespace(identifier='https://example.com', issuer_metadata={
        'issuer': 'https://example.com', 'revocation_endpoint': 'https://example.com/revoke'},
        organization={'domain': 'example.com'}, document={})
    issuer_http = httpx.AsyncClient(transport=httpx.MockTransport(issuer_handler))
    async def run():
        async with conversation(key) as c:
            await c.send('question', wait=0)
            token = tokens(key)
            await c.attach_account(token, account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            flow = DeviceSignIn(issuer, c.client_id, Signer(key, 'identity'), http=issuer_http)
            read = asyncio.create_task(c.read_events(wait=0))
            await entered.wait()
            revoke = asyncio.create_task(flow.revoke(token))
            await asyncio.sleep(0)
            assert not revoked
            release.set()
            await read
            await revoke
            assert revoked and token.refresh_status == 'revoked'
        await issuer_http.aclose()
    asyncio.run(run())


def test_signed_out_challenge_can_lead_to_sign_in(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    requests = []
    def handler(req):
        requests.append(req)
        if len(requests) == 1:
            return httpx.Response(401, headers={'www-authenticate': 'Bearer scope="read"'}, content=b'')
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    async def metadata(*args, **kwargs): return None, None
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            with pytest.raises(ProtocolError) as exc: await c.send('question', wait=0)
            assert (exc.value.status_code, exc.value.code, exc.value.required_scope) == (401, 'insufficient_scope', 'read')
            assert c.uncertain_message_id is None
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            await c.send('question', wait=0)
    asyncio.run(run())
    assert 'authorization' not in requests[0].headers and 'authorization' in requests[1].headers


def test_auth_challenge_does_not_resolve_earlier_unknown_mutation(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    key = ec.generate_private_key(ec.SECP256R1())
    calls = []
    def handler(req):
        calls.append(req)
        if len(calls) == 1: raise httpx.ReadTimeout('lost', request=req)
        return httpx.Response(401, headers={'www-authenticate': 'Bearer error="invalid_token"'})
    _install_company(monkeypatch, handler)
    async def metadata(*args, **kwargs): return None, None
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            with pytest.raises(OutcomeUnknown): await c.send('question', wait=0, message_id='same')
            with pytest.raises(ProtocolError): await c.send('question', wait=0, message_id='same')
            assert c.uncertain_message_id == 'same'
            with pytest.raises(OutcomeUnknown): await c.send('different', wait=0)
    asyncio.run(run())


def test_normalized_endpoint_requires_its_exact_resource_token(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    sent = []
    seen = []
    _install_company(monkeypatch, lambda req: sent.append(req) or httpx.Response(201, json=_page()),
                     endpoint='https://example.com/a/../conversations')
    async def metadata(client, url, *args, **kwargs):
        seen.append(url)
        return {'resource': 'https://example.com/conversations', 'authorization_servers': ['https://example.com']}, None
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            with pytest.raises(ProtocolError) as exc: await c.send('question', wait=0)
            assert exc.value.code == 'account_preflight_failed' and not sent
            await c.attach_account(tokens(key, resource='https://example.com/conversations'), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            await c.send('question', wait=0)
    asyncio.run(run())
    assert seen == ['https://example.com/.well-known/oauth-protected-resource/conversations'] * 2
    assert str(sent[0].url).startswith('https://example.com/conversations?')


def test_resource_metadata_rate_limit_preserves_delay_and_unknown_outcome(monkeypatch):
    from poppy_agent import DiscoveryError
    from poppy_agent.conversation import OutcomeUnknown, RetryLater
    key = ec.generate_private_key(ec.SECP256R1())
    sent = []
    def handler(req):
        sent.append(req)
        raise httpx.ReadTimeout('lost', request=req)
    _install_company(monkeypatch, handler)
    checks = []
    async def metadata(*args, **kwargs):
        checks.append(True)
        if len(checks) == 1: return None, None
        raise DiscoveryError('http_error', 'rate limited', status_code=429, retry_after=12)
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    async def run():
        async with conversation(key) as c:
            await c.attach_account(tokens(key), account_key='account', required_scopes={'read'}, authorize_account=lambda method, url, body: True)
            with pytest.raises(OutcomeUnknown): await c.send('question', wait=0, message_id='same')
            with pytest.raises(RetryLater) as exc: await c.send('question', wait=0, message_id='same')
            assert exc.value.retry_after == 12 and c.uncertain_message_id == 'same' and len(sent) == 1
    asyncio.run(run())


@pytest.mark.parametrize('action', ['request', 'cancel'])
@pytest.mark.parametrize('prior_unknown', [False, True])
@pytest.mark.parametrize('retry_after,expected', [('000000000012', 12), ('bad', 60)])
def test_handoff_429_reports_delay_and_preserves_prior_uncertainty(monkeypatch, action, prior_unknown, retry_after, expected):
    from poppy_agent.conversation import HandoffOutcomeUnknown, RetryLater
    calls = []
    async def handler(request):
        calls.append((request.url.path, request.content))
        if len(calls) == 1:
            return httpx.Response(201, json=_page())
        if prior_unknown and len(calls) == 2:
            raise httpx.ReadTimeout('lost', request=request)
        if len(calls) == (3 if prior_unknown else 2):
            return httpx.Response(429, headers={'Retry-After': retry_after}, content=b'')
        return httpx.Response(202, json={'conversation_id': 'cnv'})
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('start', wait=0)
            async def mutate():
                return await (c.request_handoff(request_id='fixed') if action == 'request' else c.cancel_handoff(request_id='fixed'))
            if prior_unknown:
                with pytest.raises(HandoffOutcomeUnknown): await mutate()
            with pytest.raises(RetryLater) as exc: await mutate()
            assert exc.value.retry_after == expected
            assert c.uncertain_handoff == ((action, 'fixed') if prior_unknown else None)
            with pytest.raises(RetryLater): await mutate()
            if prior_unknown:
                with pytest.raises(HandoffOutcomeUnknown): await c.send('different')
            import poppy_agent
            poppy_agent._rate_limits.clear()
            await mutate()
            assert c.uncertain_handoff is None
    asyncio.run(exercise())
    assert len(set(calls[1:])) == 1


def test_future_state_event_values_use_safe_defaults(monkeypatch):
    async def handler(request):
        if request.method == 'POST': return httpx.Response(201, json=_page())
        return httpx.Response(200, json=_page(cursor='evt', events=[
            {'id': 'evt', 'type': 'state', 'created_at': '2026-01-01T00:00:00Z',
             'handoff': 'future-value', 'responder': 'future-value', 'closed': False}]))
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('start', wait=0)
            page = await c.read_events(wait=0)
            assert page.events[0]['handoff'] == 'pending'
            assert page.events[0]['responder'] == 'human'
    asyncio.run(exercise())


def test_uncertain_retry_never_moves_to_new_version_endpoint(monkeypatch):
    import poppy_agent
    from poppy_agent.conversation import OutcomeUnknown, ProtocolError
    calls = []
    async def handler(request):
        calls.append((request.url.path, request.content))
        if len(calls) == 1: return httpx.Response(201, json=_page())
        if len(calls) == 2: raise httpx.ReadTimeout('lost', request=request)
        return httpx.Response(400, json={'error': 'version_unsupported'})
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    count = 0
    async def discover(domain):
        nonlocal count
        count += 1
        company = await original(domain)
        if count > 1:
            company.protocol_version = '1.1'
            company.document['agent']['protocols'][0]['endpoint'] = 'https://example.com/new-conversations'
        return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('start', wait=0)
            with pytest.raises(OutcomeUnknown): await c.send('question', wait=0, message_id='fixed')
            with pytest.raises(ProtocolError) as exc: await c.send('question', wait=0, message_id='fixed')
            assert exc.value.code == 'version_unsupported'
            assert c.uncertain_message_id == 'fixed' and c.endpoint == 'https://example.com/conversations'
    asyncio.run(exercise())
    assert len(calls) == 3 and calls[1] == calls[2]


def test_unknown_initial_send_after_empty_429_retries_same_id_after_cooldown(monkeypatch):
    import poppy_agent
    from poppy_agent.conversation import RetryLater
    calls = []
    async def handler(request):
        calls.append((request.url.path, request.content))
        if len(calls) == 1: return httpx.Response(429, headers={'Retry-After': '5'}, content=b'')
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(RetryLater) as first: await c.send('question', wait=0, message_id='fixed')
            assert first.value.retry_after == 5 and c.uncertain_message_id is None
            with pytest.raises(RetryLater): await c.send('question', wait=0, message_id='fixed')
            poppy_agent._rate_limits.clear()
            await c.send('question', wait=0, message_id='fixed')
            assert c.conversation_id == 'cnv' and c.uncertain_message_id is None
    asyncio.run(exercise())
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.parametrize('changed', [None, 'user', 'endpoint', 'account', 'path'])
def test_retry_message_uses_snapshot_and_refuses_identity_changes(monkeypatch, changed):
    from poppy_agent.conversation import OutcomeUnknown, ProtocolError
    calls = []
    async def handler(request):
        calls.append((str(request.url), request.content))
        if len(calls) == 1: raise httpx.ReadTimeout('lost', request=request)
        return httpx.Response(201, json=_page())
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            assert c.retryable_message() is None
            with pytest.raises(ValueError, match='No uncertain'): await c.retry_message()
            with pytest.raises(OutcomeUnknown): await c.send('original', wait=0, message_id='fixed')
            preview = c.retryable_message()
            assert preview == {'id': 'fixed', 'text': 'original', 'destination': calls[0][0].split('?')[0], 'cursor': None, 'wait': 0}
            preview['text'] = 'changed by caller'
            assert c.retryable_message()['text'] == 'original'
            if changed == 'user': c.user_id = 'different'
            if changed == 'endpoint': c.endpoint = 'https://example.com/other'
            if changed == 'account': c._account_key = 'different'
            if changed == 'path': c.conversation_id = 'different'
            if changed:
                assert c.retryable_message() is None
                with pytest.raises(ProtocolError, match=r'identity or endpoint|conversation path'): await c.retry_message()
                assert c.uncertain_message_id == 'fixed'
            else:
                await c.retry_message()
                assert c.uncertain_message_id is None
                assert c.retryable_message() is None
    asyncio.run(exercise())
    assert len(calls) == (1 if changed else 2)
    if not changed: assert calls[0] == calls[1]


def test_retry_preview_rejects_conflicts_and_inactive_session(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    async def handler(request):
        raise httpx.ReadTimeout('lost', request=request)
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(OutcomeUnknown):
                await c.send('original', wait=0, message_id='fixed')
            assert set(c.retryable_message()) == {'id', 'text', 'destination', 'cursor', 'wait'}
            c.uncertain_handoff = ('request', 'handoff-id')
            assert c.retryable_message() is None
            c.uncertain_handoff = None
            c.uncertain_close_id = 'close-id'
            assert c.retryable_message() is None
            c.uncertain_close_id = None
            c._close_accepted = True
            assert c.retryable_message() is None
            c._close_accepted = False
            assert c.retryable_message() is not None
        assert c.retryable_message() is None
    asyncio.run(exercise())


def test_retry_message_renews_session_and_rechecks_original_task(monkeypatch):
    import poppy_agent
    import poppy_agent.session as sessions
    from poppy_agent.conversation import OutcomeUnknown, ProtocolError
    posts, coverage_fetches = [], []
    async def handler(request):
        if request.url.path == '/tasks':
            coverage_fetches.append(True)
            return httpx.Response(200, json={'excluded_tasks': [] if len(coverage_fetches) == 1 else [{'task': 'Close account'}]})
        posts.append((request.url.path, request.content))
        if len(posts) == 1: return httpx.Response(201, json=_page())
        if len(posts) == 2: raise httpx.ReadTimeout('lost', request=request)
        if len(posts) == 3: return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(202, json=_page())
    _install_company(monkeypatch, handler)
    original = poppy_agent.discover_async
    async def discover(domain):
        company = await original(domain)
        company.document['tasks'] = {'endpoint': 'https://example.com/tasks'}
        return company
    async def safe(url): pass
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('start', wait=0)
            with pytest.raises(OutcomeUnknown): await c.send('Find opening hours', wait=0, message_id='fixed')
            old_sid = c.sid
            with pytest.raises(ProtocolError) as exc: await c.retry_message()
            assert exc.value.code == 'coverage_required' and c.sid != old_sid
            assert c.uncertain_message_id == 'fixed' and len(posts) == 3
            c.approve_task_coverage(lambda _: True, task='Find opening hours')
            await c.retry_message()
    asyncio.run(exercise())
    assert posts[1] == posts[2] == posts[3] and len(coverage_fetches) == 2


def test_retry_message_refuses_signed_in_or_user_authored_request(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    async def handler(request): raise httpx.ReadTimeout('lost', request=request)
    _install_company(monkeypatch, handler)
    async def exercise():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(OutcomeUnknown): await c.send_user('user words', wait=0, message_id='u1')
            with pytest.raises(ValueError, match='No uncertain agent'): await c.retry_message()
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            async def fail(*args, **kwargs): raise httpx.ReadTimeout('lost')
            c._request = fail
            c._account_key, c._account_tokens = 'account', object()
            with pytest.raises(OutcomeUnknown): await c.send('private', wait=0, message_id='s1')
            with pytest.raises(ValueError, match='signed-out'): await c.retry_message()
    asyncio.run(exercise())


def test_checkpoint_resumes_fresh_session_at_delivered_cursor(monkeypatch):
    requests = []
    async def handler(request):
        requests.append(request)
        if request.method == 'POST': return httpx.Response(201, json=dict(_page(cursor='delivered'), working=True, has_more=True))
        assert request.url.params['cursor'] == 'delivered'
        return httpx.Response(200, json=_page(cursor='next'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            with pytest.raises(ValueError, match='checkpoint'): original.export_checkpoint()
            original.acknowledge_events()
            checkpoint, old_sid = original.export_checkpoint(), original.sid
            assert checkpoint['cursor'] == 'delivered' and checkpoint['conversation_id'] == 'cnv'
            assert 'hello' not in json.dumps(checkpoint) and 'private' not in json.dumps(checkpoint)
        async with conversation(key) as resumed:
            count = len(requests)
            resumed.resume_checkpoint(checkpoint)
            assert len(requests) == count and resumed.sid != old_sid
            with pytest.raises(ValueError): resumed.resume_checkpoint(checkpoint)
            await resumed.read_events(wait=0, allow_cursor_replay=False)
            resumed.acknowledge_events()
            assert resumed.export_checkpoint()['cursor'] == 'next'
    asyncio.run(run())
    assert [r.method for r in requests] == ['POST', 'GET']


@pytest.mark.parametrize('field', ['domain', 'client_id', 'issuer', 'endpoint', 'user_id', 'conversation_id', 'cursor', 'account_key'])
def test_checkpoint_rejects_invalid_owner_and_is_one_shot(monkeypatch, field):
    async def handler(request): return httpx.Response(201, json=_page(cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            original.acknowledge_events()
            checkpoint = original.export_checkpoint()
        bad = dict(checkpoint)
        bad[field] = '' if field in ('account_key', 'conversation_id', 'cursor') else 'different'
        async with conversation(key) as resumed:
            with pytest.raises(ValueError): resumed.resume_checkpoint(bad)
            with pytest.raises(ValueError, match='fresh'): resumed.resume_checkpoint(checkpoint)
    asyncio.run(run())


def test_checkpoint_cannot_ack_discarded_page_or_implicit_delivery(monkeypatch):
    async def handler(request):
        return httpx.Response(201 if request.method == 'POST' else 200, json=_page(cursor='c1' if request.method == 'POST' else 'c2'))
    _install_company(monkeypatch, handler)
    async def run():
        async with conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('hello', wait=0)
            c.acknowledge_events()
            await c.read_events(wait=0)
            c.discard_pending_events()
            with pytest.raises(ValueError, match='checkpoint'): c.export_checkpoint()
            c.cursor = 'c1'
            with pytest.raises(ValueError, match='checkpoint'): c.export_checkpoint()
        async with conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('hello', wait=0)
            await c.read_events(wait=0)
            c.acknowledge_events()
            with pytest.raises(ValueError, match='checkpoint'): c.export_checkpoint()
    asyncio.run(run())


def test_resumed_cursor_expiry_can_fail_without_replaying_history(monkeypatch):
    requests = []
    async def handler(request):
        requests.append(request)
        if request.method == 'POST': return httpx.Response(201, json=_page(cursor='c1'))
        return httpx.Response(410, json={'error': 'cursor_expired'})
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            original.acknowledge_events()
            checkpoint = original.export_checkpoint()
        async with conversation(key) as resumed:
            resumed.resume_checkpoint(checkpoint)
            with pytest.raises(ProtocolError) as exc: await resumed.read_events(wait=0, allow_cursor_replay=False)
            assert exc.value.code == 'cursor_expired' and resumed.cursor == 'c1'
    asyncio.run(run())
    assert [r.method for r in requests] == ['POST', 'GET']


def test_resume_account_binding_resource_and_signed_read_without_replay(monkeypatch):
    requests = []
    async def handler(request):
        requests.append(request)
        if request.method == 'POST': return httpx.Response(201, json=_page(cursor='approved'))
        assert request.headers['authorization'] == 'Bearer private-access'
        assert request.url.params['cursor'] == 'approved'
        return httpx.Response(200, json=_page(cursor='done'))
    async def resource(endpoint, host, issuer):
        assert (endpoint, host, issuer) == ('https://example.com/conversations', 'example.com', 'https://example.com')
    _install_company(monkeypatch, handler)
    monkeypatch.setattr(openapi_module, '_resource_for_server', resource)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            original.acknowledge_events()
            await original.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=lambda *_: True)
            checkpoint = original.export_checkpoint()
        async with conversation(key) as resumed:
            resumed.resume_checkpoint(checkpoint)
            assert await resumed.account_resource() is None
            with pytest.raises(ValueError, match='different account'):
                await resumed.attach_account(tokens(key), account_key='account-b', required_scopes={'read'}, authorize_account=lambda *_: True)
            await resumed.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=lambda *_: True)
            await resumed.read_events(wait=0, allow_cursor_replay=False)
    asyncio.run(run())
    assert [r.method for r in requests] == ['POST', 'GET']


@pytest.mark.parametrize('change', ['client_id', 'issuer', 'user_id', 'endpoint'])
def test_resumed_owner_change_blocks_all_network(monkeypatch, change):
    requests = []
    async def handler(request):
        requests.append(request)
        return httpx.Response(201, json=_page(cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            original.acknowledge_events()
            checkpoint = original.export_checkpoint()
        async with conversation(key) as resumed:
            resumed.resume_checkpoint(checkpoint)
            setattr(resumed, change, 'different')
            with pytest.raises(ProtocolError, match='owner or endpoint'): await resumed.read_events(wait=0)
    asyncio.run(run())
    assert len(requests) == 1


def test_checkpoint_rejects_version_downgrade(monkeypatch):
    async def handler(request): return httpx.Response(201, json=_page(cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            original.acknowledge_events()
            checkpoint = original.export_checkpoint()
        checkpoint['protocol_version'] = '1.1'
        async with conversation(key) as resumed:
            with pytest.raises(ValueError, match='version'): resumed.resume_checkpoint(checkpoint)
    asyncio.run(run())


def test_checkpoint_refuses_uncertain_write(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    count = 0
    async def handler(request):
        nonlocal count
        count += 1
        if count == 1: return httpx.Response(201, json=_page(cursor='c1'))
        raise httpx.ReadTimeout('lost', request=request)
    _install_company(monkeypatch, handler)
    async def run():
        async with conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('hello', wait=0)
            c.acknowledge_events()
            with pytest.raises(OutcomeUnknown): await c.send('follow', wait=0)
            with pytest.raises(ValueError, match='checkpoint'): c.export_checkpoint()
    asyncio.run(run())


def test_resume_rejects_previously_attached_account(monkeypatch):
    async def handler(request): return httpx.Response(201, json=_page(cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with conversation(key) as original:
            await original.send('hello', wait=0)
            original.acknowledge_events()
            checkpoint = original.export_checkpoint()
        async with conversation(key) as resumed:
            await resumed.attach_account(tokens(key), account_key='other', required_scopes={'read'}, authorize_account=lambda *_: True)
            with pytest.raises(ValueError, match='fresh'): resumed.resume_checkpoint(checkpoint)
            await resumed.detach_account()
            with pytest.raises(ValueError, match='fresh'): resumed.resume_checkpoint(checkpoint)
    asyncio.run(run())


def test_direct_parent_binding_pins_owner_and_sends_only_invitation(monkeypatch):
    requests = []
    async def handler(request):
        requests.append(request)
        return httpx.Response(201, json=_page(cid='parent' if len(requests) == 1 else 'child', cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with _conversation(key) as parent:
            await parent.send('agent task', wait=0)
            parent.acknowledge_events()
            checkpoint = parent.export_checkpoint()
        async with _conversation(key) as child:
            assert child.bind_direct_parent(checkpoint) == 'parent'
            assert child.cursor is None and len(requests) == 1
            with pytest.raises(ValueError, match='bound parent'):
                await child.start_direct('other', user_requested_event_id='invite', wait=0)
            with pytest.raises(ValueError, match='bound parent'):
                await child.send('not a direct start', wait=0)
            with pytest.raises(ValueError, match='signed-out parent'):
                await child.attach_account(None, account_key='x', required_scopes=[], authorize_account=lambda *x: True)
            assert len(requests) == 1
            await child.start_direct('parent', user_requested_event_id='invite', wait=0, request_id='req')
            assert json.loads(requests[-1].content) == {'id': 'req', 'parent_conversation_id': 'parent', 'user_requested_event_id': 'invite'}
            child.acknowledge_events()
            assert child.export_checkpoint()['conversation_id'] == 'child'
    asyncio.run(run())


@pytest.mark.parametrize('field', ['domain', 'client_id', 'issuer', 'endpoint', 'user_id', 'protocol_version'])
def test_direct_parent_binding_rejects_owner_mismatch_without_dispatch(monkeypatch, field):
    requests = []
    async def handler(request):
        requests.append(request)
        return httpx.Response(201, json=_page(cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with _conversation(key) as parent:
            await parent.send('task', wait=0)
            parent.acknowledge_events()
            checkpoint = parent.export_checkpoint()
        checkpoint[field] = '1.1' if field == 'protocol_version' else 'different'
        async with _conversation(key) as child:
            with pytest.raises(ValueError): child.bind_direct_parent(checkpoint)
        assert len(requests) == 1
    asyncio.run(run())


def test_accepted_close_read_checkpoint_requires_delivered_cursor(monkeypatch):
    async def handler(request):
        if request.url.path.endswith('/close'):
            return httpx.Response(202, json={'conversation_id': 'cnv'})
        if request.method == 'GET':
            cursor = request.url.params['cursor']
            assert cursor in ('c1', 'c2')
            return httpx.Response(200, json=dict(_page(cursor='c2' if cursor == 'c1' else 'c3'), has_more=True))
        return httpx.Response(201, json=_page(cursor='c1'))
    _install_company(monkeypatch, handler)
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with _conversation(key) as c:
            await c.send('hello', wait=0)
            c.acknowledge_events()
            with pytest.raises(ValueError, match='not been accepted'): c.export_read_checkpoint()
            await c.close(request_id='close1')
            with pytest.raises(ValueError, match='checkpoint'): c.export_checkpoint()
            await c.read_events(wait=0, allow_cursor_replay=False)
            with pytest.raises(ValueError, match='checkpoint'): c.export_read_checkpoint()
            c.acknowledge_events()
            checkpoint = c.export_read_checkpoint()
            assert checkpoint['cursor'] == 'c2' and checkpoint['version'] == 2
            with pytest.raises(ValueError, match='checkpoint'): c.export_checkpoint()
        async with _conversation(key) as resumed:
            resumed.resume_checkpoint(checkpoint)
            assert resumed.cursor == 'c2'
            for operation in (lambda: resumed.send('no'), lambda: resumed.request_handoff(), lambda: resumed.cancel_handoff(), lambda: resumed.close(), lambda: resumed.attach_account(None, account_key='x', required_scopes=[], authorize_account=lambda *x: True), lambda: resumed.detach_account(), lambda: resumed.read_events(wait=0)):
                with pytest.raises(ValueError): await operation()
            await resumed.read_events(wait=0, allow_cursor_replay=False)
            resumed.acknowledge_events()
            next_checkpoint = resumed.export_read_checkpoint()
            assert next_checkpoint['version'] == 2 and next_checkpoint['cursor'] == 'c3'
        async with _conversation(key) as resumed_again:
            resumed_again.resume_checkpoint(next_checkpoint)
            assert resumed_again.cursor == 'c3'
            with pytest.raises(ValueError): await resumed_again.send('no')
        async with _conversation(key) as child:
            with pytest.raises(ValueError): child.bind_direct_parent(next_checkpoint)
    asyncio.run(run())


def test_account_bound_direct_child_requires_matching_account_for_start_and_resume(monkeypatch):
    requests = []
    async def handler(request):
        requests.append(request)
        if request.url.path.endswith('/close'):
            return httpx.Response(202, json={'conversation_id': 'child'})
        return httpx.Response(201 if request.method == 'POST' else 200,
                              json=_page(cid='parent' if len(requests) == 1 else 'child', cursor='c1'))
    async def metadata(*args, **kwargs): return None, None
    _install_company(monkeypatch, handler)
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    key = ec.generate_private_key(ec.SECP256R1())
    approve = lambda *_: True
    async def run():
        async with conversation(key) as parent:
            await parent.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=approve)
            await parent.send('task', wait=0)
            parent.acknowledge_events()
            checkpoint = parent.export_checkpoint()
        async with conversation(key) as child:
            assert child.bind_direct_parent(checkpoint) == 'parent'
            with pytest.raises(ProtocolError, match='credentials required'):
                await child.start_direct('parent', text='hello', wait=0)
            with pytest.raises(ValueError, match='different account'):
                await child.attach_account(tokens(key), account_key='account-b', required_scopes={'read'}, authorize_account=approve)
            await child.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=approve)
            await child.start_direct('parent', text='hello', wait=0)
            child.acknowledge_events()
            child_checkpoint = child.export_checkpoint()
            await child.detach_account()
            with pytest.raises(ProtocolError, match='credentials required'):
                await child.close()
        async with conversation(key) as resumed:
            resumed.resume_checkpoint(child_checkpoint)
            with pytest.raises(ProtocolError, match='credentials required'):
                await resumed.read_events(wait=0)
            await resumed.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=approve)
            await resumed.close()
        assert len(requests) == 3
        assert all(request.headers.get('authorization') == 'Bearer private-access' for request in requests)
    asyncio.run(run())


def test_account_read_checkpoint_drains_with_matching_authorized_token(monkeypatch):
    requests = []
    async def handler(request):
        requests.append(request)
        if request.url.path.endswith('/close'):
            return httpx.Response(202, json={'conversation_id': 'cnv'})
        return httpx.Response(200 if request.method == 'GET' else 201, json=_page(cursor='c2' if request.method == 'GET' else 'c1'))
    async def metadata(*args, **kwargs): return None, None
    _install_company(monkeypatch, handler)
    monkeypatch.setattr(openapi_module, '_fetch', metadata)
    key = ec.generate_private_key(ec.SECP256R1())
    approve = lambda *_: True
    async def run():
        async with conversation(key) as original:
            await original.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=approve)
            await original.send('hello', wait=0)
            original.acknowledge_events()
            await original.close()
            checkpoint = original.export_read_checkpoint()
            assert checkpoint['version'] == 2 and checkpoint['account_key'] == 'account-a'
        async with conversation(key) as resumed:
            resumed.resume_checkpoint(checkpoint)
            with pytest.raises(ProtocolError, match='credentials required'):
                await resumed.read_events(wait=0, allow_cursor_replay=False)
            with pytest.raises(ValueError, match='different account'):
                await resumed.attach_account(tokens(key), account_key='account-b', required_scopes={'read'}, authorize_account=approve)
            await resumed.attach_account(tokens(key), account_key='account-a', required_scopes={'read'}, authorize_account=approve)
            for operation in (lambda: resumed.send('no'), lambda: resumed.close(), lambda: resumed.request_handoff(), lambda: resumed.detach_account(), lambda: resumed.read_events(wait=0)):
                with pytest.raises(ValueError): await operation()
            await resumed.read_events(wait=0, allow_cursor_replay=False)
            resumed.acknowledge_events()
            assert resumed.export_read_checkpoint()['account_key'] == 'account-a'
        assert len(requests) == 3
        assert requests[-1].method == 'GET' and requests[-1].url.params['cursor'] == 'c1'
        assert all(request.headers.get('authorization') == 'Bearer private-access' for request in requests)
    asyncio.run(run())


def test_read_pages_delivers_before_advancing_and_polls_working(monkeypatch):
    waits = []
    responses = iter([dict(_page(cursor='c2'), has_more=True),
                      dict(_page(cursor='c3'), working=True), _page(cursor='c4')])

    async def handler(request):
        if request.method == 'POST':
            return httpx.Response(201, json=_page(cursor='c1'))
        waits.append((request.url.params['cursor'], request.url.params['wait']))
        return httpx.Response(200, json=next(responses))

    _install_company(monkeypatch, handler)
    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('hello', wait=0)
            with pytest.raises(ValueError, match='acknowledge'):
                await anext(c.read_pages())
            c.acknowledge_events()
            pages = []
            async for page in c.read_pages(wait=3):
                pages.append(page.cursor)
                c.acknowledge_events()
            assert pages == ['c2', 'c3', 'c4']
            assert c.export_checkpoint()['cursor'] == 'c4'
    asyncio.run(run())
    assert waits == [('c1', '0'), ('c2', '0'), ('c3', '3')]


@pytest.mark.parametrize('mode', ['stop', 'unacknowledged', 'limit', 'stalled', 'expired'])
def test_read_pages_stops_without_replay_or_extra_requests(monkeypatch, mode):
    reads = []
    async def handler(request):
        if request.method == 'POST':
            return httpx.Response(201, json=_page(cursor='c1'))
        reads.append(request.url.params.get('cursor'))
        if mode == 'expired':
            return httpx.Response(410, json={'error': 'cursor_expired'})
        return httpx.Response(200, json=dict(_page(cursor='c1' if mode == 'stalled' else 'c2'), has_more=True))

    _install_company(monkeypatch, handler)
    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.send('hello', wait=0)
            c.acknowledge_events()
            pages = c.read_pages(max_reads=1 if mode == 'limit' else 3)
            if mode == 'expired':
                with pytest.raises(ProtocolError) as err:
                    await anext(pages)
                assert err.value.code == 'cursor_expired'
                return
            await anext(pages)
            if mode == 'stop':
                await pages.aclose()
                with pytest.raises(ValueError, match='checkpoint'):
                    c.export_checkpoint()
            elif mode == 'unacknowledged':
                with pytest.raises(ValueError, match='acknowledge'):
                    await anext(pages)
            else:
                c.acknowledge_events()
                with pytest.raises(ProtocolError) as err:
                    await anext(pages)
                assert err.value.code == ('cursor_not_advanced' if mode == 'stalled' else 'read_limit_reached')
    asyncio.run(run())
    assert reads == ['c1']


def test_send_data_context_and_context_only_with_retry(monkeypatch):
    from poppy_agent.conversation import OutcomeUnknown
    seen = []
    raw_seen = []
    fail_once = [True]

    async def handler(request):
        raw_seen.append(request.content)
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) in (2, 4) and fail_once[0]:
            fail_once[0] = False
            raise httpx.ReadTimeout('lost', request=request)
        return httpx.Response(201 if len(seen) == 1 else 202, json=_page(cursor=f'c{len(seen)}'))

    _install_company(monkeypatch, handler)

    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(ValueError):
                await c.send(None, wait=0)
            with pytest.raises(ValueError):
                await c.send(None, context={}, wait=0)
            with pytest.raises(ValueError, match='locale'):
                await c.send('hi', context={'locale': 'en US!'}, wait=0)
            with pytest.raises(ValueError, match='time_zone'):
                await c.send('hi', context={'time_zone': 'Bad Zone!'}, wait=0)
            with pytest.raises(ValueError, match='user_available'):
                await c.send('hi', context={'user_available': 'yes'}, wait=0)
            with pytest.raises(ValueError, match='JSON'):
                await c.send('hi', data={'x': float('nan')}, wait=0)

            await c.send('Book seats', data={'seats': ['14A', '14B']},
                         context={'locale': 'en-US', 'time_zone': 'America/Los_Angeles', 'user_available': True, 'units': 'metric'},
                         wait=0, message_id='m1')
            # Context-only send with null clearing, fails once -> OutcomeUnknown -> retry_message replays identically
            with pytest.raises(OutcomeUnknown) as err:
                await c.send(None, context={'user_available': False, 'locale': None}, wait=0, message_id='m2')
            assert err.value.message_id == 'm2'
            preview = c.retryable_message()
            assert preview['id'] == 'm2' and preview['text'] is None
            assert preview['context'] == {'user_available': False, 'locale': None}
            with pytest.raises(OutcomeUnknown):
                await c.send(None, context={'user_available': True}, wait=0, message_id='m2')
            await c.retry_message()
            # Retry identity distinguishes JSON true vs 1 in data/context and preserves exact bytes
            fail_once[0] = True
            with pytest.raises(OutcomeUnknown) as err2:
                await c.send(None, data={'z': 1, 'a': True}, context={'k2': 1, 'k1': 'v'}, wait=0, message_id='m3')
            assert err2.value.message_id == 'm3'
            with pytest.raises(OutcomeUnknown):
                await c.send(None, data={'z': 1, 'a': 1}, context={'k2': 1, 'k1': 'v'}, wait=0, message_id='m3')
            with pytest.raises(OutcomeUnknown):
                await c.send(None, data={'z': 1, 'a': True}, context={'k2': True, 'k1': 'v'}, wait=0, message_id='m3')
            await c.send(None, data={'a': True, 'z': 1}, context={'k1': 'v', 'k2': 1}, wait=0, message_id='m3')

    asyncio.run(run())
    assert seen[0]['message'] == {
        'author': {'type': 'agent'},
        'text': 'Book seats',
        'data': {'seats': ['14A', '14B']},
        'context': {'locale': 'en-US', 'time_zone': 'America/Los_Angeles', 'user_available': True, 'units': 'metric'},
    }
    assert seen[1]['message'] == {
        'author': {'type': 'agent'},
        'context': {'user_available': False, 'locale': None},
        'as_of_cursor': 'c1',
    }
    assert raw_seen[2] == raw_seen[1]
    assert raw_seen[4] == raw_seen[3] and seen[4]['message']['data'] == {'a': True, 'z': 1}


def test_structured_data_cannot_bypass_task_approval(monkeypatch):
    from types import SimpleNamespace

    import poppy_agent
    import poppy_agent.session as sessions

    sent = []

    async def discover(domain):
        return SimpleNamespace(
            identifier='https://example.com', protocol_version='1.0',
            source_url='https://example.com/.well-known/poppy.json',
            document={
                'organization': {'name': 'Example', 'domain': 'example.com'},
                'tasks': {'endpoint': 'https://example.com/tasks'},
                'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]},
            },
        )

    async def safe(url): pass
    async def handler(request):
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Close account'}]})
        sent.append(json.loads(request.content))
        return httpx.Response(201 if len(sent) == 1 else 202, json=_page(cursor=f'c{len(sent)}'))

    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            await c.task_coverage()
            c.approve_task_coverage(lambda _: True, task='Find business details')
            # Data-only or text+data cannot reuse unrelated text-only task approval
            with pytest.raises(ProtocolError) as err:
                await c.send(data={'task': 'Close account'}, wait=0)
            assert err.value.code == 'coverage_required'
            with pytest.raises(ProtocolError) as err:
                await c.send('Find business details', data={'task': 'Close account'}, wait=0)
            assert err.value.code == 'coverage_required'
            # Context-only update is permitted once session coverage is approved
            await c.send(None, context={'user_available': False}, wait=0)
            # Explicit data approval permits only that exact canonical data, and mutating uncertain_data cannot tamper retry
            c.approve_task_coverage(lambda _: True, data={'task': 'Find status'})
            fail_next = [True]
            orig_handler = handler
            async def flaky_handler(request):
                if request.url.path != '/tasks' and fail_next[0]:
                    fail_next[0] = False
                    raise httpx.ReadTimeout('lost', request=request)
                return await orig_handler(request)
            monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler)))
            c.http = httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler))
            from poppy_agent.conversation import OutcomeUnknown
            with pytest.raises(OutcomeUnknown):
                await c.send(data={'task': 'Find status'}, wait=0, message_id='dm1')
            leaked = c.uncertain_data
            leaked['task'] = 'Close account'
            assert c.retryable_message()['data'] == {'task': 'Find status'}
            await c.retry_message()
            with pytest.raises(ProtocolError) as err:
                await c.send(data={'task': 'Close account'}, wait=0)
            assert err.value.code == 'coverage_required'

    asyncio.run(run())
    assert len(sent) == 2 and sent[-1]['message']['data'] == {'task': 'Find status'}


@pytest.mark.parametrize(('status', 'payload', 'attr', 'expected'), [
    (409, {'error': 'version_mismatch', 'protocol_version': '1.0'}, 'protocol_version', '1.0'),
    (403, {'error': 'extension_required', 'extension': 'operations'}, 'extension', 'operations'),
    (409, {'error': 'direct_conversation_open', 'conversation_id': 'direct_123'}, 'conversation_id', 'direct_123'),
])
def test_structured_conversation_error_fields(monkeypatch, status, payload, attr, expected):
    async def handler(request):
        return httpx.Response(status, json=payload)

    _install_company(monkeypatch, handler)

    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(ProtocolError) as err:
                await c.send('hello', wait=0)
            assert err.value.status_code == status
            assert err.value.code == payload['error']
            assert getattr(err.value, attr) == expected

    asyncio.run(run())


def test_protocol_index_selects_between_multiple_poppy_entries(monkeypatch):
    from types import SimpleNamespace

    import poppy_agent
    endpoints = []

    async def discover(domain):
        return SimpleNamespace(
            identifier='https://issuer.example', protocol_version='1.0',
            source_url='https://example.com/.well-known/poppy.json',
            document={
                'organization': {'name': 'Example', 'domain': 'example.com'},
                'agent': {'protocols': [
                    {'type': 'ucp', 'endpoint': 'https://example.com/.well-known/ucp'},
                    {'type': 'poppy', 'endpoint': 'https://example.com/sales'},
                    {'type': 'poppy', 'endpoint': 'https://example.com/support'},
                ]},
            },
        )

    async def safe(url): pass
    async def handler(request):
        endpoints.append(request.url.path)
        return httpx.Response(201, json=_page())

    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(ValueError, match='protocol_index'):
        SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u', signer=Signer(key, 'k'), protocol_index=-1)
    with pytest.raises(ValueError, match='protocol_index'):
        SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u', signer=Signer(key, 'k'), protocol_index=True)

    async def run():
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u', signer=Signer(key, 'k'), protocol_index=1) as c:
            await c.send('Help', wait=0)
        with pytest.raises(UnsupportedConversation):
            async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u', signer=Signer(key, 'k'), protocol_index=2):
                pass

    asyncio.run(run())
    assert endpoints == ['/support']


@pytest.mark.parametrize('mode', ['reordered', 'removed', 'tasks_removed'])
def test_protocol_index_preserves_endpoint_identity_on_version_recovery(monkeypatch, mode):
    from types import SimpleNamespace

    import poppy_agent
    import poppy_agent.session as sessions

    discoveries = []
    endpoints = []

    async def discover(domain):
        discoveries.append(domain)
        if len(discoveries) == 1:
            protos = [
                {'type': 'poppy', 'endpoint': 'https://example.com/sales'},
                {'type': 'poppy', 'endpoint': 'https://example.com/support'},
            ]
            ver = '1.0'
        else:
            ver = '1.1'
            protos = (
                [
                    {'type': 'poppy', 'endpoint': 'https://example.com/support'},
                    {'type': 'poppy', 'endpoint': 'https://example.com/sales'},
                ]
                if mode == 'reordered'
                else [
                    {'type': 'poppy', 'endpoint': 'https://example.com/sales'},
                    {'type': 'poppy', 'endpoint': 'https://example.com/billing'},
                ]
            )
        doc = {'organization': {'name': 'Example', 'domain': 'example.com'}, 'agent': {'protocols': protos}}
        if mode == 'tasks_removed':
            doc['tasks'] = {'endpoint': 'https://example.com/tasks'}
        return SimpleNamespace(
            identifier='https://issuer.example', protocol_version=ver,
            source_url='https://example.com/.well-known/poppy.json',
            document=doc,
        )

    async def safe(url): pass
    async def handler(request):
        endpoints.append(request.url.path)
        if len(endpoints) == 1:
            return httpx.Response(400, json={'error': 'version_unsupported'})
        return httpx.Response(201, json=_page())

    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u', signer=Signer(key, 'k'), protocol_index=1) as c:
            if mode == 'reordered':
                await c.send('Help', wait=0)
            else:
                with pytest.raises(ProtocolError) as err:
                    await c.send('Help', wait=0)
                assert err.value.code == 'version_unsupported'

    asyncio.run(run())
    expected = {'reordered': ['/support', '/support'], 'removed': ['/support'], 'tasks_removed': ['/tasks']}[mode]
    assert endpoints == expected


def test_conversation_continue_without_task_coverage(monkeypatch):
    from types import SimpleNamespace

    import poppy_agent
    import poppy_agent.session as sessions

    mode = ['offline']

    async def discover(domain):
        return SimpleNamespace(
            identifier='https://issuer.example', protocol_version='1.0',
            source_url='https://example.com/.well-known/poppy.json',
            document={
                'organization': {'name': 'Example', 'domain': 'example.com'},
                'tasks': {'endpoint': 'https://example.com/tasks'},
                'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]},
            },
        )

    async def safe(url): pass
    async def handler(request):
        if request.url.path == '/tasks':
            if mode[0] == 'offline':
                raise httpx.ConnectError('offline', request=request)
            if mode[0] == 'http400':
                return httpx.Response(400, json={'error': 'bad_request'})
            return httpx.Response(500 if mode[0] == 'http500' else 404, json={'error': 'server_error'})
        return httpx.Response(201, json=_page())

    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(ValueError):
                c.continue_without_task_coverage()
            with pytest.raises(ProtocolError) as err:
                await c.task_coverage()
            assert err.value.code == 'coverage_unavailable'
            c.continue_without_task_coverage()
            with pytest.raises(ValueError):
                c.continue_without_task_coverage()
            resp = await c.send('Hello', wait=0)
            assert resp.conversation_id == 'cnv'
        for status_mode in ('http500', 'http404'):
            mode[0] = status_mode
            async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
                with pytest.raises(ProtocolError) as err:
                    await c.task_coverage()
                assert err.value.code == 'coverage_unavailable'
                c.continue_without_task_coverage()
                resp = await c.send('Hello', wait=0)
                assert resp.conversation_id == 'cnv'
        mode[0] = 'http400'
        async with _conversation(ec.generate_private_key(ec.SECP256R1())) as c:
            with pytest.raises(ProtocolError):
                await c.task_coverage()
            with pytest.raises(ValueError):
                c.continue_without_task_coverage()

    asyncio.run(run())


def test_links_and_disclosures_extensions_negotiation_and_sanitization(monkeypatch):
    from types import SimpleNamespace

    import poppy_agent
    seen_ext = []

    async def discover(domain):
        return SimpleNamespace(
            identifier='https://issuer.example', protocol_version='1.0',
            source_url='https://example.com/.well-known/poppy.json',
            document={
                'organization': {'name': 'Example', 'domain': 'example.com'},
                'extensions': {'links': [{'version': '1'}], 'disclosures': [{'version': '1'}]},
                'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]},
            },
        )

    async def safe(url): pass
    async def handler(request):
        seen_ext.append(request.headers.get('poppy-extensions'))
        return httpx.Response(201, json=_page(events=[
            {'id': 'e1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z', 'message': {
                'id': 'm1', 'role': 'company', 'author': {'type': 'agent'}, 'text': 'Policy info.',
                'extensions': {
                    'links': {'items': [
                        {'url': 'https://example.com/returns#policy', 'title': 'Returns'},
                        {'url': 'https://example.com:99999/bad-port', 'title': 'BadPort'},
                        {'url': 'javascript:alert(1)', 'title': 'Bad'},
                        {'url': 'http://insecure.example/x', 'title': 'HTTP'},
                    ]},
                    'disclosures': {'items': [{'text': 'Contains nuts.'}, {'text': ''}]},
                },
            }},
            {'id': 'e2', 'type': 'message', 'created_at': '2026-01-01T00:00:01Z', 'message': {
                'id': 'm2', 'role': 'user', 'author': {'type': 'human'}, 'text': 'Echo',
                'extensions': {'links': {'items': [{'url': 'https://example.com/x'}]}},
            }},
        ]))

    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u',
                                         signer=Signer(key, 'k'), enable_links=True, enable_disclosures=True) as c:
            page = await c.send('Returns?', wait=0)
            company_ext = page.events[0]['message']['extensions']
            assert company_ext == {
                'links': {'items': [{'url': 'https://example.com/returns#policy', 'title': 'Returns'}]},
                'disclosures': {'items': [{'text': 'Contains nuts.'}]},
            }
            assert 'extensions' not in page.events[1]['message']
        # When disabled, links/disclosures are not declared and dropped from incoming messages
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='u',
                                         signer=Signer(key, 'k')) as c:
            page = await c.send('Returns?', wait=0)
            assert 'extensions' not in page.events[0]['message']

    asyncio.run(run())
    assert seen_ext == ['"links";v="1", "disclosures";v="1"', None]


def test_conversation_operator_signer_covers_session_and_auth(monkeypatch):
    import poppy_agent.oauth as oauth
    from poppy_agent.oauth import Tokens

    signed_calls = []
    sent_headers = []

    def op_sign(method, url, headers, body):
        signed_calls.append((method, url, 'Authorization' in headers, body))
        comps = ['"@authority"', '"poppy-session"']
        if 'Authorization' in headers:
            comps.append('"authorization"')
        return {
            'Signature-Input': f'sig1=({" ".join(comps)});created=1700000000;tag="web-bot-auth"',
            'Signature': 'sig1=:AAAA:',
        }

    async def handler(request):
        sent_headers.append(dict(request.headers))
        return httpx.Response(201, json=_page())

    async def resource(*_):
        return 'https://example.com'

    _install_company(monkeypatch, handler)
    monkeypatch.setattr(oauth, '_resource_for_server', resource)

    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user',
                                         signer=Signer(key, 'k'), operator_signer=op_sign) as c:
            token = Tokens('tok', 'Bearer', 'ref', frozenset({'orders:read'}), None,
                           issuer='https://example.com', client_id='https://agent.example/id',
                           user_id='user', resource='https://example.com')
            await c.attach_account(token, account_key='acct', required_scopes={'orders:read'}, authorize_account=lambda *_: True)
            await c.send('Status?', wait=0, message_id='m1')
        # Bad operator signer missing poppy-session or raising RuntimeError fails cleanly (NOT OutcomeUnknown)
        def bad_sign(method, url, headers, body):
            return {'Signature-Input': 'sig1=("@authority");created=1', 'Signature': 'sig1=:AAAA:'}
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user',
                                         signer=Signer(key, 'k'), operator_signer=bad_sign) as c:
            with pytest.raises(ValueError, match='poppy-session'):
                await c.send('Status?', wait=0, message_id='m2')
            assert c.uncertain_message_id is None
        def throwing_sign(method, url, headers, body):
            raise RuntimeError('hsm offline')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user',
                                         signer=Signer(key, 'k'), operator_signer=throwing_sign) as c:
            with pytest.raises(ValueError, match='Operator signer failed'):
                await c.send('Status?', wait=0, message_id='m3')
            assert c.uncertain_message_id is None

    asyncio.run(run())
    assert len(signed_calls) == 1
    assert signed_calls[0][0] == 'POST' and 'wait=0' in signed_calls[0][1] and signed_calls[0][2] is True
    assert '"authorization"' in sent_headers[0]['signature-input']
    assert sent_headers[0]['signature'] == 'sig1=:AAAA:'
