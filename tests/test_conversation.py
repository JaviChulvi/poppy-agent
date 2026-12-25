import asyncio
import base64
import json
import warnings
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent
import poppy_agent.oauth as oauth_module
import poppy_agent.session as session_module
from poppy_agent._ask_result import _Continuation
from poppy_agent.ask import AskContinuation
from poppy_agent.conversation import (
    OutcomeUnknown,
    ProtocolError,
    SignedOutConversation,
    Signer,
)
from poppy_agent.oauth import DeviceSignIn, OAuthError, Tokens, is_valid_scope
from poppy_agent.session import SignedOutSession

from .conftest import verify_es256 as _verify_es256


def _install_company(monkeypatch, handler, *, endpoint='https://example.com/conversations'):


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
    from poppy_agent.conversation import OutcomeUnknown, RetryLater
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
    from poppy_agent import DiscoveryError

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
        assert requests[0].url.host == 'api.example.net'
        payload = requests[0].headers['poppy-session'].split('.')[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
        assert claims['htu'] == 'https://api.example.net/conversations'
        assert claims['aud'] == 'https://example.com'


def test_redirected_company_requires_authorization(monkeypatch):

    from poppy_agent import DiscoveryError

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
    from email.utils import format_datetime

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

    import poppy_agent.session as sessions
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
    import poppy_agent.session as sessions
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


def test_tenant_id_deprecation_and_public_helpers():
    """tenant_id emits DeprecationWarning only when passed; AskContinuation and is_valid_scope behave as specified."""
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), "kid")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SignedOutConversation("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    with pytest.warns(DeprecationWarning, match="tenant_id"):
        SignedOutConversation(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, tenant_id="legacy"
        )

    assert AskContinuation is _Continuation
    with pytest.raises(TypeError, match="Continuations can only be issued"):
        AskContinuation(object(), "cid", None, ())

    assert is_valid_scope("orders:read") is True
    assert is_valid_scope("orders:read", max_length=5) is False
    assert is_valid_scope("") is False
    assert is_valid_scope("bad scope") is False
    assert is_valid_scope('"quoted"') is False
    assert is_valid_scope(123) is False


def test_conversation_cursor_expired_on_post_unwedges_on_retry(monkeypatch):
    """P0: 410 cursor_expired on POST drops stale query cursor on retry while keeping id + as_of_cursor."""
    calls: list[tuple[dict[str, str], dict[str, object]]] = []
    page = {"conversation_id": "cnv_1", "cursor": "cur_1", "events": [],
            "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent"}

    async def discover(_domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"name": "Ex", "domain": "example.com"},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]},
        })

    async def safe(_url):
        pass

    async def handler(req: httpx.Request):
        if req.url.path == "/conversations":
            return httpx.Response(201, json=page)
        calls.append((dict(req.url.params), json.loads(req.content)))
        if len(calls) == 1:
            return httpx.Response(410, json={"error": "cursor_expired"})
        assert "cursor" not in req.url.params
        return httpx.Response(202, json={**page, "cursor": "cur_2"})

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u1", signer=Signer(ec.generate_private_key(ec.SECP256R1()), "k1"),
        ) as conv:
            await conv.send("hi", wait=0)
            with pytest.raises(OutcomeUnknown) as unk:
                await conv.send("follow up", wait=0, message_id="m2")
            assert unk.value.message_id == "m2"
            res = await conv.retry_message()
            assert res.cursor == "cur_2" and conv.uncertain_message_id is None

    asyncio.run(run())
    assert len(calls) == 2
    assert calls[0][0]["cursor"] == "cur_1"
    assert "cursor" not in calls[1][0]
    assert calls[0][1] == calls[1][1]  # Body (including id & as_of_cursor) unchanged!


def test_conversation_hardening_context_direct_mode_and_sanitization(monkeypatch):
    """Verify strict BCP 47/IANA context, direct-mode send guard, author.image/links/declined/summary sanitization."""
    key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(ValueError, match="HTTPS"):
        SignedOutConversation("example.com", client_id="not-a-url", pairwise_user_id="u", signer=Signer(key, "k"))
    with pytest.raises(ValueError, match="HTTPS"):
        SignedOutSession("example.com", client_id="http://agent.example/c.json", pairwise_user_id="u", signer=Signer(key, "k"))
    with pytest.raises(ValueError, match="browser-control"):
        SignedOutSession("example.com", client_id="https://agent.example/c.json", pairwise_user_id="u", signer=Signer(key, "k"), extensions='"browser-control";v="1"')
    with pytest.raises(ValueError, match="enable_operations"):
        SignedOutSession("example.com", client_id="https://agent.example/c.json", pairwise_user_id="u", signer=Signer(key, "k"), extensions='"operations";v="3"')

    now = datetime.now(timezone.utc).isoformat()
    exp = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    direct_page = {"conversation_id": "cnv_d", "cursor": "c1", "events": [],
                   "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "human"}
    msg_page = {
        "conversation_id": "cnv_1", "cursor": "c1",
        "events": [{
            "id": "e1", "type": "message", "created_at": now,
            "message": {
                "id": "m1", "role": "company",
                "author": {"type": "agent", "image": "javascript:alert(1)"},
                "text": "Hi",
                "extensions": {
                    "links": {"items": [{"url": "https://example.com/a", "title": "   "}]},
                    "operations": {
                        "declined": {
                            "operation_id": "op1", "revision": "r1", "reason": "",
                            "alternative": {"references": [{"type": "web", "url": "javascript:bad"}, {"type": "web", "url": "https://example.com/alt"}]},
                        },
                        "operation": {"operation_id": "op2", "revision": "r1", "summary": "", "terms": {}, "expires_at": exp},
                    },
                },
            },
        }],
        "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
    }

    async def discover(_domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"name": "Ex", "domain": "example.com"},
            "extensions": {"links": [{"version": "1"}], "operations": [{"version": "3"}]},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]},
        })

    async def safe(_url):
        pass

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe)
    monkeypatch.setattr(
        poppy_agent, "_safe_client",
        lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(201, json=direct_page if b"parent_conversation_id" in req.content else msg_page)
        )),
    )

    async def run():
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u", signer=Signer(key, "k"), enable_links=True, enable_operations=True,
        ) as conv:
            for bad_ctx in ({"locale": "---"}, {"locale": "123"}, {"locale": "en-u-a-u-b"}, {"time_zone": "Mars/Olympus"}):
                with pytest.raises(ValueError):
                    await conv.send("hi", context=bad_ctx, wait=0)
            # Empty operation.summary triggers ProtocolError during capture
            with pytest.raises(OutcomeUnknown):
                await conv.send("hi", wait=0)

        # Without operations enabled, extensions.operations is stripped, bad author.image & empty link title stripped
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u", signer=Signer(key, "k"), enable_links=True, enable_operations=False,
        ) as conv2:
            p = await conv2.send("hi", wait=0)
            msg = p.events[0]["message"]
            assert "image" not in msg["author"]
            assert msg["extensions"]["links"]["items"] == [{"url": "https://example.com/a"}]
            assert "operations" not in msg["extensions"]

        # Direct conversation blocks agent send() after opening
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u", signer=Signer(key, "k"),
        ) as dconv:
            await dconv.start_direct("parent_1", text="user hello", wait=0)
            with pytest.raises(ValueError, match="send_user"):
                await dconv.send("agent intrusion", wait=0)

    asyncio.run(run())


def test_wait_none_sanitization_invalid_oauth_nonce_and_oversized_auth_header(monkeypatch):
    """Regression coverage for R3 #1 (wait=None full page sanitized), #2 (invalid >1024 OAuth nonce no retry), #3 (oversized WWW-Authenticate rejected)."""
    # #3: Oversized WWW-Authenticate (>2048 chars) with conflicting second challenge past cutoff -> rejected
    oversized = 'Bearer scope="orders:read",' + (' ' * 2040) + 'Bearer scope="admin"'
    assert len(oversized) > 2048
    assert session_module._extract_auth_challenge(httpx.Headers([("WWW-Authenticate", oversized)]), preferred_scheme="bearer") == (None, None, None)

    # #2: OAuth 400 use_dpop_nonce with 1025-char nonce must not retry or update nonce cache
    key = ec.generate_private_key(ec.SECP256R1())
    company = SimpleNamespace(
        identifier="https://auth.example.com",
        organization={"name": "Ex", "domain": "example.com"},
        document={"web": {}},
        issuer_metadata={
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "grant_types_supported": ["urn:ietf:params:oauth:grant-type:device_code", "refresh_token"],
        },
    )
    oauth_calls = {"n": 0}

    def oauth_handler(_req: httpx.Request):
        oauth_calls["n"] += 1
        return httpx.Response(400, json={"error": "use_dpop_nonce"}, headers={"DPoP-Nonce": "n" * 1025})

    async def safe(_url):
        pass

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(oauth_module, "_assert_safe_url", safe)
    monkeypatch.setattr(oauth_module, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(oauth_handler)))

    tokens = Tokens(
        "acc", "DPoP", "ref", frozenset({"orders:read"}), ec.generate_private_key(ec.SECP256R1()),
        issuer="https://auth.example.com", client_id="https://agent.example/c.json", user_id="u1",
    )
    dev = DeviceSignIn(company, "https://agent.example/c.json", Signer(key, "k1"))
    with pytest.raises(OAuthError) as err:
        asyncio.run(dev.refresh(tokens))
    assert err.value.code == "use_dpop_nonce"
    assert oauth_calls["n"] == 1
    assert dev._nonce is None and tokens.dpop_nonce("https://auth.example.com/token") is None
    asyncio.run(dev.aclose())

    # #1: wait=None returning a full event page still runs full validation & sanitization
    now = datetime.now(timezone.utc).isoformat()
    full_page = {
        "conversation_id": "cnv_nowait_full", "cursor": "cur_1",
        "events": [{
            "id": "e1", "type": "message", "created_at": now,
            "message": {
                "id": "m1", "role": "company",
                "author": {"type": "agent", "image": "javascript:alert(1)"},
                "text": "Hello",
                "extensions": {"operations": {"operation": {"operation_id": "op1", "revision": "r1", "terms": {}, "expires_at": now}}},
            },
        }],
        "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
    }

    async def discover(_domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"name": "Ex", "domain": "example.com"},
            "extensions": {"operations": [{"version": "3"}]},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]},
        })

    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(201, json=full_page))))

    async def run_conv():
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u1", signer=Signer(key, "k1"), enable_operations=False,
        ) as conv:
            page = await conv.send("hi", wait=None)
            msg = page.events[0]["message"]
            assert "image" not in msg["author"]
            assert "operations" not in msg.get("extensions", {})

    asyncio.run(run_conv())

    # High-uptime monotonic() float rounding (exponent boundary) must not inflate Retry-After 12->13 or 60->61
    import math
    now_boundary = math.nextafter(float(2**25), 0.0)
    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent.time, "monotonic", lambda: now_boundary)
    assert poppy_agent._rate_limited("https://rate.example", 12) == 12
    assert poppy_agent._rate_limited("https://rate.example") == 12
    assert poppy_agent._rate_limited("https://rate.example", 60) == 60
    assert poppy_agent._rate_limited("https://rate.example") == 60


def test_bcp47_iana_checkpoint_nonserializable_and_nonstring_key_normalization():
    from poppy_agent.conversation import (
        _encode_validated_object,
        _is_valid_bcp47,
        _is_valid_iana_timezone,
        validate_checkpoint,
    )

    assert _is_valid_bcp47("en-US") is True
    assert _is_valid_bcp47("x-private") is True
    assert _is_valid_bcp47("en-x-custom") is True
    assert _is_valid_bcp47("en-X-custom") is True
    assert _is_valid_bcp47("x-\u212a") is False
    assert _is_valid_bcp47("i-klingon") is True
    assert _is_valid_bcp47("sl-rozaj-biske") is True
    assert _is_valid_bcp47("de-1901-1901") is False
    assert _is_valid_bcp47("en-u-ca-gregory-u-nu-latn") is False
    assert _is_valid_iana_timezone("UTC") is True
    assert _is_valid_iana_timezone("America/New_York") is True
    assert _is_valid_iana_timezone("Mars/Olympus") is False

    bad_cp = {
        "version": 1, "domain": "example.com", "client_id": "https://agent.example/client",
        "issuer": "https://example.com", "endpoint": "https://example.com/conversations",
        "user_id": "u1", "account_key": None, "conversation_id": "cnv_1",
        "cursor": object(), "protocol_version": "1.0",
    }
    with pytest.raises(ValueError, match="Invalid conversation checkpoint"):
        validate_checkpoint(bad_cp)

    enc_mixed, parsed_mixed = _encode_validated_object({1: "one", "name": "example"}, label="Message data", max_bytes=4096)
    assert parsed_mixed == {"1": "one", "name": "example"} and enc_mixed == '{"1":"one","name":"example"}'
    enc_int, _ = _encode_validated_object({2: "a", 10: "b"}, label="Message data", max_bytes=4096)
    enc_str, _ = _encode_validated_object({"2": "a", "10": "b"}, label="Message data", max_bytes=4096)
    assert enc_int == enc_str == '{"10":"b","2":"a"}'
    with pytest.raises(ValueError, match="too large"):
        _encode_validated_object({1: "x" * 70000, "1": "small"}, label="Message data", max_bytes=65536)
