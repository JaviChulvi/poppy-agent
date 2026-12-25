"""Tests for signed-in conversations, checkpoints, direct mode, extensions, and operator signatures."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent
import poppy_agent.oauth as oauth_module
import poppy_agent.session as session_module
from poppy_agent import DiscoveryResult, OutcomeUnknownError
from poppy_agent.conversation import (
    ProtocolError,
    Response,
    SignedOutConversation,
    Signer,
    UnsupportedConversation,
)
from poppy_agent.oauth import Tokens

from .conftest import jwt_claims
from .test_conversation import _conversation, _install_company, _page, _verify_es256


def decode(token): return jwt_claims(token)[1]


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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', custom_resource)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_resource_for_server', resource)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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
    monkeypatch.setattr(oauth_module, '_fetch', metadata)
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



def test_conversation_double_use_dpop_nonce_does_not_mark_outcome_unknown(monkeypatch):
    """Two consecutive 401 DPoP error='use_dpop_nonce' responses raise ProtocolError and preserve pending_operation."""
    key = ec.generate_private_key(ec.SECP256R1())
    dpop_key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-conv")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conversations"}]}},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conversations"}]},
            "auth": {"issuer": "https://shop.example"},
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
        protected_resource_metadata={
            "resource": "https://shop.example",
            "authorization_servers": ["https://shop.example"],
        },
        issuer_metadata={
            "issuer": "https://shop.example",
            "protected_resources": ["https://shop.example"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "authorization_endpoint": "https://shop.example/authorize",
            "token_endpoint": "https://shop.example/token",
            "revocation_endpoint": "https://shop.example/revoke",
            "scopes_supported": ["orders:write"],
        },
    )
    tokens = Tokens(
        "tok-1", "DPoP", None, frozenset({"orders:write"}), dpop_key,
        issuer="https://shop.example", client_id="https://agent.example/client.json",
        resource=None, user_id="user-1",
    )
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.5z")
    nonce_mode = {"always_401": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/.well-known/oauth-protected-resource"):
            return httpx.Response(404)
        if request.url.path == "/conversations" and request.method == "POST":
            return httpx.Response(201, json={
                "conversation_id": "cnv_1", "cursor": "c1",
                "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
                "events": [{
                    "id": "e1", "type": "message", "created_at": "2026-10-08T19:03:00.123456789z",
                    "message": {
                        "id": "m1", "role": "company", "author": {"type": "agent"}, "text": "Approve?",
                        "extensions": {
                            "operations": {
                                "operation": {
                                    "operation_id": "op_conv", "revision": "r1",
                                    "summary": "Refund", "terms": {"amount": 10}, "expires_at": exp_iso,
                                }
                            }
                        },
                    },
                }],
            })
        if request.url.path == "/conversations/cnv_1/messages" and nonce_mode["always_401"]:
            return httpx.Response(
                401,
                headers={"WWW-Authenticate": 'DPoP error="use_dpop_nonce"', "DPoP-Nonce": "fresh-nonce"},
                json={"error": "use_dpop_nonce"},
            )
        return httpx.Response(202, json={
            "conversation_id": "cnv_1", "cursor": "c2",
            "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent", "events": [],
        })

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(oauth_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(session_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def exercise():
        async with SignedOutConversation(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as conv:
            await conv.task_coverage()
            await conv.attach_account(tokens, account_key="acct-1", required_scopes={"orders:write"}, authorize_account=lambda *_: True)
            page = await conv.send("Refund please", wait=0)
            assert isinstance(page, Response)
            conv.acknowledge_events()
            assert conv.pending_operation() is not None

            nonce_mode["always_401"] = True
            with pytest.raises(ProtocolError) as err:
                await conv.approve_operation("op_conv", "r1", authorize=lambda _: True)
            assert err.value.status_code == 401 and err.value.code == "use_dpop_nonce"
            assert not isinstance(err.value, OutcomeUnknownError)
            assert conv.uncertain_message_id is None
            assert conv.pending_operation() is not None

    asyncio.run(exercise())


def test_public_validate_checkpoint_and_allow_initial_export(monkeypatch, p256_key):
    from poppy_agent.conversation import validate_checkpoint

    _install_company(monkeypatch, lambda _req: httpx.Response(201, json={"conversation_id": "cnv_init"}))
    async def run():
        async with SignedOutConversation("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=Signer(p256_key, "k")) as conv:
            resp = await conv.send("hi", wait=None)
            assert resp.conversation_id == "cnv_init"
            with pytest.raises(ValueError, match="not ready for a checkpoint"):
                conv.export_checkpoint()
            cp = conv.export_checkpoint(allow_initial=True)
            assert cp["conversation_id"] == "cnv_init" and cp["cursor"] is None and cp["version"] == 1
            assert validate_checkpoint(cp, domain="example.com", client_id="https://agent.example/c", require_signed_out=True) == cp
            with pytest.raises(ValueError, match="owner"):
                validate_checkpoint(cp, domain="other.example")
    asyncio.run(run())
