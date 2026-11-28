import asyncio
import base64
import hashlib
import json

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent.conversation import ProtocolError, Signer, SignedOutConversation, UnsupportedConversation
from poppy_agent.oauth import Tokens
import poppy_agent.oauth as openapi_module
from test_conversation import _install_company, _page, _verify_es256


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
    import poppy_agent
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
