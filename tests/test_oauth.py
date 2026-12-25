import asyncio
import base64
import json
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.oauth as oauth_module
from poppy_agent import DiscoveryError, DiscoveryResult
from poppy_agent.conversation import Signer
from poppy_agent.oauth import DeviceSignIn, DirectSignIn, OAuthError, Tokens


def claims(jwt):
    part = jwt.split('.')[1]
    return json.loads(base64.urlsafe_b64decode(part + '=' * (-len(part) % 4)))


def setup(monkeypatch, handler):
    async def safe(*args):
        pass
    monkeypatch.setattr('poppy_agent.oauth._assert_safe_url', safe)
    metadata = {'issuer': 'https://auth.example', 'grant_types_supported': ['refresh_token', 'urn:ietf:params:oauth:grant-type:device_code'],
                'device_authorization_endpoint': 'https://auth.example/device', 'token_endpoint': 'https://auth.example/token',
                'revocation_endpoint': 'https://auth.example/revoke', 'dpop_signing_alg_values_supported': ['ES256']}
    company = DiscoveryResult('example.com', 'https://example.com/.well-known/poppy.json', '1.0',
                              {'name': 'Example', 'domain': 'example.com'}, {}, {'auth': {}}, identifier=metadata['issuer'], issuer_metadata=metadata)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return DeviceSignIn(company, 'https://agent.example/client.json', Signer(ec.generate_private_key(ec.SECP256R1()), 'key'), http=client)


def test_device_poll_nonce_rotation_refresh_and_revocation(monkeypatch):
    requests = []
    async def handler(request):
        form = parse_qs(request.content.decode())
        assertion = claims(form['client_assertion'][0])
        assert assertion['aud'] == 'https://auth.example' and assertion['iss'] == assertion['sub'] == 'https://agent.example/client.json'
        assert assertion['exp'] - assertion['iat'] <= 300
        requests.append((request, form))
        if request.url.path == '/device':
            assert form['scope'] == ['read write'] and 'resource' not in form
            return httpx.Response(200, json={'device_code': 'secret-code', 'user_code': 'USER', 'verification_uri': 'https://auth.example/verify', 'expires_in': 120, 'interval': 1})
        if request.url.path == '/revoke':
            assert form['token'] == ['rotated'] and form['token_type_hint'] == ['refresh_token']
            return httpx.Response(200)
        proof = claims(request.headers['dpop'])
        assert proof['htu'] == 'https://auth.example/token' and proof['htm'] == 'POST'
        if len(requests) == 2:
            return httpx.Response(400, json={'error': 'use_dpop_nonce'}, headers={'DPoP-Nonce': 'nonce'})
        assert proof['nonce'] == 'nonce'
        if form['grant_type'] == ['refresh_token']:
            return httpx.Response(200, json={'access_token': 'next', 'token_type': 'DPoP', 'refresh_token': 'rotated', 'scope': 'read'})
        return httpx.Response(200, json={'access_token': 'access', 'token_type': 'DPoP', 'refresh_token': 'refresh', 'scope': 'read write'})
    flow = setup(monkeypatch, handler)
    async def run():
        shown = await flow.start(['read', 'write'])
        assert shown['organization'] == 'Example' and 'device_code' not in shown
        with pytest.raises(OAuthError, match='poll_too_early'):
            await flow.poll()
        flow._next_poll = 0
        tokens = await flow.poll()
        assert tokens.scopes == {'read', 'write'}
        assert claims(tokens.dpop('GET', 'https://api.example/a?q=1'))['ath']
        refreshed = await flow.refresh(tokens, scopes=['read'])
        assert refreshed.refresh_token == 'rotated' and refreshed.grant_scopes == {'read', 'write'}
        await flow.revoke(refreshed)
        assert len({claims(form['client_assertion'][0])['jti'] for _, form in requests}) == len(requests)
        await flow.http.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('case', ['untrusted_link', 'overgrant', 'declined', 'expired'])
def test_reject_bad_or_expired_device_grants(monkeypatch, case):
    async def handler(request):
        if request.url.path == '/device':
            return httpx.Response(200, json={'device_code': 'secret', 'user_code': 'ABC', 'verification_uri': 'https://evil.example' if case == 'untrusted_link' else 'https://auth.example', 'expires_in': 30, 'interval': 1})
        if case == 'declined':
            return httpx.Response(400, json={'error': 'access_denied'})
        return httpx.Response(200, json={'access_token': 'a', 'refresh_token': 'r', 'token_type': 'Bearer', 'scope': 'read write'})
    flow = setup(monkeypatch, handler)
    async def run():
        if case == 'untrusted_link':
            with pytest.raises(OAuthError, match='invalid_verification_uri'):
                await flow.start(['read'])
        else:
            await flow.start(['read'])
            flow._next_poll = 0
            if case == 'expired':
                flow._deadline = 0
            with pytest.raises(OAuthError, match={'overgrant': 'invalid_response', 'declined': 'access_denied', 'expired': 'expired_token'}[case]):
                await flow.poll()
        await flow.http.aclose()
    asyncio.run(run())


def test_reject_token_cross_issuer_and_preserve_scope(monkeypatch):
    async def handler(request):
        if request.url.path == '/device':
            return httpx.Response(200, json={'device_code': 's', 'user_code': 'u', 'verification_uri': 'https://auth.example', 'expires_in': 30, 'interval': 1})
        return httpx.Response(200, json={'access_token': 'a', 'refresh_token': 'r', 'token_type': 'Bearer'})
    flow = setup(monkeypatch, handler)
    async def run():
        await flow.start(['read', 'write'])
        flow._next_poll = 0
        tokens = await flow.poll()
        other = setup(monkeypatch, handler)
        other.client_id = 'https://other.example/client.json'
        with pytest.raises(OAuthError, match='token_identity_mismatch'):
            await other.refresh(tokens)
        with pytest.raises(OAuthError, match='token_identity_mismatch'):
            await other.revoke(tokens)
        await flow.http.aclose()
        await other.http.aclose()
    asyncio.run(run())


def test_rate_limit_shared_across_flows_and_endpoints(monkeypatch):
    monkeypatch.setattr('poppy_agent._rate_limits', {})
    calls = []
    async def handler(request):
        calls.append(request.url.path)
        return httpx.Response(429, headers={'Retry-After': '60'}, content=b'')
    first = setup(monkeypatch, handler)
    second = setup(monkeypatch, handler)
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                   issuer=first.company.identifier, client_id=first.client_id)
    async def run():
        with pytest.raises(OAuthError) as error:
            await first.start(['read'])
        assert error.value.code == 'retry_later' and error.value.retry_after > 0
        with pytest.raises(OAuthError) as error:
            await second.refresh(token)
        assert error.value.code == 'retry_later' and error.value.retry_after > 0
        assert token.refresh_status == 'ready'
        assert calls == ['/device']
        await first.http.aclose()
        await second.http.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('case', ['timeout', 'server_error', 'server_error_with_oauth_code', 'invalid_response', 'cancelled'])
def test_refresh_uncertain_outcome_prevents_reuse(monkeypatch, case):
    requests = []
    async def handler(request):
        requests.append(request)
        if case == 'timeout':
            raise httpx.ReadTimeout('lost response', request=request)
        if case == 'cancelled':
            raise asyncio.CancelledError()
        if case == 'server_error':
            return httpx.Response(503, text='unavailable')
        if case == 'server_error_with_oauth_code':
            return httpx.Response(503, json={'error': 'invalid_grant'})
        return httpx.Response(200, json={'access_token': 'a'})
    flow = setup(monkeypatch, handler)
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                   issuer=flow.company.identifier, client_id=flow.client_id)
    async def run():
        with pytest.raises(asyncio.CancelledError if case == 'cancelled' else OAuthError) as error:
            await flow.refresh(token)
        if case != 'cancelled':
            assert error.value.code == 'refresh_outcome_unknown'
        assert token.refresh_status == 'unknown'
        with pytest.raises(OAuthError, match='refresh_outcome_unknown'):
            await flow.refresh(token)
        assert len(requests) == 1
        await flow.http.aclose()
    asyncio.run(run())


def test_refresh_rotation_blocks_old_token_and_definite_rejection_allows_retry(monkeypatch):
    calls = []
    async def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(400, json={'error': 'invalid_scope'})
        return httpx.Response(200, json={'access_token': 'new', 'refresh_token': 'rotated', 'token_type': 'Bearer'})
    flow = setup(monkeypatch, handler)
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                   issuer=flow.company.identifier, client_id=flow.client_id)
    async def run():
        with pytest.raises(OAuthError, match='invalid_scope'):
            await flow.refresh(token)
        assert token.refresh_status == 'ready'
        new = await flow.refresh(token)
        assert token.refresh_status == 'replaced' and new.refresh_status == 'ready'
        with pytest.raises(OAuthError, match='refresh_token_replaced'):
            await flow.refresh(token)
        assert len(calls) == 2
        await flow.http.aclose()
    asyncio.run(run())


def test_refresh_transfers_ownership_even_without_rotation(monkeypatch):
    calls = []
    async def handler(request):
        calls.append(request.url.path)
        if len(calls) == 1:
            return httpx.Response(200, json={'access_token': 'first', 'token_type': 'Bearer'})
        if request.url.path == '/token':
            return httpx.Response(200, json={'access_token': 'second', 'refresh_token': 'rotated', 'token_type': 'Bearer'})
        return httpx.Response(200)
    flow = setup(monkeypatch, handler)
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                   issuer=flow.company.identifier, client_id=flow.client_id)
    async def run():
        first, other = await asyncio.gather(flow.refresh(token), flow.refresh(token), return_exceptions=True)
        assert first.refresh_token == 'refresh'
        assert isinstance(other, OAuthError) and other.code == 'refresh_token_replaced'
        with pytest.raises(OAuthError, match='refresh_token_replaced'):
            await flow.revoke(token)
        second = await flow.refresh(first)
        assert first.refresh_status == 'replaced' and second.refresh_token == 'rotated'
        with pytest.raises(OAuthError, match='refresh_token_replaced'):
            await flow.refresh(first)
        await flow.revoke(second)
        assert second.refresh_status == 'revoked'
        with pytest.raises(OAuthError, match='refresh_token_revoked'):
            await flow.refresh(second)
        assert calls == ['/token', '/token', '/revoke']
        await flow.http.aclose()
    asyncio.run(run())


def direct_setup(monkeypatch, handler, *, par=False, redirect_uri='https://agent.example/callback', registered=None):
    base = setup(monkeypatch, handler)
    base.metadata['grant_types_supported'].append('authorization_code')
    base.metadata['authorization_endpoint'] = 'https://auth.example/authorize'
    if par:
        base.metadata['pushed_authorization_request_endpoint'] = 'https://auth.example/par'
        base.metadata['require_pushed_authorization_requests'] = True
    return DirectSignIn(base.company, base.client_id, base.signer, redirect_uri=redirect_uri,
                        registered_redirect_uris=registered if registered is not None else [redirect_uri], authorize_callback=lambda proof: proof == 'trusted', http=base.http)


@pytest.mark.parametrize('par', [False, True])
def test_direct_sign_in_pkce_and_dpop_binding(monkeypatch, par):
    import hashlib
    from urllib.parse import urlencode, urlsplit

    from poppy_agent._core import _b64
    requests = []
    async def handler(request):
        form = parse_qs(request.content.decode())
        requests.append((request, form))
        assert claims(form['client_assertion'][0])['aud'] == 'https://auth.example'
        if request.url.path == '/par':
            assert form['prompt'] == ['consent'] and form['code_challenge_method'] == ['S256']
            assert request.headers.get('dpop')
            return httpx.Response(201, json={'request_uri': 'urn:example:request', 'expires_in': 60})
        assert request.url.path == '/token' and form['grant_type'] == ['authorization_code']
        assert form['redirect_uri'] == ['https://agent.example/callback']
        challenge = _b64(hashlib.sha256(form['code_verifier'][0].encode()).digest())
        expected = requests[0][1]['code_challenge'][0] if par else authorize['code_challenge'][0]
        assert challenge == expected
        assert request.headers.get('dpop')
        if par:
            def header(jwt):
                part = jwt.split('.')[0]
                return json.loads(base64.urlsafe_b64decode(part + '=' * (-len(part) % 4)))
            assert header(request.headers['dpop'])['jwk'] == header(requests[0][0].headers['dpop'])['jwk']
        return httpx.Response(200, json={'access_token': 'access', 'refresh_token': 'refresh', 'token_type': 'DPoP', 'scope': 'read'})
    flow = direct_setup(monkeypatch, handler, par=par)
    async def run():
        result = await flow.start(['read'])
        authorize.update(parse_qs(urlsplit(result['authorization_url']).query))
        if par:
            assert set(authorize) == {'client_id', 'request_uri'} and result['expires_in'] == 60
            state = requests[0][1]['state'][0]
        else:
            assert authorize['prompt'] == ['consent'] and authorize['code_challenge_method'] == ['S256']
            state = authorize['state'][0]
        callback = 'https://agent.example/callback?' + urlencode({'state': state, 'iss': 'https://auth.example', 'code': 'code-secret'})
        token = await flow.finish(callback, provenance='trusted')
        assert token.scopes == {'read'} and token.dpop_key is flow.dpop_key
        with pytest.raises(OAuthError, match='authorization_not_pending'):
            await flow.finish(callback, provenance='trusted')
        await flow.http.aclose()
    authorize = {}
    asyncio.run(run())


@pytest.mark.parametrize('alteration', ['state', 'issuer', 'callback', 'duplicate', 'missing_issuer'])
def test_direct_rejects_untrusted_callback(monkeypatch, alteration):
    from urllib.parse import urlencode, urlsplit
    async def handler(request):
        pytest.fail('Untrusted callback must not cause a token request')
    flow = direct_setup(monkeypatch, handler)
    async def run():
        result = await flow.start(['read'])
        state = parse_qs(urlsplit(result['authorization_url']).query)['state'][0]
        params = {'state': state, 'iss': 'https://auth.example', 'code': 'secret'}
        path = 'https://agent.example/callback'
        if alteration == 'state':
            params['state'] = 'wrong'
        elif alteration == 'issuer':
            params['iss'] = 'https://other.example'
        elif alteration == 'missing_issuer':
            del params['iss']
        elif alteration == 'callback':
            path = 'https://other.example/callback'
        callback = path + '?' + urlencode(params) + ('&state=other' if alteration == 'duplicate' else '')
        with pytest.raises(OAuthError, match='invalid_authorization_response'):
            await flow.finish(callback, provenance='trusted')
        await flow.http.aclose()
    asyncio.run(run())


def test_direct_registered_redirect_par_required_and_decline(monkeypatch):
    from urllib.parse import urlencode, urlsplit
    async def handler(request):
        pytest.fail('No network request expected')
    with pytest.raises(ValueError, match='Invalid redirect URI'):
        direct_setup(monkeypatch, handler, registered=['https://agent.example/other'])
    flow = direct_setup(monkeypatch, handler, redirect_uri='http://127.0.0.1:9000/callback')
    async def run():
        flow.metadata['require_pushed_authorization_requests'] = True
        with pytest.raises(OAuthError, match='par_required'):
            await flow.start(['read'])
        flow.metadata.pop('require_pushed_authorization_requests')
        result = await flow.start(['read'])
        state = parse_qs(urlsplit(result['authorization_url']).query)['state'][0]
        query = urlencode({'state': state, 'iss': 'https://auth.example', 'error': 'access_denied'})
        with pytest.raises(OAuthError, match='access_denied'):
            await flow.finish('http://127.0.0.1:9000/callback?' + query, provenance='trusted')
        with pytest.raises(OAuthError, match='authorization_not_pending'):
            await flow.finish('http://127.0.0.1:9000/callback?' + query, provenance='trusted')
        await flow.http.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('response', [httpx.Response(200, json={'request_uri': 'urn:x', 'expires_in': 60}),
                                     httpx.Response(201, json={'request_uri': 'urn:x', 'expires_in': 0}),
                                     httpx.Response(201, json={'request_uri': '', 'expires_in': 60})])
def test_direct_rejects_invalid_par_response(monkeypatch, response):
    async def handler(request):
        return response
    flow = direct_setup(monkeypatch, handler, par=True)
    async def run():
        with pytest.raises(OAuthError, match='invalid_response'):
            await flow.start(['read'])
        with pytest.raises(OAuthError, match='authorization_not_pending'):
            await flow.finish('https://agent.example/callback', provenance='trusted')
        await flow.http.aclose()
    asyncio.run(run())


def test_direct_rejects_redirect_on_other_https_host(monkeypatch):
    async def handler(request):
        pytest.fail('No request expected')
    with pytest.raises(ValueError, match='Invalid redirect URI'):
        direct_setup(monkeypatch, handler, redirect_uri='https://other.example/callback')


@pytest.mark.parametrize('redirect,registered', [
    ('http://127.0.0.1:43123/callback', 'http://127.0.0.1/callback'),
    ('http://[::1]:43123/callback?mode=local', 'http://[::1]:9/callback?mode=local'),
])
def test_direct_accepts_registered_loopback_different_port(monkeypatch, redirect, registered):
    async def handler(request):
        pytest.fail('No network request expected')
    flow = direct_setup(monkeypatch, handler, redirect_uri=redirect, registered=[registered])
    asyncio.run(flow.http.aclose())


@pytest.mark.parametrize('redirect,registered', [
    ('http://127.0.0.1:1234/other', 'http://127.0.0.1/callback'),
    ('http://127.0.0.1:1234/callback?x=2', 'http://127.0.0.1/callback?x=1'),
    ('http://127.0.0.2:1234/callback', 'http://127.0.0.1/callback'),
    ('http://127.0.0.1:1234/callback', 'https://127.0.0.1/callback'),
    ('https://agent.example:444/callback', 'https://agent.example:443/callback'),
    ('http://localhost:1234/callback', 'http://localhost/callback'),
])
def test_direct_rejects_non_port_redirect_changes(monkeypatch, redirect, registered):
    async def handler(request):
        pytest.fail('No network request expected')
    with pytest.raises(ValueError):
        direct_setup(monkeypatch, handler, redirect_uri=redirect, registered=[registered])


def test_direct_valid_callback_requires_initiating_user_provenance(monkeypatch):
    from urllib.parse import urlencode, urlsplit
    requests = []
    async def handler(request):
        requests.append(request)
        pytest.fail('Wrong-user callback must never exchange the code')
    flow = direct_setup(monkeypatch, handler)
    async def run():
        result = await flow.start(['read'])
        state = parse_qs(urlsplit(result['authorization_url']).query)['state'][0]
        url = 'https://agent.example/callback?' + urlencode({'state': state, 'iss': 'https://auth.example', 'code': 'secret'})
        with pytest.raises(OAuthError, match='callback_not_authorized'):
            await flow.finish(url, provenance='wrong-user')
        with pytest.raises(OAuthError, match='authorization_not_pending'):
            await flow.finish(url, provenance='trusted')
        assert not requests
        await flow.http.aclose()
    asyncio.run(run())


def test_direct_rejects_missing_provenance_even_if_callback_accepts(monkeypatch):
    from urllib.parse import urlencode, urlsplit
    async def handler(request):
        pytest.fail('Missing evidence must not reach token endpoint')
    flow = direct_setup(monkeypatch, handler)
    flow.authorize_callback = lambda evidence: True
    async def run():
        result = await flow.start(['read'])
        state = parse_qs(urlsplit(result['authorization_url']).query)['state'][0]
        url = 'https://agent.example/callback?' + urlencode({'state': state, 'iss': 'https://auth.example', 'code': 'secret'})
        with pytest.raises(OAuthError, match='callback_not_authorized'):
            await flow.finish(url, provenance=None)
        await flow.http.aclose()
    asyncio.run(run())


def test_refresh_records_requested_resource_on_returned_token(monkeypatch):
    async def handler(request):
        form = parse_qs(request.content.decode())
        assert form['resource'] == ['https://api.example/service']
        return httpx.Response(200, json={'access_token': 'a2', 'token_type': 'Bearer'})
    flow = setup(monkeypatch, handler)
    token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None,
                   issuer=flow.company.identifier, client_id=flow.client_id)
    async def run():
        result = await flow.refresh(token, resource='https://api.example/service')
        assert result.resource == 'https://api.example/service'
        assert token.refresh_status == 'replaced'
        await flow.http.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('server,payload,expected', [
    ('https://api.example/v1', None, None),
    ('https://api.example/v1', {'resource': 'https://example.com', 'authorization_servers': ['https://auth.example']}, None),
    ('https://api.example/v1', {'resource': 'https://example.com', 'authorization_servers': ['https://other.example']}, None),
    ('https://example.com', {'resource': 'https://example.com', 'authorization_servers': ['https://auth.example']}, None),
    ('https://example.com', {'resource': 'https://example.com', 'authorization_servers': ['https://other.example']}, 'resource_issuer_mismatch'),
    ('https://api.example/v1', {'resource': 'https://api.example/v1', 'authorization_servers': ['https://auth.example']}, 'https://api.example/v1'),
    ('https://api.example/v1', {'resource': 'https://api.example/v1', 'authorization_servers': ['https://auth.example', None]}, 'invalid_metadata'),
    ('https://api.example/v1', {'resource': 'https://api.example/v1', 'authorization_servers': ['https://auth.example', 'http://bad.example']}, 'invalid_metadata'),
    ('https://api.example/v1', {'resource': 'https://other.example/v1', 'authorization_servers': ['https://auth.example']}, 'invalid_metadata'),
    ('https://api.example/v1', {'authorization_servers': ['https://auth.example']}, 'invalid_metadata'),
])
def test_resource_for_server_fails_closed_on_mismatched_metadata(monkeypatch, server, payload, expected):
    from poppy_agent.oauth import _resource_for_server
    async def fake_fetch(client, url, authorize, *, optional=False):
        return payload, url
    monkeypatch.setattr('poppy_agent.oauth._fetch', fake_fetch)
    async def run():
        if expected in ('invalid_metadata', 'resource_issuer_mismatch'):
            with pytest.raises(OAuthError, match=expected):
                await _resource_for_server(server, 'example.com', 'https://auth.example')
        else:
            assert await _resource_for_server(server, 'example.com', 'https://auth.example') == expected
    asyncio.run(run())


def test_offline_access_requested_and_excluded_from_business_scopes(monkeypatch):
    from urllib.parse import urlencode, urlsplit
    seen_scopes = []
    async def handler(request):
        form = parse_qs(request.content.decode())
        if 'scope' in form:
            seen_scopes.append((request.url.path, form['scope'][0]))
        if request.url.path == '/par':
            return httpx.Response(201, json={'request_uri': 'urn:par:1', 'expires_in': 60})
        if form.get('grant_type') == ['refresh_token']:
            return httpx.Response(200, json={'access_token': 'a2', 'token_type': 'Bearer', 'refresh_token': 'r2', 'scope': 'offline_access read'})
        return httpx.Response(200, json={'access_token': 'a1', 'token_type': 'Bearer', 'refresh_token': 'r1', 'scope': 'offline_access read write'})
    flow = direct_setup(monkeypatch, handler)
    flow.metadata['scopes_supported'] = ['read', 'write', 'offline_access']
    flow.metadata['pushed_authorization_request_endpoint'] = 'https://auth.example/par'
    async def run():
        started = await flow.start(['read', 'write'])
        assert seen_scopes[-1] == ('/par', 'offline_access read write')
        auth_q = parse_qs(urlsplit(started['authorization_url']).query)
        assert auth_q['request_uri'] == ['urn:par:1']
        callback = 'https://agent.example/callback?' + urlencode({'state': flow._state, 'iss': 'https://auth.example', 'code': 'c'})
        tokens = await flow.finish(callback, provenance='trusted')
        assert tokens.scopes == {'read', 'write'} and tokens.grant_scopes == {'read', 'write'}
        assert tokens.offline_access_granted is True
        refreshed = await flow.refresh(tokens, scopes=['read'])
        assert seen_scopes[-1] == ('/token', 'offline_access read')
        assert refreshed.scopes == {'read'} and refreshed.grant_scopes == {'read', 'write'}
        assert refreshed.offline_access_granted is True
        with pytest.raises(ValueError):
            await flow.start(['offline_access'])
        await flow.http.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('sign_in_advertised,sign_in_scope,refresh_advertised,expected_refresh_scope,expected_offline', [
    (True, 'read write', True, 'offline_access read', True),
    (True, None, True, 'offline_access read', True),
    (True, 'offline_access read write', False, 'read', True),
    (False, 'read write', True, 'read', False),
])
def test_offline_access_refresh_respects_original_grant(monkeypatch, sign_in_advertised, sign_in_scope, refresh_advertised, expected_refresh_scope, expected_offline):
    from urllib.parse import urlencode, urlsplit
    refresh_scopes = []
    async def handler(request):
        form = parse_qs(request.content.decode())
        if form.get('grant_type') == ['refresh_token']:
            refresh_scopes.append(form['scope'][0])
            return httpx.Response(200, json={'access_token': 'a2', 'token_type': 'Bearer', 'refresh_token': 'r2', 'scope': 'read'})
        payload = {'access_token': 'a1', 'token_type': 'Bearer', 'refresh_token': 'r1'}
        if sign_in_scope is not None:
            payload['scope'] = sign_in_scope
        return httpx.Response(200, json=payload)
    flow = direct_setup(monkeypatch, handler)
    flow.metadata['scopes_supported'] = ['read', 'write', 'offline_access'] if sign_in_advertised else ['read', 'write']
    async def run():
        started = await flow.start(['read', 'write'])
        auth_q = parse_qs(urlsplit(started['authorization_url']).query)
        assert auth_q['scope'] == ['offline_access read write' if sign_in_advertised else 'read write']
        callback = 'https://agent.example/callback?' + urlencode({'state': auth_q['state'][0], 'iss': 'https://auth.example', 'code': 'c'})
        tokens = await flow.finish(callback, provenance='trusted')
        assert tokens.offline_access_granted is expected_offline
        flow.metadata['scopes_supported'] = ['read', 'write', 'offline_access'] if refresh_advertised else ['read', 'write']
        refreshed = await flow.refresh(tokens, scopes=['read'])
        assert refresh_scopes == [expected_refresh_scope]
        assert refreshed.scopes == {'read'} and refreshed.offline_access_granted is expected_offline
        await flow.http.aclose()
    asyncio.run(run())


def test_offline_access_excluded_even_when_unadvertised(monkeypatch):
    from urllib.parse import urlencode, urlsplit
    mode = {'scope': 'read'}
    async def handler(request):
        return httpx.Response(200, json={'access_token': 'a1', 'token_type': 'Bearer', 'refresh_token': 'r1', 'scope': mode['scope']})
    flow = direct_setup(monkeypatch, handler)
    flow.metadata.pop('scopes_supported', None)
    async def run():
        with pytest.raises(ValueError):
            await flow.start(['offline_access'])
        started = await flow.start(['offline_access', 'read'])
        auth_q = parse_qs(urlsplit(started['authorization_url']).query)
        assert auth_q['scope'] == ['read']
        callback = 'https://agent.example/callback?' + urlencode({'state': auth_q['state'][0], 'iss': 'https://auth.example', 'code': 'c'})
        tokens = await flow.finish(callback, provenance='trusted')
        assert tokens.scopes == {'read'} and tokens.grant_scopes == {'read'} and tokens.offline_access_granted is False
        mode['scope'] = 'offline_access'
        started = await flow.start(['read'])
        auth_q = parse_qs(urlsplit(started['authorization_url']).query)
        callback = 'https://agent.example/callback?' + urlencode({'state': auth_q['state'][0], 'iss': 'https://auth.example', 'code': 'c'})
        with pytest.raises(OAuthError, match='access_denied'):
            await flow.finish(callback, provenance='trusted')
        await flow.http.aclose()
    asyncio.run(run())


def test_offline_access_device_wire_scope_and_only_grant_decline(monkeypatch):
    device_scopes = []
    async def handler(request):
        form = parse_qs(request.content.decode())
        if request.url.path == '/device':
            device_scopes.append(form['scope'][0])
            return httpx.Response(200, json={'device_code': 'dev', 'user_code': 'CODE',
                                             'verification_uri': 'https://auth.example/v', 'expires_in': 60, 'interval': 1})
        return httpx.Response(200, json={'access_token': 'a1', 'token_type': 'Bearer', 'refresh_token': 'r1', 'scope': 'offline_access'})
    flow = setup(monkeypatch, handler)
    flow.metadata['scopes_supported'] = ['read', 'offline_access']
    async def run():
        await flow.start(['read'])
        assert device_scopes == ['offline_access read']
        flow._next_poll = 0
        with pytest.raises(OAuthError, match='access_denied'):
            await flow.poll()
        with pytest.raises(OAuthError, match='expired_token'):
            await flow.poll()
        await flow.http.aclose()
    asyncio.run(run())


def test_offline_access_only_refresh_marks_unknown_and_blocks_retry(monkeypatch):
    async def handler(request):
        return httpx.Response(200, json={'access_token': 'a2', 'token_type': 'Bearer', 'refresh_token': 'r2', 'scope': 'offline_access'})
    flow = setup(monkeypatch, handler)
    flow.metadata['scopes_supported'] = ['read', 'offline_access']
    tokens = Tokens('a1', 'Bearer', 'r1', frozenset({'read'}), None, issuer='https://auth.example',
                    client_id='https://agent.example/client.json', offline_access_granted=True)
    async def run():
        with pytest.raises(OAuthError, match='refresh_outcome_unknown'):
            await flow.refresh(tokens, scopes=['read'])
        assert tokens.refresh_status == 'unknown'
        with pytest.raises(OAuthError, match='refresh_outcome_unknown'):
            await flow.refresh(tokens, scopes=['read'])
        await flow.http.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('raw_url,expected_htu', [
    ('https://API.EXAMPLE.COM:443', 'https://api.example.com/'),
    ('https://API.EXAMPLE.COM:443/v1/items%20list?a=1', 'https://api.example.com/v1/items%20list'),
    ('https://example.com/caf\u00e9?x=2', 'https://example.com/caf%C3%A9'),
])
def test_dpop_and_session_htu_normalize_root_and_host(raw_url, expected_htu):
    from poppy_agent.oauth import _proof
    key = ec.generate_private_key(ec.SECP256R1())
    dpop_claims = claims(_proof(key, 'get', raw_url))
    assert dpop_claims['htu'] == expected_htu and dpop_claims['htm'] == 'GET'
    delegation = Signer(key, 'k').delegate('https://agent.example/client.json')
    session_claims = claims(delegation.session('https://agent.example/client.json', 'https://example.com', 's' * 24, 'u', 'GET', raw_url))
    assert session_claims['htu'] == expected_htu


def test_oauth_pre_dispatch_error_preserves_refresh_status_and_blocks_browser_scope(monkeypatch):
    """P1: Pre-dispatch DNS/policy errors must not brick refresh_status='unknown'; block poppy:browser-sign-in without endpoint."""
    key = ec.generate_private_key(ec.SECP256R1())
    company = SimpleNamespace(
        identifier="https://auth.example.com",
        organization={"name": "Ex", "domain": "example.com"},
        document={"web": {}},
        issuer_metadata={
            "issuer": "https://auth.example.com",
            "authorization_endpoint": "https://auth.example.com/authorize",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "revocation_endpoint": "https://auth.example.com/revoke",
            "grant_types_supported": ["authorization_code", "urn:ietf:params:oauth:grant-type:device_code", "refresh_token"],
        },
    )
    tokens = Tokens(
        "acc", "Bearer", "ref", frozenset({"orders:read"}), None,
        issuer="https://auth.example.com", client_id="https://agent.example/c.json", user_id="u1",
    )

    async def fail_dns(_url):
        raise DiscoveryError("unsafe_address", "DNS outage")

    monkeypatch.setattr(oauth_module, "_assert_safe_url", fail_dns)
    client = DeviceSignIn(company, "https://agent.example/c.json", Signer(key, "k1"))
    with pytest.raises(DiscoveryError):
        asyncio.run(client.refresh(tokens))
    assert tokens.refresh_status == "ready"
    with pytest.raises(DiscoveryError):
        asyncio.run(client.revoke(tokens))
    assert tokens.refresh_status == "ready"

    # poppy:browser-sign-in without web.browser_session_endpoint is rejected
    with pytest.raises(OAuthError) as err:
        asyncio.run(client.start(["poppy:browser-sign-in"]))
    assert err.value.code == "invalid_scope"

    direct = DirectSignIn(
        company, "https://agent.example/c.json", Signer(key, "k1"),
        redirect_uri="http://127.0.0.1/callback", registered_redirect_uris=["http://127.0.0.1/callback"],
        authorize_callback=lambda _: True,
    )
    with pytest.raises(OAuthError) as err2:
        asyncio.run(direct.start(["poppy:browser-sign-in"]))
    assert err2.value.code == "invalid_scope"
    asyncio.run(client.aclose())
    asyncio.run(direct.aclose())


def test_direct_sign_in_preflight_handles_null_auth():
    company = SimpleNamespace(
        protocol_version="1.0",
        identifier="https://issuer.example",
        organization={"domain": "example.com"},
        document={"auth": None},
        issuer_metadata={
            "issuer": "https://issuer.example",
            "authorization_endpoint": "https://issuer.example/authorize",
            "token_endpoint": "https://issuer.example/token",
            "grant_types_supported": ["authorization_code"],
            "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["private_key_jwt"],
        },
        protected_resource_metadata={"resource": "https://example.com"},
    )
    flow = DirectSignIn(
        company,
        "https://agent.example/client.json",
        signer=SimpleNamespace(),
        redirect_uri="http://127.0.0.1:8765/callback",
        registered_redirect_uris=["http://127.0.0.1/callback"],
        authorize_callback=lambda _url: True,
    )
    assert flow.preflight(["orders:read"]) == frozenset({"orders:read"})
    company.issuer_metadata["grant_types_supported"] = []
    with pytest.raises(OAuthError) as exc:
        flow.preflight(["orders:read"])
    assert exc.value.code == "direct_sign_in_unavailable"


def test_direct_sign_in_redirect_uri_hardening_and_public_token_persistence(p256_key):
    company = SimpleNamespace(
        protocol_version="1.0", identifier="https://issuer.example", organization={"domain": "example.com"},
        document={"auth": {"scopes": {"orders:read": "Read"}, "scope_hints": {"orders:read": {"changes": "none", "personal_data": True}}}},
        issuer_metadata={
            "issuer": "https://issuer.example", "authorization_endpoint": "https://issuer.example/authorize",
            "token_endpoint": "https://issuer.example/token", "grant_types_supported": ["authorization_code", "urn:ietf:params:oauth:grant-type:device_code"],
        },
        protected_resource_metadata={"resource": "https://example.com", "scopes_supported": ["orders:read"]},
    )
    # Reject empty fragment, backslash, non-ASCII, control chars, and surface registered-URI mismatch error
    for bad in ("http://127.0.0.1:8765/cb#", "http://127.0.0.1:8765/cb\\x", "http://127.0.0.1:8765/cb\u00e9", "http://127.0.0.1:8765/cb\x00"):
        with pytest.raises(ValueError, match="Invalid redirect URI"):
            DirectSignIn(company, "https://agent.example/c", Signer(p256_key, "k"), redirect_uri=bad, registered_redirect_uris=["http://127.0.0.1/cb"], authorize_callback=lambda _: True)
    with pytest.raises(ValueError, match="must match a registered URI"):
        DirectSignIn(company, "https://agent.example/c", Signer(p256_key, "k"), redirect_uri="http://127.0.0.1:8765/other", registered_redirect_uris=["http://127.0.0.1/cb"], authorize_callback=lambda _: True)
    # Public Tokens.to_dict()/from_dict(), refresh_persisted/revoke_persisted, sign_in_capabilities/available_sign_in_flows
    tok = Tokens("acc", "DPoP", "ref", frozenset({"orders:read"}), ec.generate_private_key(ec.SECP256R1()), 120, issuer="https://issuer.example", client_id="https://agent.example/c", user_id="u", offline_access_granted=True)
    raw = tok.to_dict()
    reloaded = Tokens.from_dict(raw)
    assert reloaded.access_token == "acc" and reloaded.offline_access_granted is True and reloaded.dpop_key is not None
    with pytest.raises(ValueError, match="offline_access_granted"):
        Tokens.from_dict({**raw, "offline_access_granted": "yes"})
    states: list[str | None] = []
    class _FakeClient:
        async def refresh(self, t, **_kw):
            return Tokens("acc2", "DPoP", "ref2", t.scopes, t.dpop_key, 120, issuer=t.issuer, client_id=t.client_id, user_id=t.user_id)
        async def revoke(self, t):
            t.refresh_status = "revoked"
    refreshed = asyncio.run(oauth_module.refresh_persisted(_FakeClient(), reloaded, persist=lambda _t, s: states.append(s)))
    assert refreshed.access_token == "acc2" and states == ["unknown", None]
    states.clear()
    asyncio.run(oauth_module.revoke_persisted(_FakeClient(), refreshed, persist=lambda _t, s: states.append(s)))
    assert refreshed.refresh_status == "revoked" and states == ["unknown", "revoked"]
    caps = oauth_module.sign_in_capabilities(company)
    assert caps["direct"]["enabled"] is True and caps["device"]["enabled"] is True
    assert oauth_module.available_sign_in_flows(company) == ["direct"]


def test_direct_sign_in_rejects_malformed_registered_loopback_uri(p256_key):
    company = DiscoveryResult(
        input_domain="example.com", source_url="https://example.com/.well-known/poppy.json",
        protocol_version="1.0", organization={"domain": "example.com"}, interfaces={},
        document={}, document_source_url="https://example.com/.well-known/poppy.json",
        identifier="https://issuer.example",
        issuer_metadata={
            "issuer": "https://issuer.example",
            "authorization_endpoint": "https://issuer.example/authorize",
            "token_endpoint": "https://issuer.example/token",
            "grant_types_supported": ["authorization_code"],
        },
    )
    with pytest.raises(ValueError, match="must match a registered URI"):
        DirectSignIn(
            company, "https://agent.example/client.json", Signer(p256_key, "kid"),
            redirect_uri="http://127.0.0.1:49152/callback",
            registered_redirect_uris=["http://127.0.0.1/callback#"],
            authorize_callback=lambda _p: True,
        )


def test_tokens_dict_roundtrip_strict_dpop_status_scope_and_offline_validation(p256_key):
    from cryptography.hazmat.primitives import serialization

    p384 = ec.generate_private_key(ec.SECP384R1())
    bad_dpop_tokens = Tokens("acc", "DPoP", "ref", frozenset({"read"}), p384, issuer="https://issuer.example", client_id="c")
    with pytest.raises(ValueError, match="DPoP"):
        bad_dpop_tokens.to_dict()
    valid = Tokens("acc", "DPoP", "ref", frozenset({"read"}), p256_key, issuer="https://issuer.example", client_id="c")
    valid.offline_access_granted = "false"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="offline_access_granted"):
        valid.to_dict()
    valid.offline_access_granted = False
    rec = valid.to_dict()
    restored = Tokens.from_dict(rec)
    assert restored.access_token == "acc" and restored.token_type == "DPoP" and restored.dpop_key is not None
    encrypted_pem = p256_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"secret"),
    ).decode("ascii")
    for bad_key in ("", False, 0, [], None, encrypted_pem):
        with pytest.raises(ValueError, match="DPoP"):
            Tokens.from_dict({**rec, "dpop_key": bad_key})
    for bad_status in ("expired", 123, []):
        with pytest.raises(ValueError, match="refresh_status"):
            Tokens.from_dict({**rec, "refresh_status": bad_status})
    for bad_scope in (["read write"], [""], ["bad\nscope"]):
        with pytest.raises(ValueError, match="scopes"):
            Tokens.from_dict({**rec, "scopes": bad_scope})


def test_persisted_refresh_and_revoke_reject_async_persist_before_dispatch(p256_key):
    valid = Tokens("acc", "DPoP", "ref", frozenset({"read"}), p256_key, issuer="https://issuer.example", client_id="c")
    called = []
    class _FakeClient:
        async def refresh(self, *a, **kw):
            called.append("refresh")
        async def revoke(self, *a, **kw):
            called.append("revoke")
    async def async_persist(_t, _s):
        return None
    with pytest.raises(TypeError, match="synchronous"):
        asyncio.run(oauth_module.refresh_persisted(_FakeClient(), valid, persist=async_persist))
    with pytest.raises(TypeError, match="synchronous"):
        asyncio.run(oauth_module.revoke_persisted(_FakeClient(), valid, persist=async_persist))
    assert called == []


def test_direct_loopback_terminal_close_and_single_use(monkeypatch):
    async def run_loopback():
        lb_closed = oauth_module.DirectLoopback()
        await lb_closed.close()
        with pytest.raises(RuntimeError, match="closed"):
            await lb_closed.open(0)

        # Close occurring while asyncio.start_server is suspended closes the returned server and raises
        started = asyncio.Event()
        release = asyncio.Event()
        closed_servers = []
        class _DummyServer:
            def close(self):
                closed_servers.append("close")
            async def wait_closed(self):
                closed_servers.append("wait_closed")
        real_start = asyncio.start_server
        async def slow_start(*a, **kw):
            started.set()
            await release.wait()
            return _DummyServer()
        monkeypatch.setattr(asyncio, "start_server", slow_start)
        lb_race = oauth_module.DirectLoopback()
        open_task = asyncio.create_task(lb_race.open(0))
        await asyncio.wait_for(started.wait(), timeout=2)
        await lb_race.close()
        release.set()
        with pytest.raises(RuntimeError, match="closed during startup"):
            await open_task
        assert closed_servers == ["close", "wait_closed"]
        monkeypatch.setattr(asyncio, "start_server", real_start)

        lb = oauth_module.DirectLoopback()
        await lb.open(0)
        try:
            with pytest.raises(RuntimeError, match="single-use"):
                await lb.open(0)
        finally:
            await lb.close()
    asyncio.run(run_loopback())


def test_sign_in_capabilities_and_available_flows_agreement():
    unverified = SimpleNamespace(
        protocol_version="1.0", document={}, identifier="https://issuer.example",
        issuer_metadata={"issuer": "https://other.example", "authorization_endpoint": "https://other.example/auth",
                         "grant_types_supported": ["authorization_code"]},
    )
    assert oauth_module.sign_in_capabilities(unverified)["issuer_metadata_verified"] is False
    assert oauth_module.available_sign_in_flows(unverified) == []
    missing_ep = SimpleNamespace(
        protocol_version="1.0", document={}, identifier="https://issuer.example",
        issuer_metadata={"issuer": "https://issuer.example", "grant_types_supported": ["authorization_code"]},
    )
    assert oauth_module.sign_in_capabilities(missing_ep)["direct"]["endpoint_advertised"] is False
    assert oauth_module.available_sign_in_flows(missing_ep) == []
    no_dpop = SimpleNamespace(
        protocol_version="1.0", document={}, identifier="https://issuer.example",
        issuer_metadata={"issuer": "https://issuer.example", "authorization_endpoint": "https://issuer.example/auth",
                         "grant_types_supported": ["authorization_code"], "dpop_signing_alg_values_supported": ["RS256"]},
    )
    assert oauth_module.sign_in_capabilities(no_dpop)["direct"]["enabled"] is False
    assert oauth_module.available_sign_in_flows(no_dpop) == []
    par_missing = SimpleNamespace(
        protocol_version="1.0", document={}, identifier="https://issuer.example",
        issuer_metadata={"issuer": "https://issuer.example", "authorization_endpoint": "https://issuer.example/auth",
                         "grant_types_supported": ["authorization_code"], "require_pushed_authorization_requests": True},
    )
    assert oauth_module.sign_in_capabilities(par_missing)["direct"]["enabled"] is False
    assert oauth_module.available_sign_in_flows(par_missing) == []
