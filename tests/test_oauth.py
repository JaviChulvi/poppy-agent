import asyncio
import base64
import json
from urllib.parse import parse_qs

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent import DiscoveryResult
from poppy_agent.conversation import Signer
from poppy_agent.oauth import DeviceSignIn, OAuthError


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
    from poppy_agent.oauth import Tokens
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
    from poppy_agent.oauth import Tokens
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
    from poppy_agent.oauth import Tokens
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
    from poppy_agent.oauth import Tokens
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


def test_refresh_records_requested_resource_on_returned_token(monkeypatch):
    from poppy_agent.oauth import Tokens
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
