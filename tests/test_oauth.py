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
