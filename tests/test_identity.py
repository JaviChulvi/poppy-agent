import base64
import json

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

from poppy_agent.identity import HostedIdentityClient, IdentityError, _b64


def test_identity_retry_rotation_and_retirement(tmp_path):
    challenges, completed = {}, {}
    public = None
    fail_after_commit = False

    def handler(request):
        nonlocal public, fail_after_commit
        data = json.loads(request.content)
        if request.url.path.endswith('/challenges'):
            cid = str(len(challenges) + 1)
            binding = {'base_url': 'https://identity.example', 'challenge_id': cid, 'action': data['action'], 'identity_id': data.get('identity_id'),
                       'public_jwk': data.get('public_jwk'), 'ask': data.get('ask', True)}
            challenges[cid] = binding
            signing = 'poppy-identity-v1.' + _b64(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode())
            return httpx.Response(200, json={'challenge_id': cid, 'signing_input': signing})
        cid = data['challenge_id']
        if cid not in completed:
            binding = challenges[cid]
            message = ('poppy-identity-v1.' + _b64(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode())).encode()
            def verify(jwk, encoded):
                def dec(value):
                    return base64.urlsafe_b64decode(value + '=' * (-len(value) % 4))
                numbers = ec.EllipticCurvePublicNumbers(int.from_bytes(dec(jwk['x']), 'big'), int.from_bytes(dec(jwk['y']), 'big'), ec.SECP256R1())
                raw = dec(encoded)
                numbers.public_key().verify(utils.encode_dss_signature(int.from_bytes(raw[:32], 'big'), int.from_bytes(raw[32:], 'big')), message, ec.ECDSA(hashes.SHA256()))
            verify(binding['public_jwk'] if binding['action'] == 'enroll' else public, data['signature'])
            if binding['action'] == 'rotate':
                verify(binding['public_jwk'], data['new_signature'])
            if binding['public_jwk']:
                public = binding['public_jwk']
            completed[cid] = data
        else:
            assert data == completed[cid]
        if fail_after_commit:
            fail_after_commit = False
            raise httpx.ReadTimeout('lost response', request=request)
        return httpx.Response(200, json={'identity_id': 'abc', 'client_id': 'https://identity.example/identity/abc/client.json', 'jwks_uri': 'https://identity.example/identity/abc/jwks.json', 'ask_url': 'https://identity.example/identity/abc/ask.json'})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    path = tmp_path / 'identity.json'
    client = HostedIdentityClient('https://identity.example', path, http=http)
    first = client.enroll(invitation='private', ask=True)
    original_kid = client.signer().key_id
    fail_after_commit = True
    with pytest.raises(IdentityError, match='provider_request_failed'):
        client.rotate()
    restarted = HostedIdentityClient(None, path, http=http)
    assert restarted.status()['pending'] == 'rotate'
    with pytest.raises(IdentityError, match='identity_unavailable'):
        restarted.signer()
    assert restarted.rotate()['user_id'] == first['user_id']
    assert restarted.signer().key_id != original_kid
    assert restarted.retire()['status'] == 'retired'
    assert 'PRIVATE KEY' not in path.read_text()
    assert path.stat().st_mode & 0o077 == 0
    assert 'private' not in path.read_text()


def test_identity_rejects_unbound_challenge(tmp_path):
    def handler(request):
        return httpx.Response(200, json={'challenge_id': '1', 'signing_input': 'attacker-controlled'})
    client = HostedIdentityClient('https://identity.example', tmp_path / 'state', http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(IdentityError, match='invalid_provider_response'):
        client.enroll()
    assert client.status()['pending'] == 'enroll'


@pytest.mark.parametrize('url', ['http://example.com', 'https://example.com/../path', 'https://user@example.com', 'https://example.com?x=1'])
def test_rejects_invalid_provider(url, tmp_path):
    with pytest.raises(ValueError):
        HostedIdentityClient(url, tmp_path / 'state')


def test_expired_uncompleted_challenge_can_be_retried(tmp_path):
    calls = []
    def handler(request):
        calls.append(request.url.path)
        data = json.loads(request.content)
        if request.url.path.endswith('/challenges'):
            binding = {'base_url': 'https://identity.example/prefix', 'challenge_id': '1',
                       'action': 'enroll', 'identity_id': None, 'public_jwk': data['public_jwk'], 'ask': False}
            signing = 'poppy-identity-v1.' + _b64(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode())
            return httpx.Response(200, json={'challenge_id': '1', 'signing_input': signing})
        return httpx.Response(410)
    client = HostedIdentityClient('https://identity.example/prefix', tmp_path / 'state', http=httpx.Client(transport=httpx.MockTransport(handler)))
    for _ in range(2):
        with pytest.raises(IdentityError, match='provider_error_410'):
            client.enroll()
    assert calls.count('/prefix/identity/challenges') == 2
