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


@pytest.mark.parametrize('url', ['http://example.com', 'https://example.com/../path', 'https://user@example.com', 'https://example.com?x=1', 'https://example.com/a b', 'https://example.com/\n'])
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


@pytest.mark.parametrize('response_factory', [
    lambda: httpx.Response(200, content=b'{"pad":"' + b'a' * (1024 * 1024) + b'"}'),
    lambda: httpx.Response(200, content=__import__('gzip').compress(b'{"challenge_id":"1"}'), headers={'content-encoding': 'gzip'}),
    lambda: httpx.Response(200, content=b'{"challenge_id":"1","challenge_id":"2"}'),
    lambda: httpx.Response(200, content=b'{"challenge_id":NaN}'),
])
def test_identity_rejects_oversized_compressed_and_malformed_json_responses(tmp_path, response_factory):
    seen_headers = []
    def handler(request):
        seen_headers.append(request.headers.get('accept-encoding'))
        return response_factory()
    client = HostedIdentityClient('https://identity.example', tmp_path / 'state', http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(IdentityError, match='provider_request_failed'):
        client.enroll()
    assert seen_headers == ['identity']


def test_identity_normalizes_deep_json_and_recursion_error(tmp_path, monkeypatch):
    def deep_handler(request):
        return httpx.Response(200, content=b'{"a":' + b'[' * 50000 + b']' * 50000 + b'}')
    client = HostedIdentityClient('https://identity.example', tmp_path / 'deep', http=httpx.Client(transport=httpx.MockTransport(deep_handler)))
    with pytest.raises(IdentityError, match=r'provider_request_failed|invalid_provider_response'):
        client.enroll()

    def raise_recursion(*args, **kwargs):
        raise RecursionError('maximum recursion depth exceeded')
    monkeypatch.setattr('poppy_agent.json.loads', raise_recursion)
    client2 = HostedIdentityClient('https://identity.example', tmp_path / 'rec', http=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b'{}'))))
    with pytest.raises(IdentityError, match='provider_request_failed'):
        client2.enroll()


def test_identity_rejects_compressed_stream_before_consuming_body(tmp_path):
    consumed = False

    class TrackingStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal consumed
            consumed = True
            yield __import__('gzip').compress(b'{"challenge_id":"1"}')

    def handler(request):
        return httpx.Response(200, headers={'content-encoding': 'gzip'}, stream=TrackingStream())

    client = HostedIdentityClient('https://identity.example', tmp_path / 'state', http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(IdentityError, match='provider_request_failed'):
        client.enroll()
    assert consumed is False


def test_identity_public_post_deadline_bounds_slow_dns(tmp_path, monkeypatch):
    import socket
    import threading
    import time

    dns_started = threading.Event()
    release_dns = threading.Event()
    http_called = False

    def slow_getaddrinfo(host, port, *args, **kwargs):
        dns_started.set()
        release_dns.wait(timeout=3.0)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443))]

    def unexpected_client():
        nonlocal http_called
        http_called = True
        raise AssertionError('should not connect after timeout')

    monkeypatch.setattr(socket, 'getaddrinfo', slow_getaddrinfo)
    monkeypatch.setattr('poppy_agent.identity._POST_TIMEOUT', 0.2)
    monkeypatch.setattr('poppy_agent.identity._safe_client', unexpected_client)

    client = HostedIdentityClient('https://identity.example', tmp_path / 'state')
    started = time.monotonic()
    try:
        with pytest.raises(IdentityError, match='provider_request_failed'):
            client.enroll()
        elapsed = time.monotonic() - started
        assert dns_started.is_set()
        assert elapsed < 0.8
    finally:
        release_dns.set()
    time.sleep(0.05)
    assert http_called is False


def test_identity_default_transport_blocks_private_hosts_and_works_in_running_loop(tmp_path, monkeypatch):
    import asyncio

    from poppy_agent import DiscoveryError

    # Private/loopback literal IP is blocked before any network connection.
    private_client = HostedIdentityClient('https://127.0.0.1', tmp_path / 'private')
    with pytest.raises(IdentityError, match='provider_request_failed'):
        private_client.enroll()

    # Private DNS resolution is blocked via _assert_safe_url.
    async def block_private(url):
        raise DiscoveryError('unsafe_address', 'blocked')
    monkeypatch.setattr('poppy_agent.identity._assert_safe_url', block_private)
    dns_client = HostedIdentityClient('https://private.example', tmp_path / 'dns')
    with pytest.raises(IdentityError, match='provider_request_failed'):
        dns_client.enroll()

    # Public default transport uses _safe_client and works both synchronously and inside a running loop.
    seen = []
    async def allow_public(url):
        seen.append(('checked', url))
    def make_client():
        def handler(request):
            seen.append(('post', str(request.url), request.headers.get('accept-encoding')))
            return httpx.Response(410)
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr('poppy_agent.identity._assert_safe_url', allow_public)
    monkeypatch.setattr('poppy_agent.identity._safe_client', make_client)

    sync_client = HostedIdentityClient('https://identity.example', tmp_path / 'sync')
    with pytest.raises(IdentityError, match='provider_error_410'):
        sync_client.enroll()

    async def inside_loop():
        loop_client = HostedIdentityClient('https://identity.example', tmp_path / 'async')
        with pytest.raises(IdentityError, match='provider_error_410'):
            loop_client.enroll()
    asyncio.run(inside_loop())

    assert seen == [
        ('checked', 'https://identity.example/identity/challenges'),
        ('post', 'https://identity.example/identity/challenges', 'identity'),
        ('checked', 'https://identity.example/identity/challenges'),
        ('post', 'https://identity.example/identity/challenges', 'identity'),
    ]
