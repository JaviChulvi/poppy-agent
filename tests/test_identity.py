import base64
import json
import os
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from cryptography.hazmat.primitives.serialization import load_pem_private_key

import poppy_agent.identity as identity_module
from poppy_agent.conversation import Signer
from poppy_agent.identity import (
    HostedIdentityClient,
    IdentityError,
    _b64,
    create_static_identity,
    read_private_key_bytes,
)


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


def test_create_static_identity_es256_ps384_and_umask(tmp_path: Path):
    old_umask = os.umask(0o077)
    try:
        key_dir = tmp_path / "private-state"
        pub_dir = tmp_path / "public-es256"
        result = create_static_identity(
            "https://agent.example/poppy/client.json",
            key_path=key_dir / "identity.pem",
            public_dir=pub_dir,
        )
    finally:
        os.umask(old_umask)

    assert result["algorithm"] == "ES256"
    assert result["jwks_uri"] == "https://agent.example/poppy/jwks.json"
    assert (key_dir.stat().st_mode & 0o777) == 0o700
    assert ((key_dir / "identity.pem").stat().st_mode & 0o777) == 0o600
    # Explicit fchmod guarantees readable 0644 public JSON even under umask 0077
    assert ((pub_dir / "client.json").stat().st_mode & 0o777) == 0o644
    assert ((pub_dir / "jwks.json").stat().st_mode & 0o777) == 0o644

    client_doc = json.loads((pub_dir / "client.json").read_text(encoding="utf-8"))
    jwks_doc = json.loads((pub_dir / "jwks.json").read_text(encoding="utf-8"))
    assert client_doc["client_id"] == "https://agent.example/poppy/client.json"
    assert client_doc["jwks_uri"] == "https://agent.example/poppy/jwks.json"
    assert client_doc["token_endpoint_auth_method"] == "private_key_jwt"
    assert client_doc["redirect_uris"] == ["http://127.0.0.1/callback"]
    assert len(jwks_doc["keys"]) == 1
    jwk = jwks_doc["keys"][0]
    assert jwk["kty"] == "EC" and jwk["crv"] == "P-256" and jwk["alg"] == "ES256"
    assert jwk["kid"] == result["key_id"]
    assert "d" not in jwk

    # Key loads via read_private_key_bytes and signs with Signer
    loaded = load_pem_private_key(read_private_key_bytes(key_dir / "identity.pem"), password=None)
    assert isinstance(loaded, ec.EllipticCurvePrivateKey)
    delegation = Signer(loaded, result["key_id"]).delegate(result["client_id"])
    assert delegation.token.count(".") == 2

    # PS384 RSA support + explicit same-domain jwks_uri + explicit key_id + custom redirects
    rsa_pub = tmp_path / "public-rsa"
    rsa_res = create_static_identity(
        "https://agent.example/id",
        jwks_uri="https://agent.example/keys.json",
        key_path=key_dir / "rsa.pem",
        public_dir=rsa_pub,
        key_id="-rsa-key-1",
        algorithm="PS384",
        redirect_uris=("https://agent.example/cb", "http://[::1]/callback"),
    )
    assert rsa_res["algorithm"] == "PS384"
    assert rsa_res["key_id"] == "-rsa-key-1"
    rsa_jwk = json.loads((rsa_pub / "jwks.json").read_text(encoding="utf-8"))["keys"][0]
    assert rsa_jwk["kty"] == "RSA" and rsa_jwk["alg"] == "PS384" and rsa_jwk["kid"] == "-rsa-key-1"
    assert "d" not in rsa_jwk


def test_create_static_identity_safety_symlinks_and_rollback(monkeypatch, tmp_path: Path):
    key_dir = tmp_path / "priv"
    pub_dir = tmp_path / "pub"
    first = create_static_identity(
        "https://agent.example/client.json",
        key_path=key_dir / "id.pem",
        public_dir=pub_dir,
    )
    orig_pem = (key_dir / "id.pem").read_bytes()
    orig_jwks = (pub_dir / "jwks.json").read_bytes()
    orig_client = (pub_dir / "client.json").read_bytes()

    # Refuses overwrite without force=True and leaves files untouched
    with pytest.raises(FileExistsError):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "id.pem",
            public_dir=pub_dir,
        )
    assert (key_dir / "id.pem").read_bytes() == orig_pem

    # Forced replacement rollback: if installing the 3rd file fails, existing identity is restored intact
    real_replace = os.replace
    replace_calls = 0

    def failing_replace(src, dst, **kwargs):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 3:
            raise OSError("simulated disk full during client.json replace")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(identity_module.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated disk full"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "id.pem",
            public_dir=pub_dir,
            force=True,
        )
    monkeypatch.setattr(identity_module.os, "replace", real_replace)
    assert (key_dir / "id.pem").read_bytes() == orig_pem
    assert (pub_dir / "jwks.json").read_bytes() == orig_jwks
    assert (pub_dir / "client.json").read_bytes() == orig_client
    assert not [p for p in key_dir.iterdir() if p.name.startswith(".")]
    assert not [p for p in pub_dir.iterdir() if p.name.startswith(".")]

    # Rollback failure itself is reported (not silently suppressed) and preserves the backup file
    rb_calls = 0

    def failing_install_and_restore(src, dst, **kwargs):
        nonlocal rb_calls
        rb_calls += 1
        if rb_calls == 2:
            raise OSError("install boom")
        if rb_calls == 3:
            raise OSError("restore boom")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(identity_module.os, "replace", failing_install_and_restore)
    with pytest.raises(OSError, match=r"rollback errors:.*preserved backups:"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "id.pem",
            public_dir=pub_dir,
            force=True,
        )
    monkeypatch.setattr(identity_module.os, "replace", real_replace)
    preserved = [p for p in key_dir.iterdir() if p.name.startswith(".poppy-bak-")]
    assert len(preserved) == 1
    assert preserved[0].read_bytes() == orig_pem
    preserved[0].unlink()
    (key_dir / "id.pem").write_bytes(orig_pem)
    (key_dir / "id.pem").chmod(0o600)

    # Non-force rollback: if os.link fails mid-way, zero files or temps remain
    fresh_key_dir = tmp_path / "fresh_priv"
    fresh_pub_dir = tmp_path / "fresh_pub"
    real_link = os.link
    link_calls = 0

    def failing_link(src, dst, **kwargs):
        nonlocal link_calls
        assert kwargs.get("follow_symlinks") is False
        link_calls += 1
        if link_calls == 2:
            raise OSError("simulated link failure")
        return real_link(src, dst, **kwargs)

    monkeypatch.setattr(identity_module.os, "link", failing_link)
    with pytest.raises(OSError, match="simulated link failure"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=fresh_key_dir / "id.pem",
            public_dir=fresh_pub_dir,
        )
    monkeypatch.setattr(identity_module.os, "link", real_link)
    assert list(fresh_key_dir.iterdir()) == []
    assert list(fresh_pub_dir.iterdir()) == []

    # Normal force=True replaces cleanly with a fresh key and leaves no temps/backups
    second = create_static_identity(
        "https://agent.example/client.json",
        key_path=key_dir / "id.pem",
        public_dir=pub_dir,
        force=True,
    )
    assert second["key_id"] != first["key_id"]
    assert ((key_dir / "id.pem").stat().st_mode & 0o777) == 0o600
    assert not [p for p in key_dir.iterdir() if p.name.startswith(".")]
    assert not [p for p in pub_dir.iterdir() if p.name.startswith(".")]

    # Refuses key inside public_dir or a subdirectory of public_dir (inode check)
    with pytest.raises(ValueError, match="must not be inside public_dir"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=pub_dir / "nested" / "id.pem",
            public_dir=pub_dir,
            force=True,
        )

    # Refuses intermediate symlink unconditionally via descriptor walk (even as root)
    real_sub = tmp_path / "real_sub"
    real_sub.mkdir(mode=0o700)
    real_sub.chmod(0o700)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_sub)
    with pytest.raises(ValueError, match="symlink"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=sym_parent / "sub" / "id.pem",
            public_dir=tmp_path / "pub_sym",
        )
    # read_private_key_bytes also rejects intermediate symlinks
    nested_real = real_sub / "deep"
    nested_real.mkdir(mode=0o700)
    nested_real.chmod(0o700)
    (nested_real / "k.pem").write_bytes(orig_pem)
    (nested_real / "k.pem").chmod(0o600)
    with pytest.raises(OSError):
        read_private_key_bytes(sym_parent / "deep" / "k.pem")

    # Post-install backup cleanup failure preserves the installed identity and reports cleanup_warnings
    real_unlink = os.unlink

    def fail_backup_unlink(path, **kwargs):
        if isinstance(path, str) and path.startswith(".poppy-bak-"):
            raise OSError("simulated backup unlink permission error")
        return real_unlink(path, **kwargs)

    monkeypatch.setattr(identity_module.os, "unlink", fail_backup_unlink)
    cleanup_res = create_static_identity(
        "https://agent.example/client.json",
        key_path=key_dir / "id.pem",
        public_dir=pub_dir,
        force=True,
    )
    monkeypatch.setattr(identity_module.os, "unlink", real_unlink)
    assert cleanup_res.get("cleanup_warnings")
    assert any(".poppy-bak-" in w for w in cleanup_res["cleanup_warnings"])
    assert json.loads((pub_dir / "jwks.json").read_text(encoding="utf-8"))["keys"][0]["kid"] == cleanup_res["key_id"]
    for leftover in list(key_dir.glob(".poppy-bak-*")) + list(pub_dir.glob(".poppy-bak-*")):
        leftover.unlink()

    # Rejects raw '..' path components and empty public_dir/key_path before normalization
    with pytest.raises(ValueError, match="invalid"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "sub" / ".." / "id.pem",
            public_dir=tmp_path / "pub_dotdot",
        )
    with pytest.raises(ValueError, match="public_dir path is invalid"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "empty_pub.pem",
            public_dir="",
        )
    with pytest.raises(ValueError, match="Private key path is invalid"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path="",
            public_dir=tmp_path / "pub_empty_key",
        )
    with pytest.raises(ValueError, match="sequence of directory paths"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "bad_pdirs.pem",
            public_dir=tmp_path / "pub_bad_pdirs",
            private_dirs="db",
        )

    # Refuses pre-existing group/world-accessible parent directory (e.g. 0755)
    loose_dir = tmp_path / "loose"
    loose_dir.mkdir(mode=0o755)
    loose_dir.chmod(0o755)
    with pytest.raises(ValueError, match="group or other permissions"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=loose_dir / "id.pem",
            public_dir=tmp_path / "pub2",
        )

    # Refuses symlink target even with force=True
    sym_dir = tmp_path / "sympriv"
    sym_dir.mkdir(mode=0o700)
    sym_dir.chmod(0o700)
    target = tmp_path / "decoy.pem"
    target.write_text("decoy", encoding="utf-8")
    (sym_dir / "id.pem").symlink_to(target)
    with pytest.raises(ValueError, match="non-regular"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=sym_dir / "id.pem",
            public_dir=tmp_path / "pub3",
            force=True,
        )

    # Validation: cross-domain JWKS, normalized-identical URLs, empty delimiters, backslashes, nonprintable name, redirects
    with pytest.raises(ValueError, match="same domain"):
        create_static_identity(
            "https://agent.example/client.json",
            jwks_uri="https://other.example/jwks.json",
            key_path=key_dir / "k1.pem",
            public_dir=tmp_path / "pub4",
        )
    with pytest.raises(ValueError, match="differ from client_id"):
        create_static_identity(
            "https://agent.example/client.json",
            jwks_uri="https://AGENT.example:443/client.json",
            key_path=key_dir / "k1b.pem",
            public_dir=tmp_path / "pub4b",
        )
    for bad_url in (
        "https://agent.example/client.json?",
        "https://agent.example/client.json#",
        "https://agent.example/a\\client.json",
        "https://agent.example/metadata/../client.json",
    ):
        with pytest.raises(ValueError, match=r"HTTPS URL|dot path"):
            create_static_identity(
                bad_url,
                jwks_uri="https://agent.example/jwks.json",
                key_path=key_dir / "k2.pem",
                public_dir=tmp_path / "pub5",
            )
    with pytest.raises(ValueError, match="printable"):
        create_static_identity(
            "https://agent.example/client.json",
            client_name="Agent \u202e evil",
            key_path=key_dir / "k3.pem",
            public_dir=tmp_path / "pub6",
        )
    for bad_redirect in (
        "https://other.example/cb",
        "https://agent.example./cb",
        "http://127.0.0.1/cb?state=abc",
        "http://127.0.0.1/cb#",
        "http://127.0.0.1/cb\\x",
        "http://example.com/cb",
    ):
        with pytest.raises(ValueError):
            create_static_identity(
                "https://agent.example/client.json",
                key_path=key_dir / "k4.pem",
                public_dir=tmp_path / "pub7",
                redirect_uris=(bad_redirect,),
            )


def test_pairwise_user_store_stability_isolation_and_permissions(tmp_path: Path):
    import asyncio

    store = identity_module.PairwiseUserStore(tmp_path / "state" / "pairwise.sqlite3")
    store.ensure_private()
    sub_a1 = store.get_or_create("alice", "https://a.example")
    sub_a2 = asyncio.run(store.get_or_create_async("alice", "https://a.example"))
    sub_b = asyncio.run(store.resolver("alice")("https://b.example"))
    assert sub_a1 == sub_a2 and sub_a1 != sub_b
    store.path.chmod(0o644)
    with pytest.raises(ValueError, match="not private"):
        store.ensure_private()


def test_pairwise_store_direct_enforces_private_file_and_pre_extend_body_bound(tmp_path):
    import poppy_agent

    # Direct get_or_create must enforce private directory/file permissions and reject symlinks
    store_dir = tmp_path / "pw_private"
    store_dir.mkdir(mode=0o700)
    target = store_dir / "real.sqlite"
    target.write_bytes(b"")
    target.chmod(0o600)
    link = store_dir / "link.sqlite"
    link.symlink_to(target)
    with pytest.raises((OSError, ValueError)):
        identity_module.PairwiseUserStore(link).get_or_create("u1", "https://issuer.example")

    world_file = store_dir / "world.sqlite"
    world_file.write_bytes(b"")
    world_file.chmod(0o644)
    with pytest.raises(ValueError, match="not private"):
        identity_module.PairwiseUserStore(world_file).get_or_create("u1", "https://issuer.example")

    ok_path = store_dir / "ok.sqlite"
    sub = identity_module.PairwiseUserStore(ok_path).get_or_create("u1", "https://issuer.example")
    assert sub and (os.stat(ok_path).st_mode & 0o777) == 0o600

    # _read_identity_body_sync checks length BEFORE calling bytearray.extend(chunk)
    class _ForbiddenCopyChunk:
        def __len__(self): return 100
        def __iter__(self): raise AssertionError("extended buffer before checking max_bytes")

    class _FakeSyncResp:
        headers = {"content-encoding": "identity"}
        def iter_bytes(self):
            yield b"a" * 50
            yield _ForbiddenCopyChunk()

    with pytest.raises(ValueError, match="too large"):
        poppy_agent._read_identity_body_sync(_FakeSyncResp(), 64, ValueError("enc"), ValueError("too large"))
