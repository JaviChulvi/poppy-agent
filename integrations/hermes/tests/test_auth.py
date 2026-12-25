import asyncio
import os
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_hermes import auth

from poppy_agent.oauth import OAuthError, Tokens


@pytest.mark.parametrize('action', ['sign-in', 'direct-sign-in'])
def test_replace_preserves_new_grant_and_retries_cleanup(monkeypatch, tmp_path, capsys, action):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    root, path = auth._state('example.com')
    old = Tokens('old-access', 'Bearer', 'old-secret', frozenset({'old', 'keep'}), None,
                 issuer='issuer', client_id='client', user_id='pairwise')
    before = auth._pack(old, 'example.com')
    before['grant_instance'] = 'old-grant'
    auth._write(root, path, before)
    calls = []
    class Flow:
        def __init__(self, company, client_id, *args, **kwargs):
            self.company, self.client_id, self.poll_after = company, client_id, 0
        async def start(self, scopes):
            assert scopes == ['keep', 'new']
            return {'organization': 'Example', 'domain': 'example.com', 'verification_uri': 'https://example.com', 'user_code': 'CODE'}
        async def poll(self):
            return Tokens('new-access', 'Bearer', 'new-secret', frozenset({'keep'}), None, issuer='issuer', client_id='client')
        async def revoke(self, tokens):
            calls.append(tokens.refresh_token)
            assert auth._read(path)['refresh_token'] == 'new-secret'
            tokens.refresh_status = 'unknown'
            if len(calls) == 1: raise OAuthError('network_error')
            tokens.refresh_status = 'revoked'
        async def aclose(self): pass
    async def direct(*args, **kwargs):
        return Tokens('new-access', 'Bearer', 'new-secret', frozenset({'keep'}), None, issuer='issuer', client_id='client'), 1
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, '_direct_sign_in', direct)
    monkeypatch.setattr('builtins.input', lambda _: 'SAME ACCOUNT')
    with pytest.raises(auth._CleanupFailed):
        asyncio.run(auth.run(action, 'example.com', ['keep', 'new'], port=1234, replace=True))
    saved = auth._read(path)
    assert saved['grant_instance'] and saved['grant_instance'] != 'old-grant'
    assert saved['grant_scopes'] == ['keep'] and saved['cleanup_pending']['refresh_status'] == 'unknown'
    assert saved['cleanup_pending']['refresh_token'] == 'old-secret'
    with pytest.raises(ValueError):
        asyncio.run(auth.run(action, 'example.com', ['keep'], port=1234, replace=True))
    asyncio.run(auth.run('cleanup', 'example.com', []))
    assert 'cleanup_pending' not in auth._read(path) and calls == ['old-secret', 'old-secret']
    output = capsys.readouterr().out
    assert 'Scopes not requested: old' in output and 'Granted scopes: keep' in output
    assert 'Replacement is saved locally' in output and 'old-secret' not in output and 'new-secret' not in output


def test_cleanup_never_revokes_current_token_after_rotation(monkeypatch, tmp_path):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Flow:
        def __init__(self, company, client_id, *a, **kw): self.company, self.client_id = company, client_id
        async def revoke(self, token): pytest.fail('must never revoke the active refresh token')
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    token = Tokens('access', 'Bearer', 'same', frozenset({'read'}), None, issuer='issuer', client_id='client', user_id='pairwise')
    saved = auth._pack(token, 'example.com')
    saved['cleanup_pending'] = auth._pack(token, 'example.com')
    auth._write(root, path, saved)
    asyncio.run(auth.run('cleanup', 'example.com', []))
    assert 'cleanup_pending' not in auth._read(path)


def test_replacement_with_same_refresh_token_never_revokes(monkeypatch, tmp_path):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr('builtins.input', lambda _: 'SAME ACCOUNT')
    class Flow:
        def __init__(self, *a, **kw): pass
        async def revoke(self, token): pytest.fail('identical token must not be revoked')
        async def aclose(self): pass
    async def direct(*a, **kw):
        return Tokens('new', 'Bearer', 'same', frozenset({'new'}), None, issuer='issuer', client_id='client'), 1
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, '_direct_sign_in', direct)
    root, path = auth._state('example.com')
    token = Tokens('old', 'Bearer', 'same', frozenset({'old'}), None, issuer='issuer', client_id='client', user_id='pairwise')
    auth._write(root, path, auth._pack(token, 'example.com'))
    asyncio.run(auth.run('direct-sign-in', 'example.com', ['new'], port=1234, replace=True))
    assert auth._read(path)['grant_scopes'] == ['new'] and 'cleanup_pending' not in auth._read(path)


@pytest.mark.parametrize('grouped', [False, True])
def test_disconnect_attempts_active_after_old_cleanup_fails(monkeypatch, tmp_path, grouped):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain): return SimpleNamespace(identifier='https://issuer.example', issuer_metadata={
        'issuer': 'https://issuer.example', 'revocation_endpoint': 'https://issuer.example/revoke'})
    async def safe(url, *, authorize_url=None):
        if authorize_url is not None and not authorize_url(url):
            raise auth.DiscoveryError('url_not_authorized', 'denied')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr(auth, 'validate_public_https_url', safe)
    calls = []
    class Flow:
        def __init__(self, company, client_id, *a, **kw): self.company, self.client_id = company, client_id
        async def revoke(self, token):
            calls.append(token.refresh_token)
            if token.refresh_token == 'old':
                token.refresh_status = 'unknown'
                raise OAuthError('network_error')
            token.refresh_status = 'revoked'
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    def pack(value):
        return auth._pack(Tokens('access', 'Bearer', value, frozenset({'read'}), None,
                                 issuer='https://issuer.example', client_id='client', user_id='pairwise'), 'example.com')
    data = pack('active')
    data['cleanup_pending'] = pack('old')
    auth._write(root, path, data)
    if grouped:
        _, other = auth._state('other.example')
        data2 = pack('other')
        data2['domain'] = 'other.example'
        auth._write(root, other, data2)
    with pytest.raises(ValueError):
        asyncio.run(auth.run('disconnect', 'example.com', [], same_account=['other.example'] if grouped else ()))
    saved = auth._read(path)
    assert saved['refresh_status'] == 'revoked' and saved['cleanup_pending']['refresh_token'] == 'old'
    assert calls[:2] == ['old', 'active']
    assert ('other' in calls) == grouped


def test_replace_decline_does_not_change_existing_credential(monkeypatch, tmp_path):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr('builtins.input', lambda _: 'NO')
    root, path = auth._state('example.com')
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None, issuer='issuer', client_id='client', user_id='pairwise')
    before = auth._pack(token, 'example.com')
    auth._write(root, path, before)
    asyncio.run(auth.run('sign-in', 'example.com', ['new'], replace=True))
    assert auth._read(path) == before


def test_refresh_preserves_pending_cleanup_on_success_and_failure(monkeypatch, tmp_path):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Flow:
        fail = False
        def __init__(self, *a, **kw): pass
        async def refresh(self, token):
            if self.fail:
                raise OAuthError('invalid_grant')
            return Tokens('new', 'Bearer', 'rotated', token.scopes, None, issuer='issuer', client_id='client', user_id='pairwise')
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    token = Tokens('access', 'Bearer', 'current', frozenset({'read'}), None, issuer='issuer', client_id='client', user_id='pairwise')
    before = auth._pack(token, 'example.com')
    before['grant_instance'] = 'existing-grant'
    before['cleanup_pending'] = auth._pack(token, 'example.com')
    before['cleanup_pending']['refresh_token'] = 'old'
    auth._write(root, path, before)
    asyncio.run(auth.run('refresh', 'example.com', []))
    assert auth._read(path)['cleanup_pending'] == before['cleanup_pending']
    assert auth._read(path)['grant_instance'] == 'existing-grant'
    Flow.fail = True
    with pytest.raises(OAuthError): asyncio.run(auth.run('refresh', 'example.com', []))
    saved = auth._read(path)
    assert saved['refresh_token'] == 'rotated' and saved['cleanup_pending'] == before['cleanup_pending']
    assert saved['grant_instance'] == 'existing-grant'




def test_selected_disconnect_preflight_partial_failure_and_retry(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'local-user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise-user'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, lambda url: True))
    async def discover(domain):
        return SimpleNamespace(identifier='https://issuer.example', issuer_metadata={
            'issuer': 'https://issuer.example', 'revocation_endpoint': 'https://issuer.example/revoke'})
    async def safe(url, *, authorize_url=None):
        if authorize_url is not None and not authorize_url(url):
            raise auth.DiscoveryError('url_not_authorized', 'denied')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr(auth, 'validate_public_https_url', safe)
    calls = []
    class Flow:
        def __init__(self, *args, **kwargs): pass
        async def revoke(self, token):
            calls.append(token.refresh_token)
            if token.refresh_token == 'secret-b' and calls.count('secret-b') == 1:
                token.refresh_status = 'unknown'
                raise OAuthError('network_error')
            token.refresh_status = 'revoked'
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    for domain, secret in [('a.example', 'secret-a'), ('b.example', 'secret-b')]:
        root, path = auth._state(domain)
        token = Tokens('access-secret', 'Bearer', secret, frozenset({'read'}), None,
                       issuer='https://issuer.example', client_id='client', user_id='pairwise-user')
        auth._write(root, path, auth._pack(token, domain))
    with pytest.raises(ValueError):
        asyncio.run(auth.run('disconnect', 'A.EXAMPLE.', [], same_account=['b.example', 'a.example']))
    assert calls == ['secret-a', 'secret-b']
    assert auth._read(auth._state('a.example')[1]) == {'refresh_status': 'revoked', 'issuer': 'https://issuer.example'}
    assert auth._read(auth._state('b.example')[1])['refresh_status'] == 'unknown'
    asyncio.run(auth.run('disconnect', 'a.example', [], same_account=['b.example']))
    assert calls == ['secret-a', 'secret-b', 'secret-b']
    assert auth._read(auth._state('b.example')[1]) == {'refresh_status': 'revoked', 'issuer': 'https://issuer.example'}
    output = capsys.readouterr().out
    assert 'already revoked locally' in output and 'secret' not in output


@pytest.mark.parametrize('mismatch', ['issuer', 'client_id', 'user_id', 'domain', 'missing'])
def test_selected_disconnect_rejects_mismatch_before_revocation(monkeypatch, tmp_path, mismatch):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain):
        return SimpleNamespace(identifier='https://issuer.example', issuer_metadata={
            'issuer': 'https://issuer.example', 'revocation_endpoint': 'https://issuer.example/revoke'})
    async def safe(url, *, authorize_url=None):
        if authorize_url is not None and not authorize_url(url):
            raise auth.DiscoveryError('url_not_authorized', 'denied')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr(auth, 'validate_public_https_url', safe)
    class Flow:
        def __init__(self, *args, **kwargs): pass
        async def revoke(self, token): pytest.fail('must validate every grant before revoking')
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    for domain in ('a.example', 'b.example'):
        root, path = auth._state(domain)
        token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                       issuer='https://issuer.example', client_id='client', user_id='pairwise')
        data = auth._pack(token, domain)
        if domain == 'b.example':
            if mismatch == 'missing': continue
            data[mismatch] = 'different'
        auth._write(root, path, data)
    with pytest.raises(ValueError):
        asyncio.run(auth.run('disconnect', 'a.example', [], same_account=['b.example']))
    assert auth._read(auth._state('a.example')[1])['refresh_status'] == 'ready'


@pytest.mark.parametrize('problem', ['issuer', 'endpoint', 'authority', 'revoked_anchor_issuer'])
def test_selected_disconnect_verifies_every_issuer_and_destination(monkeypatch, tmp_path, problem):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(issuer): return 'pairwise'
    def identity(domain, **kwargs):
        return 'client', None, pairwise, lambda url: not (problem == 'authority' and domain == 'b.example')
    monkeypatch.setattr(auth, '_identity', identity)
    async def discover(domain):
        issuer = 'https://other.example' if domain == 'b.example' and problem == 'issuer' else 'https://issuer.example'
        endpoint = 'https://evil.example/revoke' if domain == 'b.example' and problem == 'endpoint' else 'https://issuer.example/revoke'
        return SimpleNamespace(identifier=issuer, issuer_metadata={'issuer': issuer, 'revocation_endpoint': endpoint})
    async def safe(url, *, authorize_url=None):
        if authorize_url is not None and not authorize_url(url):
            raise auth.DiscoveryError('url_not_authorized', 'denied')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr(auth, 'validate_public_https_url', safe)
    class Flow:
        def __init__(self, *args, **kwargs): pytest.fail('preflight must reject before creating a revocation flow')
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    for domain in ('a.example', 'b.example'):
        root, path = auth._state(domain)
        token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None,
                       issuer='https://issuer.example', client_id='client', user_id='pairwise')
        data = auth._pack(token, domain)
        if problem == 'revoked_anchor_issuer' and domain == 'a.example':
            data = {'refresh_status': 'revoked', 'issuer': 'https://other.example'}
        auth._write(root, path, data)
    with pytest.raises((ValueError, auth.DiscoveryError)):
        asyncio.run(auth.run('disconnect', 'a.example', [], same_account=['b.example']))
    assert auth._read(auth._state('b.example')[1])['refresh_status'] == 'ready'


@pytest.mark.parametrize('variable', ['POPPY_USER_ID', 'POPPY_CLIENT_ID'])
def test_selected_disconnect_never_reads_other_user_or_client(monkeypatch, tmp_path, variable):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    root, other_path = auth._state('b.example')
    auth._write(root, other_path, {'refresh_status': 'ready', 'refresh_token': 'secret'})
    monkeypatch.setenv(variable, 'different')
    async def pairwise(issuer): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain):
        return SimpleNamespace(identifier='https://issuer.example', issuer_metadata={
            'issuer': 'https://issuer.example', 'revocation_endpoint': 'https://issuer.example/revoke'})
    async def safe(url, *, authorize_url=None):
        if authorize_url is not None and not authorize_url(url):
            raise auth.DiscoveryError('url_not_authorized', 'denied')
    monkeypatch.setattr(auth, 'discover_async', discover)
    monkeypatch.setattr(auth, 'validate_public_https_url', safe)
    with pytest.raises(ValueError):
        asyncio.run(auth.run('disconnect', 'a.example', [], same_account=['b.example']))
    assert auth._read(other_path)['refresh_token'] == 'secret'


def test_operator_flow_and_persistent_ownership(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'local-user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://agent.example/client')
    async def pairwise(issuer): return 'pairwise-user'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('https://agent.example/client', None, pairwise, None))
    async def discover(domain):
        return SimpleNamespace(identifier='https://issuer.example')
    monkeypatch.setattr(auth, 'discover_async', discover)
    calls = []
    class Flow:
        def __init__(self, *args, **kwargs): self.poll_after = 0
        async def start(self, scopes):
            calls.append(('scopes', scopes))
            return {'organization': 'Example', 'domain': 'example.com', 'verification_uri': 'https://issuer.example/verify', 'user_code': 'USER-CODE'}
        async def poll(self):
            return Tokens('ACCESS-SECRET', 'DPoP', 'REFRESH-SECRET', frozenset({'read'}), ec.generate_private_key(ec.SECP256R1()), issuer='https://issuer.example', client_id='https://agent.example/client')
        async def refresh(self, old):
            calls.append(('refresh', old.refresh_status))
            old.refresh_status = 'replaced'
            return Tokens('NEW-ACCESS', 'DPoP', 'NEW-REFRESH', old.scopes, old.dpop_key, issuer=old.issuer, client_id=old.client_id)
        async def revoke(self, tokens):
            calls.append(('revoke', tokens.refresh_status))
            tokens.refresh_status = 'revoked'
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    asyncio.run(auth.run('sign-in', 'example.com', ['read']))
    output = capsys.readouterr().out
    assert 'USER-CODE' in output and 'ACCESS-SECRET' not in output and 'REFRESH-SECRET' not in output
    _, path = auth._state('example.com')
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError): asyncio.run(auth.run('sign-in', 'example.com', ['read']))
    asyncio.run(auth.run('refresh', 'example.com', []))
    assert auth._read(path)['refresh_token'] == 'NEW-REFRESH'
    asyncio.run(auth.run('disconnect', 'example.com', []))
    assert auth._read(path)['refresh_status'] == 'revoked'
    assert auth._read(path)['issuer'] == 'https://issuer.example'
    output = capsys.readouterr().out
    assert 'example.com: revocation accepted for this credential' in output
    assert 'account-wide revocation is not confirmed' in output and 'NEW-REFRESH' not in output
    asyncio.run(auth.run('sign-in', 'example.com', ['read']))
    assert calls[:3] == [('scopes', ['read']), ('refresh', 'ready'), ('revoke', 'ready')]
    monkeypatch.setenv('POPPY_USER_ID', 'another')
    assert auth._read(auth._state('example.com')[1]) is None


def test_refresh_crash_marks_unknown(monkeypatch, tmp_path):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Flow:
        def __init__(self, *args, **kwargs): pass
        async def refresh(self, tokens):
            tokens.refresh_status = 'unknown'
            raise OAuthError('refresh_outcome_unknown')
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None, issuer='issuer', client_id='client')
    auth._write(root, path, auth._pack(token, 'example.com'))
    with pytest.raises(OAuthError): asyncio.run(auth.run('refresh', 'example.com', []))
    assert auth._read(path)['refresh_status'] == 'unknown'


def test_untrusted_terminal_text_is_single_line_and_escaped():
    value = 'Shop\x1b]0;spoof\x07\nsecret\r\u2028' + 'x' * 501
    rendered = auth._display(value)
    assert '\x1b' not in rendered and '\n' not in rendered and '\r' not in rendered and '\u2028' not in rendered
    assert r'\u001b' in rendered and rendered.endswith('...')


def test_forget_requires_confirmation_and_never_discovers(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    root, path = auth._state('example.com')
    auth._write(root, path, {'refresh_status': 'unknown', 'issuer': 'old', 'refresh_token': 'secret'})
    async def never(_): pytest.fail('forget must not contact the issuer')
    monkeypatch.setattr(auth, 'discover_async', never)
    monkeypatch.setattr('builtins.input', lambda _: 'no')
    asyncio.run(auth.run('forget', 'example.com', []))
    assert path.exists()
    monkeypatch.setattr('builtins.input', lambda _: 'FORGET')
    asyncio.run(auth.run('forget', 'example.com', []))
    assert not path.exists()
    assert 'remote revocation was not confirmed' in capsys.readouterr().out


@pytest.mark.parametrize('required_scopes', [['sites:read'], []])
def test_read_requires_operator_consent_and_refreshes_legacy_token(monkeypatch, tmp_path, capsys, required_scopes):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer', organization={'name': 'Example', 'domain': 'example.com'})
    monkeypatch.setattr(auth, 'discover_async', discover)
    seen = []
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, token, *, scopes, resource):
            seen.append(('refresh', scopes, resource))
            token.refresh_status = 'replaced'
            return Tokens('new-secret', 'Bearer', 'rotated-secret', frozenset(scopes or token.grant_scopes), None,
                          expires_in=60, grant_scopes=token.grant_scopes, issuer='issuer', client_id='client', resource=resource, user_id=token.user_id)
        async def aclose(self): pass
    class Session:
        def __init__(self, *a, **kw): self.company = SimpleNamespace(identifier='issuer'); self.user_id = 'pairwise-user'
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {'excluded_tasks': []}
    class API:
        @classmethod
        async def load(cls, *a, **kw): return cls()
        def account_operations(self): return [{'operation_id': 'activity', 'scope_options': [required_scopes]}]
        async def resource_for(self, *a, **kw): return 'https://api.example/service'
        async def signed_in_get(self, operation, token, parameters, *, authorize_account, **kw):
            seen.append(('read', operation, parameters, token.resource))
            assert authorize_account('https://api.example/service/activity')
            return SimpleNamespace(status_code=200, data={'opened': True})
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    monkeypatch.setattr(auth, 'ReadOnlyAPI', API)
    root, path = auth._state('example.com')
    token = Tokens('old', 'Bearer', 'old-r', frozenset({'sites:read'}), None, expires_in=1, issuer='issuer', client_id='client')
    legacy = auth._pack(token, 'example.com')
    legacy.pop('access_expires_at')
    legacy.pop('resource')
    legacy['cleanup_pending'] = {'refresh_token': 'pending-secret'}
    auth._write(root, path, legacy)
    answers = iter(['{"id":"page"}', 'READ', 'SEND'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    asyncio.run(auth.run('read', 'example.com', [], operation='activity'))
    saved = auth._read(path)
    assert saved['refresh_token'] == 'rotated-secret' and saved['resource'] == 'https://api.example/service'
    assert saved['cleanup_pending'] == {'refresh_token': 'pending-secret'}
    assert saved['access_expires_at'] is not None and saved['user_id'] == 'pairwise-user'
    assert seen == [('refresh', required_scopes or None, 'https://api.example/service'), ('read', 'activity', {'id': 'page'}, 'https://api.example/service')]
    output = capsys.readouterr().out
    assert 'new-secret' not in output and 'rotated-secret' not in output and 'sites:read' in output


def test_read_cancellation_does_not_refresh_or_send(monkeypatch, tmp_path):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer', organization={'name': 'Example', 'domain': 'example.com'})
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, *a, **kw): pytest.fail('no refresh without consent')
        async def aclose(self): pass
    class Session:
        def __init__(self, *a, **kw): self.company = SimpleNamespace(identifier='issuer'); self.user_id = 'pairwise-user'
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {'excluded_tasks': []}
    class API:
        @classmethod
        async def load(cls, *a, **kw): return cls()
        def account_operations(self): return [{'operation_id': 'activity', 'scope_options': [['read']]}]
        async def resource_for(self, *a, **kw): return None
        async def signed_in_get(self, *a, **kw): pytest.fail('no request without consent')
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    monkeypatch.setattr(auth, 'ReadOnlyAPI', API)
    root, path = auth._state('example.com')
    token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None, issuer='issuer', client_id='client')
    before = auth._pack(token, 'example.com')
    auth._write(root, path, before)
    answers = iter(['{}', 'NO'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    asyncio.run(auth.run('read', 'example.com', [], operation='activity'))
    assert auth._read(path) == before


def test_read_missing_scope_guides_replacement_without_refresh(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer')
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Flow:
        def __init__(self, *args, **kwargs): pass
        async def refresh(self, *a, **kw): pytest.fail('no refresh')
        async def aclose(self): pass
    class Session:
        def __init__(self, *a, **kw): self.company = SimpleNamespace(identifier='issuer')
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {'feedback': {'endpoint': 'https://example.com/feedback'}}
    class API:
        @classmethod
        async def load(cls, *a, **kw): return cls()
        def account_operations(self): return [{'operation_id': 'activity', 'scope_options': [['pages:read']]}]
        async def signed_in_get(self, *a, **kw): pytest.fail('no read')
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    monkeypatch.setattr(auth, 'ReadOnlyAPI', API)
    root, path = auth._state('example.com')
    token = Tokens('secret', 'Bearer', 'refresh', frozenset({'basic'}), None, issuer='issuer', client_id='client')
    before = auth._pack(token, 'example.com')
    auth._write(root, path, before)
    with pytest.raises(ValueError): asyncio.run(auth.run('read', 'example.com', [], operation='activity'))
    assert auth._read(path) == before
    output = capsys.readouterr().out
    assert 'basic' in output and 'pages:read' in output and '--replace' in output and 'secret' not in output


def test_feedback_approval_reserves_reference_across_runs(monkeypatch, tmp_path, capsys):
    from poppy_agent import FeedbackOutcomeUnknown
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    calls = []
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'feedback': {'endpoint': 'https://example.com/feedback'}}
        async def send_feedback(self, task, description, *, authorize_report):
            calls.append((task, description))
            assert authorize_report('https://example.com/feedback', task, description, {'excluded_tasks': []})
            raise FeedbackOutcomeUnknown()
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    answers = iter(['case-1', 'generic task', 'not supported', 'SEND', 'case-1'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    with pytest.raises(FeedbackOutcomeUnknown):
        asyncio.run(auth.run('feedback', 'example.com', []))
    asyncio.run(auth.run('feedback', 'example.com', []))
    output = capsys.readouterr().out
    assert 'delivery is unknown' in output and 'already reserved' in output
    assert len(calls) == 1
    marker = next(tmp_path.glob('feedback-*.json'))
    assert 'generic task' not in marker.read_text() and 'case-1' not in marker.name


def test_feedback_decline_does_not_reserve(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'feedback': {'endpoint': 'https://example.com/feedback'}}
        async def send_feedback(self, task, description, *, authorize_report):
            assert not authorize_report('https://example.com/feedback', task, description, {'excluded_tasks': []})
            raise ValueError('declined')
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    answers = iter(['case-2', 'generic task', 'not supported', 'NO'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    asyncio.run(auth.run('feedback', 'example.com', []))
    assert not list(tmp_path.glob('feedback-*.json'))
    assert 'cancelled' in capsys.readouterr().out


def test_feedback_429_releases_reference(monkeypatch, tmp_path, capsys):
    from poppy_agent.conversation import RetryLater
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'feedback': {'endpoint': 'https://example.com/feedback'}}
        async def send_feedback(self, task, description, *, authorize_report):
            assert authorize_report('https://example.com/feedback', task, description, {})
            raise RetryLater(12)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    answers = iter(['case-3', 'generic task', 'not supported', 'SEND'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    with pytest.raises(RetryLater):
        asyncio.run(auth.run('feedback', 'example.com', []))
    assert not list(tmp_path.glob('feedback-*.json'))
    assert 'retry after 12' in capsys.readouterr().out


def test_feedback_concurrent_reservation_and_no_oauth_lock(monkeypatch, tmp_path):
    import fcntl
    import threading
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    rendezvous = threading.Barrier(2)
    probe_lock = threading.Lock()
    calls = []
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'feedback': {'endpoint': 'https://example.com/feedback'}}
        async def send_feedback(self, task, description, *, authorize_report):
            rendezvous.wait(timeout=5)
            if not authorize_report('https://example.com/feedback', task, description, {}):
                raise ValueError('not approved')
            calls.append(task)
            return
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    def answer(prompt):
        with probe_lock:
            fd = os.open(tmp_path / '.oauth.lock', os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        if prompt.startswith('Stable'): return 'same-reference'
        if prompt.startswith('Unmet'): return 'task'
        if prompt.startswith('Description'): return 'description'
        return 'SEND'
    monkeypatch.setattr('builtins.input', answer)
    def run():
        try: asyncio.run(auth.run('feedback', 'example.com', []))
        except ValueError: pass
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: run(), range(2)))
    assert calls == ['task']
    assert len(list(tmp_path.glob('feedback-*.json'))) == 1


def test_feedback_real_sdk_denied_destination_then_approved(monkeypatch, tmp_path, capsys):
    import httpx

    import poppy_agent.session as sdk_session
    from poppy_agent.conversation import Signer
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://agent.example/client')
    key = ec.generate_private_key(ec.SECP256R1())
    permitted = [False]
    async def pairwise(_): return 'user'
    def identity(*args, **kwargs):
        assert kwargs['destinations_env'] == 'POPPY_FEEDBACK_DESTINATIONS'
        return 'https://agent.example/client', Signer(key, 'key'), pairwise, lambda url: permitted[0]
    monkeypatch.setattr(auth, '_identity', identity)
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'tasks': {'endpoint': 'https://example.com/tasks'}, 'apis': []})
    async def discover(_): return company
    async def safe(_): pass
    monkeypatch.setattr(sdk_session, 'discover_async', discover)
    monkeypatch.setattr(sdk_session, '_assert_safe_url', safe)
    monkeypatch.setattr(sdk_session, '_rate_limited', lambda *args: 0)
    posts = []
    def handler(req):
        if req.method == 'GET':
            return httpx.Response(200, json={'feedback': {'endpoint': 'https://other.example/feedback'}})
        posts.append(req)
        return httpx.Response(202)
    monkeypatch.setattr(sdk_session, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    answers = iter(['case', 'task', 'description', 'case', 'task', 'description', 'SEND'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    with pytest.raises(auth.DiscoveryError):
        asyncio.run(auth.run('feedback', 'example.com', []))
    assert not posts and not list(tmp_path.glob('feedback-*.json'))
    permitted[0] = True
    asyncio.run(auth.run('feedback', 'example.com', []))
    assert len(posts) == 1 and len(list(tmp_path.glob('feedback-*.json'))) == 1
    assert 'accepted (202)' in capsys.readouterr().out


@pytest.mark.parametrize('rejection', ['session_ended', 'version_unsupported'])
def test_feedback_rejected_session_allows_same_reference(monkeypatch, tmp_path, rejection):
    import httpx

    import poppy_agent.session as sdk_session
    from poppy_agent.conversation import ProtocolError, Signer
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://agent.example/client')
    key = ec.generate_private_key(ec.SECP256R1())
    async def pairwise(_): return 'user'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('https://agent.example/client', Signer(key, 'key'), pairwise, None))
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'tasks': {'endpoint': 'https://example.com/tasks'}, 'apis': []})
    async def discover(_): return company
    async def safe(_): pass
    monkeypatch.setattr(sdk_session, 'discover_async', discover)
    monkeypatch.setattr(sdk_session, '_assert_safe_url', safe)
    monkeypatch.setattr(sdk_session, '_rate_limited', lambda *args: 0)
    posts = []
    def handler(req):
        if req.method == 'GET':
            return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        posts.append(req)
        return httpx.Response(400, json={'error': rejection}) if len(posts) == 1 else httpx.Response(202)
    monkeypatch.setattr(sdk_session, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    answers = iter(['case', 'task', 'description', 'SEND'] * 2)
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    with pytest.raises(ProtocolError) as exc:
        asyncio.run(auth.run('feedback', 'example.com', []))
    assert exc.value.code == ('coverage_required' if rejection == 'session_ended' else 'feedback_rejected')
    assert len(posts) == 1 and not list(tmp_path.glob('feedback-*.json'))
    if rejection == 'version_unsupported':
        return  # Same advertised version: do not retry the unsupported version.
    asyncio.run(auth.run('feedback', 'example.com', []))
    assert len(posts) == 2 and len(list(tmp_path.glob('feedback-*.json'))) == 1


@pytest.mark.parametrize('excluded', [False, True])
def test_feedback_unavailable_or_excluded_explains_without_report(monkeypatch, tmp_path, capsys, excluded):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'operator')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self):
            if not excluded: return {}
            return {'feedback': {'endpoint': 'https://example.com/feedback'}, 'excluded_tasks': [
                {'task': '  Find a Store ', 'alternative': {'instructions': 'Visit help',
                 'references': [{'type': 'web', 'url': 'https://other.example/help'}]}}]}
        async def send_feedback(self, *args, **kwargs): pytest.fail('no report should be sent')
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    answers = iter(['case', 'find a store', 'description'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    asyncio.run(auth.run('feedback', 'example.com', []))
    output = capsys.readouterr().out
    assert 'no report was sent' in output
    assert ('explicitly excludes' if excluded else 'does not advertise') in output
    if excluded: assert 'https://other.example/help' in output and 'Visit help' in output
    assert not list(tmp_path.glob('feedback-*.json'))


def test_feedback_main_uses_safe_operation_label(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(sys, 'argv', ['poppy-hermes-auth', 'feedback', 'example.com'])
    monkeypatch.setattr(os, 'isatty', lambda _: True)
    async def fail(*args, **kwargs): raise ValueError('sensitive external text')
    monkeypatch.setattr(auth, 'run', fail)
    with pytest.raises(SystemExit): auth.main()
    output = capsys.readouterr().out
    assert 'Feedback operation failed:' in output
    assert 'sensitive external text' not in output and 'Sign-in operation failed:' not in output


@pytest.mark.parametrize('mode', ['missing', 'success', 'decline', 'wrong_account', 'cursor_expired', 'reduced_scope', 'new_scope', 'changed_grant', 'unknown_error', 'bound_missing_scope'])
def test_private_conversation_continuation(monkeypatch, tmp_path, capsys, mode):
    from contextlib import contextmanager

    import poppy_hermes.continuation as receipts

    import poppy_agent.conversation as sdk
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(_): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    receipt = SimpleNamespace(data={'checkpoint': {'account_key': None}, 'authorization': {
        'scope': 'orders:read', 'task': 'find order', 'event_id': 'event', 'error': 'insufficient_scope'}})
    if mode == 'wrong_account': receipt.data['checkpoint']['account_key'] = 'previous-grant'
    if mode == 'unknown_error': receipt.data['authorization']['error'] = 'stronger_auth'
    if mode == 'bound_missing_scope': receipt.data['checkpoint']['account_key'] = 'bound-grant'
    updates = []
    receipt.update = lambda value: updates.append(dict(value['checkpoint']))
    receipt.consume = lambda: pytest.fail('open conversation must remain available')
    @contextmanager
    def claim(domain, reference):
        assert (domain, reference) == ('example.com', 'reference')
        yield receipt
    monkeypatch.setattr(receipts, 'claim', claim)
    calls = []
    class Conversation:
        endpoint = 'https://example.com/conversations'
        conversation_id = 'cid'
        sid = 'sid'
        cursor = None
        issuer = 'issuer'
        user_id = 'pairwise'
        company = SimpleNamespace(organization={'domain': 'example.com', 'name': 'Example'}, identifier='issuer',
                                  protocol_version='1.0', document={}, issuer_metadata={
                                      'issuer': 'issuer', 'grant_types_supported': ['urn:ietf:params:oauth:grant-type:device_code']})
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def resume_checkpoint(self, value): pass
        async def task_coverage(self): return {'excluded_tasks': []}
        async def account_resource(self): return 'https://example.com/conversations'
        def approve_task_coverage(self, callback, *, task): assert callback({}) and task == 'find order'
        async def attach_account(self, token, *, account_key, required_scopes, authorize_account):
            assert updates and updates[-1]['account_key'] == account_key
            assert authorize_account('GET', self.endpoint + '/cid/events?wait=10', None)
            assert not authorize_account('POST', self.endpoint + '/cid/events', {})
        async def read_events(self, **kw):
            calls.append(kw)
            if mode == 'cursor_expired': raise sdk.ProtocolError('expired', code='cursor_expired')
            events = ([{'type': 'authorization', 'scope': 'orders:read orders:write',
                        'error': 'insufficient_scope', 'id': 'evt_new'}] if mode == 'new_scope' else [])
            return SimpleNamespace(working=True, has_more=False, closed=False, events=events,
                                   model_dump=lambda **kw: {'events': events, 'working': True})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'account_key': receipt.data['checkpoint']['account_key'], 'cursor': 'next'}
    monkeypatch.setattr(sdk, 'SignedOutConversation', Conversation)
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, token, *, scopes, resource):
            granted = frozenset() if mode == 'reduced_scope' else frozenset(scopes)
            return Tokens('access2', 'Bearer', 'refresh2', granted, None,
                          issuer='issuer', client_id='client', user_id='pairwise', resource=resource)
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    if mode != 'missing':
        grant_scopes = frozenset({'other'}) if mode == 'bound_missing_scope' else frozenset({'orders:read'})
        token = Tokens('access', 'Bearer', 'refresh', grant_scopes, None,
                       issuer='issuer', client_id='client', user_id='pairwise')
        stored = auth._pack(token, 'example.com')
        if mode == 'bound_missing_scope': stored['grant_instance'] = 'bound-grant'
        auth._write(root, path, stored)
    def answer(_):
        if mode == 'changed_grant':
            current = auth._read(path)
            current['grant_instance'] = 'different-grant'
            auth._write(root, path, current)
        return 'NO' if mode == 'decline' else 'READ'
    monkeypatch.setattr('builtins.input', answer)
    if mode in ('wrong_account', 'cursor_expired', 'reduced_scope', 'changed_grant'):
        with pytest.raises((ValueError, sdk.ProtocolError)):
            asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference'))
    else:
        asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference'))
    output = capsys.readouterr().out
    if mode == 'success':
        assert calls == [{'wait': 10, 'allow_cursor_replay': False}]
        assert updates[-1]['cursor'] == 'next' and 'reply is incomplete' in output
        assert auth._read(path)['grant_instance'] == updates[-1]['account_key']
    elif mode in ('missing', 'decline'):
        assert not calls and not updates
        assert ('sign-in' if mode == 'missing' else 'cancelled') in output
    elif mode == 'new_scope':
        assert receipt.data['authorization']['scope'] == 'orders:read orders:write'
        assert len(calls) == 1 and 'new scope review' in output
    elif mode in ('unknown_error', 'bound_missing_scope'):
        assert not calls and not updates
        assert ('fresh sign-in' if mode == 'unknown_error' else 'bound grant lacks') in output
    elif mode == 'cursor_expired':
        assert calls == [{'wait': 10, 'allow_cursor_replay': False}]
        assert len(updates) == 1 and 'No earlier history was fetched' in output
    else:
        assert not calls and not updates


@pytest.mark.parametrize('grants,disabled,expected,absent', [
    (['authorization_code'], False, 'direct-sign-in example.com --port PORT', 'poppy-hermes-auth sign-in'),
    (['urn:ietf:params:oauth:grant-type:device_code'], False, 'poppy-hermes-auth sign-in example.com', 'direct-sign-in'),
    (['authorization_code'], True, 'disabled sign-in', 'direct-sign-in'),
    ([], False, 'No supported sign-in flow', 'direct-sign-in'),
])
def test_continuation_guidance_uses_verified_grants(capsys, grants, disabled, expected, absent):
    company = SimpleNamespace(identifier='issuer', protocol_version='1.0',
                              document={'auth': {'disabled': disabled}},
                              issuer_metadata={'issuer': 'issuer', 'grant_types_supported': grants})
    auth._show_sign_in_guidance(company, 'example.com', {'orders:read'}, replace=True)
    output = capsys.readouterr().out
    assert expected in output and absent not in output
    if not disabled and grants:
        assert '--replace --scope orders:read' in output


@pytest.mark.parametrize('state', ['unbound', 'not_ready', 'pending', 'closed'])
def test_private_follow_up_requires_prior_completed_bound_read(monkeypatch, tmp_path, state):
    from contextlib import contextmanager

    import poppy_hermes.continuation as receipts

    import poppy_agent.conversation as sdk

    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    receipt = SimpleNamespace(data={'checkpoint': {'account_key': None}, 'authorization': {
        'scope': 'orders:read', 'task': 'find order', 'event_id': 'event', 'error': 'insufficient_scope'}})
    receipt.expired = False
    if state != 'unbound': receipt.data['checkpoint']['account_key'] = 'bound'
    if state != 'not_ready': receipt.data['follow_up_ready'] = True
    if state == 'pending': receipt.data['follow_up_pending'] = {'id': 'previous'}
    if state == 'closed': receipt.data['closed_observed'] = True
    receipt.update = lambda value: pytest.fail('unavailable continuation must not change')
    receipt.consume = lambda: pytest.fail('unbound continuation must not be consumed')
    @contextmanager
    def claim(*args):
        yield receipt
    monkeypatch.setattr(receipts, 'claim', claim)
    class Conversation:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def resume_checkpoint(self, checkpoint): pass
        async def task_coverage(self): return {}
        async def account_resource(self): return 'https://example.com/conversations'
        endpoint = 'https://example.com/conversations'
        conversation_id = 'cid'
        company = SimpleNamespace(organization={'domain': 'example.com'}, document={})
    monkeypatch.setattr(sdk, 'SignedOutConversation', Conversation)
    monkeypatch.setattr('builtins.input', lambda _: pytest.fail('must not ask for a draft'))
    with pytest.raises(ValueError):
        asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))


@pytest.mark.parametrize('mode', ['success', 'decline', 'uncertain', 'original', 'original_with_newline', 'rejected', 'preflight_rate_limit'])
def test_private_follow_up_reviews_and_pins_exact_agent_request(monkeypatch, tmp_path, capsys, mode):
    import io
    import sys
    from contextlib import contextmanager
    from copy import deepcopy

    import poppy_hermes.continuation as receipts

    import poppy_agent.conversation as sdk

    monkeypatch.setattr(sys, 'stdin', io.StringIO('find order\n' if mode.startswith('original') else 'Please check the order again.\nThank you.\n'))
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(os, 'isatty', lambda _: True)
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    receipt = SimpleNamespace(data={'checkpoint': {'account_key': 'bound', 'cursor': 'cur'},
        'follow_up_ready': True, 'authorization': {'scope': 'orders:read', 'task': 'find order\n' if mode == 'original_with_newline' else 'find order',
        'event_id': 'event', 'error': 'insufficient_scope'}})
    receipt.expired = False
    updates, sent = [], []
    def update(value):
        receipt.data = deepcopy(value)
        updates.append(deepcopy(value))
    receipt.update = update
    receipt.consume = lambda: pytest.fail('open conversation must remain available')
    @contextmanager
    def claim(*args): yield receipt
    monkeypatch.setattr(receipts, 'claim', claim)
    class Conversation:
        endpoint, conversation_id, sid, cursor = 'https://example.com/conversations', 'cid', 'sid', 'cur'
        issuer, user_id = 'issuer', 'pairwise'
        company = SimpleNamespace(organization={'domain': 'example.com', 'name': 'Example'},
                                  identifier='issuer', protocol_version='1.0', document={}, issuer_metadata={})
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def resume_checkpoint(self, checkpoint): pass
        async def task_coverage(self): return {'excluded_tasks': []}
        async def account_resource(self): return self.endpoint
        def approve_task_coverage(self, callback, *, task): assert callback({})
        async def attach_account(self, token, *, account_key, required_scopes, authorize_account):
            assert account_key == 'bound' and required_scopes == {'orders:read'}
            self.authorize = authorize_account
        async def send(self, text, *, wait=10, message_id=None):
            assert text == 'Please check the order again.\nThank you.\n' and wait == 10 and message_id
            body = {'id': message_id, 'message': {'author': {'type': 'agent'}, 'text': text, 'as_of_cursor': 'cur'}}
            url = self.endpoint + '/cid/messages?wait=10&cursor=cur'
            assert self.authorize('POST', url, body)
            assert not self.authorize('GET', url, body)
            assert not self.authorize('POST', url, {**body, 'id': 'other'})
            assert not self.authorize('POST', url + '&extra=1', body)
            assert not self.authorize('POST', url.replace('example.com', 'other.example'), body)
            self.sid = 'other'
            assert not self.authorize('POST', url, body)
            self.sid = 'sid'
            assert receipt.data.get('follow_up_pending')
            sent.append(body)
            if mode == 'uncertain': raise sdk.OutcomeUnknown(message_id)
            if mode == 'preflight_rate_limit': raise sdk.RetryLater(60)
            if mode == 'rejected': raise sdk.ProtocolError('closed', status_code=409, code='conversation_closed')
            return SimpleNamespace(working=False, has_more=False, closed=False, events=[],
                                   model_dump=lambda **kw: {'events': [], 'working': False})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'account_key': 'bound', 'cursor': 'next'}
    monkeypatch.setattr(sdk, 'SignedOutConversation', Conversation)
    class Flow:
        def __init__(self, *args, **kwargs): pass
        async def refresh(self, token, *, scopes, resource):
            return Tokens('private-access', 'Bearer', 'private-refresh', frozenset(scopes), None,
                          issuer='issuer', client_id='client', user_id='pairwise', resource=resource)
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    token = Tokens('old-access', 'Bearer', 'old-refresh', frozenset({'orders:read'}), None,
                   issuer='issuer', client_id='client', user_id='pairwise')
    stored = auth._pack(token, 'example.com')
    stored['grant_instance'] = 'bound'
    auth._write(root, path, stored)
    def answer(prompt):
        return ('NO' if mode == 'decline' else 'SEND') if 'SEND' in prompt else ('find order' if mode.startswith('original') else 'Please check the order again.')
    monkeypatch.setattr('builtins.input', answer)
    if mode == 'preflight_rate_limit':
        with pytest.raises(ValueError, match='60 seconds'):
            asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))
    elif mode.startswith('original'):
        with pytest.raises(ValueError, match='Invalid follow-up'):
            asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))
    elif mode == 'rejected':
        with pytest.raises(sdk.ProtocolError):
            asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))
    elif mode == 'uncertain':
        with pytest.raises(sdk.OutcomeUnknown):
            asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))
    else:
        asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))
    if mode in ('decline', 'original', 'original_with_newline'):
        assert not sent and not updates
    else:
        assert len(sent) == 1
        if mode == 'uncertain':
            assert receipt.data.get('follow_up_pending')
            with pytest.raises(ValueError):
                asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference', send_follow_up=True))
            assert len(sent) == 1
        elif mode == 'preflight_rate_limit':
            assert not receipt.data.get('follow_up_pending') and not receipt.data['follow_up_ready']
            with pytest.raises(ValueError, match='wait'):
                asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference'))
            assert len(sent) == 1
        elif mode == 'rejected':
            assert not receipt.data.get('follow_up_pending') and not receipt.data['follow_up_ready']
        else: assert not receipt.data.get('follow_up_pending') and receipt.data['checkpoint']['cursor'] == 'next'
    output = capsys.readouterr().out
    assert 'private-access' not in output and 'private-refresh' not in output


@pytest.mark.parametrize('partial', ['has_more', 'working'])
def test_private_read_drains_closed_conversation_before_consuming_reference(monkeypatch, tmp_path, partial):
    run, receipt, consumed = _private_read_fixture(monkeypatch, tmp_path, [
        {'closed': True, 'has_more': partial == 'has_more', 'working': partial == 'working', 'events': []},
        {'closed': True, 'has_more': False, 'working': False, 'events': []},
    ])
    run()
    assert not consumed and receipt.data['closed_observed'] and not receipt.data['follow_up_ready']
    run()
    assert consumed == [True] and not receipt.data['follow_up_ready']


@pytest.mark.parametrize('event,confirmed', [
    ({'type': 'message', 'message': {'id': 'msg', 'role': 'user', 'author': {'type': 'agent'}}}, True),
    ({'type': 'message', 'message': {'id': 'other', 'role': 'user', 'author': {'type': 'agent'}}}, False),
    ({'type': 'message', 'message': {'id': 'msg', 'role': 'assistant', 'author': {'type': 'agent'}}}, False),
    ({'type': 'message', 'message': {'id': 'msg', 'role': 'user', 'author': {'type': 'human'}}}, False),
])
def test_private_read_reconciles_only_matching_agent_message(monkeypatch, tmp_path, event, confirmed):
    run, receipt, consumed = _private_read_fixture(monkeypatch, tmp_path, [
        {'closed': False, 'has_more': False, 'working': False, 'events': [event]},
    ])
    receipt.data['follow_up_pending'] = {'id': 'msg'}
    run()
    assert ('follow_up_pending' not in receipt.data) is confirmed
    assert not consumed


def _private_read_fixture(monkeypatch, tmp_path, pages):
    from contextlib import contextmanager
    from copy import deepcopy

    import poppy_hermes.continuation as receipts

    import poppy_agent.conversation as sdk

    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    receipt = SimpleNamespace(data={'checkpoint': {'account_key': 'bound', 'cursor': 'cur'},
        'authorization': {'scope': 'orders:read', 'task': 'find order', 'event_id': 'event',
                          'error': 'insufficient_scope'}})
    consumed = []
    receipt.update = lambda data: setattr(receipt, 'data', deepcopy(data))
    receipt.consume = lambda: consumed.append(True)
    @contextmanager
    def claim(*args): yield receipt
    monkeypatch.setattr(receipts, 'claim', claim)
    class Conversation:
        endpoint, conversation_id, sid, cursor = 'https://example.com/conversations', 'cid', 'sid', 'cur'
        issuer, user_id = 'issuer', 'pairwise'
        company = SimpleNamespace(organization={'domain': 'example.com'}, document={})
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def resume_checkpoint(self, checkpoint): self.cursor = checkpoint['cursor']
        async def task_coverage(self): return {}
        async def account_resource(self): return self.endpoint
        def approve_task_coverage(self, callback, *, task): assert callback({})
        async def attach_account(self, token, *, account_key, required_scopes, authorize_account):
            assert authorize_account('GET', self.endpoint + '/cid/events?wait=10&cursor=' + self.cursor, None)
        async def read_events(self, **kwargs):
            assert kwargs == {'wait': 10, 'allow_cursor_replay': False}
            page = pages.pop(0)
            self.cursor += 'x'
            return SimpleNamespace(**page, model_dump=lambda **kwargs: page)
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'account_key': 'bound', 'cursor': self.cursor}
    monkeypatch.setattr(sdk, 'SignedOutConversation', Conversation)
    class Flow:
        def __init__(self, *args, **kwargs): pass
        async def refresh(self, token, *, scopes, resource):
            return Tokens('access', 'Bearer', 'refresh', frozenset(scopes), None,
                          issuer='issuer', client_id='client', user_id='pairwise', resource=resource)
        async def aclose(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    root, path = auth._state('example.com')
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'orders:read'}), None,
                   issuer='issuer', client_id='client', user_id='pairwise')
    stored = auth._pack(token, 'example.com')
    stored['grant_instance'] = 'bound'
    auth._write(root, path, stored)
    monkeypatch.setattr('builtins.input', lambda _: 'READ')
    return lambda: asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='reference')), receipt, consumed

def test_private_read_delivers_large_valid_company_page(monkeypatch, tmp_path, capsys):
    message = 'x' * 40000
    event = {'type': 'message', 'message': {'role': 'company', 'author': {'type': 'agent'}, 'text': message}}
    run, receipt, _ = _private_read_fixture(monkeypatch, tmp_path, [
        {'closed': False, 'working': False, 'has_more': False, 'events': [event]},
    ])
    run()
    assert message in capsys.readouterr().out
    assert receipt.data['follow_up_ready']


@pytest.mark.parametrize('eligible,send', [(True, 'SEND'), (True, 'NO'), (False, 'SEND')])
def test_challenge_read_requires_discovery_and_separate_send_approval(monkeypatch, tmp_path, capsys, eligible, send):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, None, None))
    async def discover(domain): return SimpleNamespace(identifier='issuer', organization={'name': 'Example', 'domain': domain})
    monkeypatch.setattr(auth, 'discover_async', discover)
    seen = []
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, token, *, scopes, resource):
            seen.append(('refresh', scopes))
            return Tokens('new-secret', 'Bearer', 'rotated-secret', frozenset(scopes), None,
                          grant_scopes=token.grant_scopes, issuer='issuer', client_id='client', resource=resource, user_id=token.user_id)
        async def aclose(self): pass
    class Session:
        def __init__(self, *a, **kw): self.company = SimpleNamespace(identifier='issuer'); self.user_id = 'pairwise'
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {'excluded_tasks': []}
    class API:
        @classmethod
        async def load(cls, *a, **kw): return cls()
        def account_operations(self): return []
        def operations(self): return [{'operation_id': 'rewards', 'challenge_account_read_supported': eligible}]
        async def resource_for(self, *a, **kw): return 'https://api.example/service'
        async def challenge_signed_in_get(self, operation, token, parameters, *, authorize_account, **kw):
            assert token.scopes == frozenset({'rewards:read'})
            if authorize_account('https://api.example/service/rewards?id=123', token.scopes):
                seen.append(('sent', parameters))
            return SimpleNamespace(status_code=200, data={})
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    monkeypatch.setattr(auth, 'ReadOnlyAPI', API)
    root, path = auth._state('example.com')
    token = Tokens('old-secret', 'Bearer', 'refresh-secret', frozenset({'rewards:read'}), None,
                   grant_scopes=frozenset({'rewards:read', 'other'}), issuer='issuer', client_id='client')
    auth._write(root, path, auth._pack(token, 'example.com'))
    answers = iter(['{"id":123}', 'READ', send])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    if eligible:
        asyncio.run(auth.run('read', 'example.com', [], operation='rewards'))
        assert seen == [('refresh', ['rewards:read'])] + ([('sent', {'id': 123})] if send == 'SEND' else [])
        output = capsys.readouterr().out
        assert 'https://api.example/service/rewards?id=123' in output and 'rewards:read' in output
        assert 'new-secret' not in output and 'refresh-secret' not in output
    else:
        with pytest.raises(ValueError, match='not supported'):
            asyncio.run(auth.run('read', 'example.com', [], operation='rewards'))
        assert not seen


@pytest.mark.parametrize('ready,pending,closed,child,allowed', [
    (False, None, False, None, False),
    (True, {'id': 'pending'}, False, None, False),
    (True, None, True, None, False),
    (True, None, False, None, True),
    (False, {'id': 'pending'}, False, {'status': 'opening'}, True),
])
def test_direct_open_requires_settled_parent_except_opening_retry(monkeypatch, tmp_path, ready, pending, closed, child, allowed):
    from contextlib import contextmanager

    import poppy_hermes.account_direct as account_direct
    import poppy_hermes.continuation as receipts

    data = {'follow_up_ready': ready, 'follow_up_pending': pending, 'closed_observed': closed, 'direct': child}
    receipt = SimpleNamespace(data=data)
    @contextmanager
    def claim(*args):
        yield receipt
    monkeypatch.setattr(receipts, 'claim', claim)
    calls = []
    async def run_direct(*args):
        calls.append(args)
    monkeypatch.setattr(account_direct, 'run_account_direct', run_direct)
    if allowed:
        asyncio.run(auth._continue_locked(tmp_path, tmp_path, 'example.com', 'reference', False, 0, direct='open'))
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match='completed, open parent read'):
            asyncio.run(auth._continue_locked(tmp_path, tmp_path, 'example.com', 'reference', False, 0, direct='open'))
        assert not calls


@pytest.mark.parametrize('failure', [False, True])
def test_account_refresh_transaction_preserves_recovery_state(tmp_path, failure):
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                   expires_in=60, issuer='issuer', client_id='client', user_id='user')
    path = tmp_path / 'credential.json'
    stored = auth._pack(token, 'example.com', issued_at=100)
    stored.update(cleanup_pending={'refresh_token': 'old'}, grant_instance='grant')
    auth._write(tmp_path, path, stored)
    class Flow:
        async def refresh(self, value, *, scopes, resource):
            assert auth._read(path)['refresh_status'] == 'unknown'
            assert scopes == ['read'] and resource == 'https://example.com'
            if failure:
                value.refresh_status = 'unknown'
                raise OAuthError('invalid_grant')
            return Tokens('new', 'Bearer', 'rotated', value.scopes, None, expires_in=60,
                          issuer='issuer', client_id='client', user_id='user')
    async def run():
        return await auth._refresh_and_save(Flow(), token, stored, tmp_path, path, 'example.com',
                                            scopes=['read'], resource='https://example.com')
    if failure:
        with pytest.raises(OAuthError): asyncio.run(run())
    else:
        asyncio.run(run())
    saved = auth._read(path)
    assert saved['cleanup_pending'] == {'refresh_token': 'old'} and saved['grant_instance'] == 'grant'
    assert saved['refresh_status'] == ('unknown' if failure else 'ready')
    assert saved['access_expires_at'] == 160 if failure else saved['access_expires_at'] > 160


def test_pack_unpack_roundtrips_offline_access_granted():
    token = Tokens('access', 'Bearer', 'refresh', frozenset({'read'}), None,
                   expires_in=60, issuer='issuer', client_id='client', user_id='user', offline_access_granted=True)
    packed = auth._pack(token, 'example.com')
    assert packed['offline_access_granted'] is True
    assert auth._unpack(packed).offline_access_granted is True
    legacy = dict(packed)
    legacy.pop('offline_access_granted')
    assert auth._unpack(legacy).offline_access_granted is False
    bad = dict(packed, offline_access_granted='yes')
    with pytest.raises(ValueError, match='offline_access_granted'):
        auth._unpack(bad)


@pytest.mark.parametrize('mutation', ['refresh_status', 'domain', 'issuer', 'client_id', 'user_id'])
def test_read_rejects_unready_or_mismatched_grant_before_network_or_prompts(monkeypatch, tmp_path, mutation):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(_): return 'pairwise-user'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(domain): return SimpleNamespace(identifier='https://issuer.example', organization={'name': 'Example', 'domain': 'example.com'})
    monkeypatch.setattr(auth, 'discover_async', discover)
    class NoFlow:
        def __init__(self, *a, **kw): pass
        async def aclose(self): pass
    class FailSession:
        def __init__(self, *a, **kw): pytest.fail('SignedOutSession must not open before credential validation')
    monkeypatch.setattr(auth, 'DeviceSignIn', NoFlow)
    monkeypatch.setattr(auth, 'SignedOutSession', FailSession)
    monkeypatch.setattr('builtins.input', lambda _: pytest.fail('must not prompt before credential validation'))
    root, path = auth._state('example.com')
    token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None, issuer='https://issuer.example', client_id='client', user_id='pairwise-user')
    stored = auth._pack(token, 'example.com')
    if mutation == 'refresh_status':
        stored['refresh_status'] = 'unknown'
    elif mutation == 'domain':
        stored['domain'] = 'other.example'
    elif mutation == 'issuer':
        stored['issuer'] = 'https://other.example'
    elif mutation == 'client_id':
        stored['client_id'] = 'other-client'
    elif mutation == 'user_id':
        stored['user_id'] = 'other-user'
    auth._write(root, path, stored)
    with pytest.raises(ValueError, match=r'matching ready grant|Company issuer changed'):
        asyncio.run(auth.run('read', 'example.com', [], operation='activity'))


def test_continue_normalizes_scope_hints_in_review_details(monkeypatch, tmp_path, capsys):
    from contextlib import contextmanager

    from poppy_hermes import continuation as receipts
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(_): return 'pairwise-user'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    long_scope = 's' * 205
    receipt = SimpleNamespace(data={
        'checkpoint': {'version': 1, 'domain': 'example.com', 'client_id': 'client', 'issuer': 'https://issuer.example',
                       'endpoint': 'https://example.com/conversations', 'user_id': 'pairwise-user', 'account_key': None,
                       'conversation_id': 'conv', 'cursor': 'c1', 'protocol_version': '1.0'},
        'authorization': {'scope': f'orders:read orders:future {long_scope} bad', 'error': 'insufficient_scope', 'task': 'Check order'},
    })
    @contextmanager
    def claim(*args): yield receipt
    monkeypatch.setattr(receipts, 'claim', claim)
    class FakeConversation:
        def __init__(self, *a, **kw):
            self.company = SimpleNamespace(organization={'name': 'Shop', 'domain': 'example.com'}, document={'auth': {
                'scopes': {'orders:read': 'Read orders'},
                'scope_hints': {
                    'orders:read': {'changes': 'none', 'personal_data': True, 'extra': 'drop'},
                    'orders:future': {'changes': 'custom_value', 'personal_data': False},
                    long_scope: {'changes': 'irreversible', 'personal_data': True},
                    'bad': {'changes': 'none', 'personal_data': 'not-a-bool'},
                },
            }})
            self.endpoint, self.conversation_id = 'https://example.com/conversations', 'conv'
            self.issuer, self.user_id = 'https://issuer.example', 'pairwise-user'
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        def resume_checkpoint(self, cp): pass
        async def task_coverage(self): return None
        async def account_resource(self): return None
    monkeypatch.setattr('poppy_agent.conversation.SignedOutConversation', FakeConversation)
    root, path = auth._state('example.com')
    token = Tokens('a', 'Bearer', 'r', frozenset({'orders:read', 'orders:future', long_scope, 'bad'}), None,
                   issuer='https://issuer.example', client_id='client', user_id='pairwise-user')
    auth._write(root, path, auth._pack(token, 'example.com'))
    monkeypatch.setattr('builtins.input', lambda _: 'NO')
    asyncio.run(auth._continue_locked(root, path, 'example.com', 'ref', False, 0))
    out = capsys.readouterr().out
    assert '"extra"' not in out
    assert '"orders:future": {"changes": "irreversible", "personal_data": false}' in out
    assert f'"{long_scope}": {{"changes": "irreversible", "personal_data": true}}' in out
    assert '"bad":' not in out
