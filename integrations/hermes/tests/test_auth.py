import asyncio
import os
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_agent.oauth import Tokens, OAuthError
from poppy_hermes import auth


def test_operator_flow_and_persistent_ownership(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'local-user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://agent.example/client')
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('https://agent.example/client', None, None, None))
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
    root, path = auth._state('example.com')
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError): asyncio.run(auth.run('sign-in', 'example.com', ['read']))
    asyncio.run(auth.run('refresh', 'example.com', []))
    assert auth._read(path)['refresh_token'] == 'NEW-REFRESH'
    asyncio.run(auth.run('disconnect', 'example.com', []))
    assert auth._read(path)['refresh_status'] == 'revoked'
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
