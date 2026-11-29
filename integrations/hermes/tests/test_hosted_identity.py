import asyncio
import hashlib
import json
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_hermes import auth, continuation, host


def test_hosted_identity_persists_and_environment_takes_precedence(tmp_path, monkeypatch):
    for name in host._IDENTITY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    path = tmp_path / 'hosted-identity.json'
    path.write_text(json.dumps({'provider': 'https://identity.example', 'status': 'active', 'client_id': 'https://identity.example/client', 'user_id': 'local', 'key': pem, 'ask_url': 'https://identity.example/ask'}))
    path.chmod(0o600)
    monkeypatch.delenv('POPPY_UCP_ASK_PROFILE_URL', raising=False)
    monkeypatch.delenv('POPPY_UCP_PROFILE_URL', raising=False)
    assert host._ask_profile() == 'https://identity.example/ask'
    monkeypatch.setenv('POPPY_UCP_PROFILE_URL', 'https://override.example/ask')
    assert host._ask_profile() == 'https://override.example/ask'
    monkeypatch.delenv('POPPY_UCP_PROFILE_URL')
    status = subprocess.check_output([sys.executable, '-m', 'poppy_hermes.identity', 'status'], env=os.environ, text=True)
    assert 'user_id' not in status and pem not in status
    first = host._identity('example.com')
    assert first[0] == 'https://identity.example/client'
    script = 'from poppy_hermes.host import _identity; i=_identity("example.com"); print(i[0], i[1].key_id)'
    output = subprocess.check_output([sys.executable, '-c', script], env=os.environ, text=True).strip()
    assert output == first[0] + ' ' + first[1].key_id
    root, account_path = auth._state('example.com')
    account_path.write_text('{"grant": "saved"}')
    account_path.chmod(0o600)
    checkpoint = {'version': 1, 'domain': 'example.com', 'client_id': first[0],
                  'issuer': 'https://example.com', 'endpoint': 'https://example.com/conversations',
                  'user_id': 'pairwise', 'conversation_id': 'parent', 'account_key': None,
                  'cursor': None, 'protocol_version': '1.0'}
    direct = continuation.save_direct('example.com', checkpoint, None)
    account = continuation.save('example.com', checkpoint, {'scope': 'read'})
    assert continuation.get_direct('example.com', direct)['parent_checkpoint'] == checkpoint
    with continuation.claim('example.com', account) as receipt:
        assert receipt.data['checkpoint'] == checkpoint
    reference = 'same-task'
    digest = hashlib.sha256(json.dumps(['example.com', 'local', first[0], reference], ensure_ascii=True).encode()).hexdigest()
    (root / ('feedback-' + digest + '.json')).touch()
    monkeypatch.setattr('builtins.input', lambda _: reference)
    asyncio.run(auth._feedback(root, 'example.com'))

    calls = []
    ask = ModuleType('poppy_agent.ask')
    async def ask_business(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(answer='Answer', links=[], messages=[], continuation=object())
    ask.ask_business = ask_business
    monkeypatch.setitem(sys.modules, 'poppy_agent.ask', ask)
    gateway = host.Host()
    try:
        assert gateway.ask('example.com', 'question', followup=False, origin='chat')['success']
        state = json.loads(path.read_text())
        state['user_id'] = 'other-user'
        path.write_text(json.dumps(state))
        assert gateway.ask('example.com', 'followup', followup=True, origin='chat')['error'] == 'followup_unavailable'
        assert len(calls) == 1
        assert auth._state('example.com')[1] != account_path
        with pytest.raises(ValueError):
            continuation.get_direct('example.com', direct)
        state['user_id'] = 'local'
        path.write_text(json.dumps(state))
        assert auth._read(auth._state('example.com')[1]) == {'grant': 'saved'}
        assert continuation.get_direct('example.com', direct)['status'] == 'pending'
    finally:
        gateway.loop.call_soon_threadsafe(gateway.loop.stop)
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://other.example/client')
    assert not host.identity_configured()
    assert host._ask_profile() is None
    result = asyncio.run(host.Host._ask(None, 'example.com', 'question', followup=False, origin=None))
    assert result['error'] == 'identity_not_configured'
    assert 'POPPY_UCP_ASK_PROFILE_URL or POPPY_UCP_PROFILE_URL' in result['missing_configuration']
    monkeypatch.setenv('POPPY_SINGLE_USER', '0')
    assert not host.identity_configured()
