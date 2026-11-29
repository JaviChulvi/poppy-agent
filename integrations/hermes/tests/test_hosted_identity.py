import asyncio
import json
import os
import subprocess
import sys

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_hermes import host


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
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://other.example/client')
    assert not host.identity_configured()
    assert host._ask_profile() is None
    result = asyncio.run(host.Host._ask(None, 'example.com', 'question', followup=False, origin=None))
    assert result['error'] == 'identity_not_configured'
    assert 'POPPY_UCP_ASK_PROFILE_URL or POPPY_UCP_PROFILE_URL' in result['missing_configuration']
    monkeypatch.setenv('POPPY_SINGLE_USER', '0')
    assert not host.identity_configured()
