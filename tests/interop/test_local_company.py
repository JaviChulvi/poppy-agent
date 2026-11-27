"""Exercise the owned SDK against a small local company over verified TLS."""
import asyncio
import base64
import json
import ssl
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit

import httpcore
import httpx
import pytest
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.x509.oid import NameOID

import poppy_agent
from poppy_agent.conversation import ProtocolError, SignedOutConversation, Signer


def decode(value):
    return base64.urlsafe_b64decode(value + '=' * (-len(value) % 4))


def verify(token, key):
    header, claims, signature = token.split('.')
    raw = decode(signature)
    assert len(raw) == 64
    key.verify(encode_dss_signature(int.from_bytes(raw[:32], 'big'), int.from_bytes(raw[32:], 'big')),
               (header + '.' + claims).encode(), ec.ECDSA(hashes.SHA256()))
    return json.loads(decode(header)), json.loads(decode(claims))


@pytest.mark.parametrize('wait', [0, 1])
def test_signed_out_conversation_over_tls(monkeypatch, tmp_path, wait):
    identity = ec.generate_private_key(ec.SECP256R1())
    tls_key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'company.example')])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(tls_key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName('company.example')]), critical=False)
            .sign(tls_key, hashes.SHA256()))
    cert_path, key_path = tmp_path / 'cert.pem', tmp_path / 'key.pem'
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(tls_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
    server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl.load_cert_chain(cert_path, key_path)
    client_ssl = ssl.create_default_context(cafile=str(cert_path))
    requests = []
    errors = []

    async def company(reader, writer):
        try:
            raw_headers = await reader.readuntil(b'\r\n\r\n')
            lines = raw_headers.decode('ascii').split('\r\n')
            method, target, _ = lines[0].split(' ')
            headers = dict(line.split(': ', 1) for line in lines[1:] if line)
            headers = {k.lower(): v for k, v in headers.items()}
            body = await reader.readexactly(int(headers.get('content-length', 0)))
            path = urlsplit(target).path
            status = 200
            if path == '/.well-known/poppy.json':
                data = {'protocol_version': '1.0', 'organization': {'name': 'Local company', 'domain': 'company.example'},
                        'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://company.example/conversations'}]}}
            elif path == '/.well-known/oauth-protected-resource':
                status, data = 404, {}
            else:
                expected = [
                    ('POST', '/conversations', {'wait': str(wait)}),
                    ('GET', '/conversations/cnv_1/events', {'wait': '0', 'cursor': 'cur_1'}),
                    ('POST', '/conversations/cnv_1/messages', {'wait': str(wait), 'cursor': 'cur_1'}),
                    ('GET', '/conversations/cnv_1/events', {'wait': '0', 'cursor': 'cur_2'}),
                    ('POST', '/conversations', {'wait': str(wait)}),
                ][len(requests)]
                query = parse_qsl(urlsplit(target).query, keep_blank_values=True)
                assert (method, path) == expected[:2]
                assert sorted(query) == sorted(expected[2].items())
                try:
                    token = headers['poppy-session']
                    session_header = json.loads(decode(token.split('.')[0]))
                    dlg_header, delegation = verify(session_header['poppy_dlg'], identity.public_key())
                    jwk = delegation['cnf']['jwk']
                    number = lambda v: int.from_bytes(decode(v), 'big')
                    delegated = ec.EllipticCurvePublicNumbers(number(jwk['x']), number(jwk['y']), ec.SECP256R1()).public_key()
                    _, session = verify(token, delegated)
                    assert dlg_header['kid'] == 'identity-key'
                    assert delegation['iss'] == session['iss'] == 'https://agent.example/agent.json'
                    assert delegation['iat'] <= datetime.now(timezone.utc).timestamp() < delegation['exp']
                    assert session['aud'] == 'https://company.example' and session['sub'] == 'test-user'
                    assert session['htm'] == method and session['htu'] == 'https://company.example' + path
                    assert headers['poppy-version'] == '1.0'
                except InvalidSignature:
                    status, data = 400, {'error': 'invalid_session'}
                else:
                    payload = json.loads(body) if body else None
                    requests.append((method, target, payload, session))
                    index = len([r for r in requests if r[0] == 'POST'])
                    if method == 'POST':
                        status = 201 if path == '/conversations' else 202
                        if index == 1:
                            event = {'id': 'event_1', 'type': 'message', 'created_at': now.isoformat(),
                                     'message': {'id': 'reply_1', 'role': 'company',
                                                 'author': {'type': 'agent'}, 'text': 'Hello from the company'}}
                        else:
                            event = {'id': 'event_2', 'type': 'authorization', 'created_at': now.isoformat(),
                                     'error': 'insufficient_scope', 'scope': 'orders'}
                        events = [event]
                    else:
                        events = []
                    data = {'conversation_id': 'cnv_1', 'cursor': f'cur_{index}', 'events': events,
                            'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'}
            encoded = json.dumps(data).encode()
            writer.write(f'HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {len(encoded)}\r\nConnection: close\r\n\r\n'.encode() + encoded)
            await writer.drain()
        except Exception as exc:
            errors.append(exc)
        finally:
            writer.close()
            await writer.wait_closed()

    async def run():
        server = await asyncio.start_server(company, '127.0.0.1', 0, ssl=server_ssl)
        local_port = server.sockets[0].getsockname()[1]

        class LocalBackend(httpcore.AsyncNetworkBackend):
            def __init__(self):
                self.backend = httpcore.AnyIOBackend()

            async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
                assert host == 'company.example' and port == 443
                return await self.backend.connect_tcp('127.0.0.1', local_port, timeout, local_address, socket_options)

            async def sleep(self, seconds):
                await self.backend.sleep(seconds)

        def local_client(**kwargs):
            transport = httpx.AsyncHTTPTransport(verify=client_ssl, trust_env=False)
            transport._pool._network_backend = LocalBackend()
            return httpx.AsyncClient(transport=transport, trust_env=False)

        async def local_resolution(host):
            assert host == 'company.example'
            return ['127.0.0.1']

        monkeypatch.setattr(poppy_agent, '_safe_client', local_client)
        monkeypatch.setattr(poppy_agent, '_resolve_addresses', local_resolution)
        try:
            async with SignedOutConversation('company.example', client_id='https://agent.example/agent.json',
                    pairwise_user_id='test-user', signer=Signer(identity, 'identity-key')) as conversation:
                first = await conversation.send('Hello', wait=wait, message_id='message_1')
                assert first.events[0]['message']['text'] == 'Hello from the company'
                assert first.events[0]['message']['role'] == 'company'
                assert first.events[0]['message']['author']['type'] == 'agent'
                assert (await conversation.read_events(wait=0)).events == []
                followup = await conversation.send('Follow up', wait=wait, message_id='message_2')
                assert followup.conversation_id == first.conversation_id
                assert followup.events[0]['error'] == 'insufficient_scope'
                assert (await conversation.read_events(wait=0)).events == []
            async with SignedOutConversation('company.example', client_id='https://agent.example/agent.json',
                    pairwise_user_id='test-user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'identity-key')) as invalid:
                with pytest.raises(ProtocolError) as error:
                    await invalid.send('Hello', wait=wait, message_id='invalid')
                assert (error.value.status_code, error.value.code) == (400, 'invalid_session')
        finally:
            server.close()
            await server.wait_closed()
            assert not errors, errors
        assert len(requests) == 4
        assert requests[0][2] == {'id': 'message_1', 'message': {'author': {'type': 'agent'}, 'text': 'Hello'}}
        assert requests[2][2] == {'id': 'message_2', 'message': {'author': {'type': 'agent'},
                                                              'text': 'Follow up', 'as_of_cursor': 'cur_1'}}
        assert len({r[3]['jti'] for r in requests}) == 4
        assert len({r[3]['sid'] for r in requests}) == 1

    asyncio.run(run())
