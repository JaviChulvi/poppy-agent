import asyncio
import hashlib
import json
import socket
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_agent.conversation import Signer
import poppy_agent.oauth as oauth
from poppy_hermes import auth
from poppy_hermes.loopback import DirectLoopback


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize('declined', [False, True])
def test_genuine_direct_flow_with_loopback_browser(monkeypatch, tmp_path, capsys, declined):
    port = free_port()
    client_id = 'https://agent.example/client.json'
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {}}, issuer_metadata={'issuer': 'https://merchant.example',
        'grant_types_supported': ['authorization_code', 'refresh_token'],
        'authorization_endpoint': 'https://merchant.example/authorize', 'token_endpoint': 'https://merchant.example/token'})
    instance = []
    class CapturedLoopback(DirectLoopback):
        async def open(self, port):
            await super().open(port)
            instance.append(self)
            return self
    monkeypatch.setattr(auth, 'DirectLoopback', CapturedLoopback)
    async def fake_fetch(http, url, policy):
        assert url == client_id
        return {'client_id': client_id, 'redirect_uris': ['http://127.0.0.1/callback']}, url
    monkeypatch.setattr(auth, '_fetch', fake_fetch)
    async def safe(_): pass
    monkeypatch.setattr(oauth, '_assert_safe_url', safe)
    monkeypatch.setattr(auth, '_assert_safe_url', safe)
    seen = []
    exchanges = []
    def token_handler(req):
        exchanges.append(req)
        body = parse_qs(req.content.decode())
        assert body['grant_type'] == ['authorization_code'] and body['code'] == ['fixture-code']
        assert body['redirect_uri'] == [f'http://127.0.0.1:{port}/callback']
        challenge = hashlib.sha256(body['code_verifier'][0].encode()).digest()
        import base64
        assert base64.urlsafe_b64encode(challenge).rstrip(b'=').decode() == seen[0]
        return httpx.Response(200, json={'access_token': 'fixture-access-secret', 'refresh_token': 'fixture-refresh-secret', 'token_type': 'Bearer', 'scope': 'read', 'expires_in': 120})
    monkeypatch.setattr(oauth, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(token_handler)))
    async def pairwise(_): return 'pairwise-user'
    monkeypatch.setattr('builtins.input', lambda _: 'OPEN')
    key = ec.generate_private_key(ec.SECP256R1())
    root = tmp_path
    path = root / 'credential.json'
    async def run():
        task = asyncio.create_task(auth._direct_sign_in(company, client_id, Signer(key, 'key'), pairwise, None, root, path, 'merchant.example', ['read'], port))
        while not instance or not instance[0].authorization_url:
            await asyncio.sleep(0)
        server = instance[0]
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as browser:
            unauthorized = await browser.get(server.redirect_uri + '?code=attacker')
            assert unauthorized.status_code == 400 and not task.done()
            launch = await browser.get(server.launch_url)
            assert launch.status_code == 302 and 'httponly' in launch.headers['set-cookie'].lower()
            values = parse_qs(urlsplit(launch.headers['location']).query)
            seen.append(values['code_challenge'][0])
            async with httpx.AsyncClient(trust_env=False) as other_browser:
                rejected = await other_browser.get(server.redirect_uri, params={'state': values['state'][0], 'iss': company.identifier, 'code': 'attacker-code'})
                assert rejected.status_code == 400 and not task.done()
            wrong_state = await browser.get(server.redirect_uri, params={'state': 'wrong', 'iss': company.identifier, 'error': 'access_denied'})
            assert wrong_state.status_code == 400 and not task.done()
            reply = {'error': 'access_denied'} if declined else {'code': 'fixture-code'}
            response = await browser.get(server.redirect_uri, params={'state': values['state'][0], 'iss': company.identifier, **reply})
            assert response.status_code == 200 and 'location' not in response.headers
            assert 'history.replaceState(null,"","/done")' in response.text
            assert 'script-src \'nonce-' in response.headers['content-security-policy']
            assert 'fixture-code' not in response.text and values['state'][0] not in response.text
            assert 'max-age=0' in response.headers['set-cookie'].lower()
            if declined:
                with pytest.raises(oauth.OAuthError, match='access_denied'):
                    await task
            else:
                await task
        if declined:
            assert not path.exists() and not exchanges
        else:
            saved = auth._read(path)
            assert saved['refresh_token'] == 'fixture-refresh-secret' and saved['user_id'] == 'pairwise-user'
            assert path.stat().st_mode & 0o077 == 0 and len(exchanges) == 1
    asyncio.run(run())
    output = capsys.readouterr().out
    assert ('Connected' in output) is not declined
    assert 'fixture-access-secret' not in output and 'fixture-refresh-secret' not in output and 'fixture-code' not in output


def test_loopback_refuses_wrong_host_and_repeated_launch():
    async def run():
        listener = await DirectLoopback().open(0)
        listener.authorization_url = 'https://issuer.example/authorize'
        try:
            async with httpx.AsyncClient(trust_env=False) as browser:
                result = await browser.get(listener.launch_url, headers={'Host': 'attacker.example'})
                assert result.status_code == 400 and not listener.opened
                assert (await browser.get(listener.launch_url)).status_code == 302
                assert (await browser.get(listener.launch_url)).status_code == 400
        finally:
            await listener.close()
    asyncio.run(run())


def test_unregistered_redirect_never_opens_issuer(monkeypatch, tmp_path):
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {}}, issuer_metadata={'issuer': 'https://merchant.example', 'grant_types_supported': ['authorization_code', 'refresh_token']})
    async def metadata(*args): return {'client_id': 'https://agent.example/client', 'redirect_uris': ['https://agent.example/other']}, None
    monkeypatch.setattr(auth, '_fetch', metadata)
    key = ec.generate_private_key(ec.SECP256R1())
    async def pairwise(_): return 'u'
    async def run():
        with pytest.raises(ValueError, match='redirect URI'):
            await auth._direct_sign_in(company, 'https://agent.example/client', Signer(key, 'k'), pairwise, None,
                                       tmp_path, tmp_path / 'credential', 'merchant.example', ['read'], free_port())
    asyncio.run(run())
    assert not (tmp_path / 'credential').exists()


def test_close_cancels_and_awaits_inflight_callback():
    async def run():
        listener = await DirectLoopback().open(0)
        listener.authorization_url = 'https://issuer.example/authorize'
        entered, cancelled = asyncio.Event(), asyncio.Event()
        async def complete(_):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        listener.complete = complete
        async with httpx.AsyncClient(trust_env=False) as browser:
            assert (await browser.get(listener.launch_url)).status_code == 302
            pending = asyncio.create_task(browser.get(listener.redirect_uri + '?state=fixture'))
            await asyncio.wait_for(entered.wait(), timeout=2)
            await listener.close()
            assert cancelled.is_set() and not listener.handlers and listener.callback.cancelled()
            await asyncio.gather(pending, return_exceptions=True)
    asyncio.run(run())


def test_denied_callback_returns_neutral_page_without_second_request():
    async def run():
        listener = await DirectLoopback().open(0)
        listener.authorization_url = 'https://issuer.example/authorize'
        async def complete(_):
            raise oauth.OAuthError('access_denied')
        listener.complete = complete
        try:
            async with httpx.AsyncClient(trust_env=False, follow_redirects=True) as browser:
                launch = await browser.get(listener.launch_url, follow_redirects=False)
                assert launch.status_code == 302
                response = await browser.get(listener.redirect_uri + '?state=fixture&error=access_denied')
                assert response.status_code == 200 and not response.history
                assert 'terminal for the result' in response.text and 'success' not in response.text.lower()
                with pytest.raises(oauth.OAuthError, match='access_denied'):
                    await listener.callback
        finally:
            await listener.close()
    asyncio.run(run())


def test_browser_disconnect_does_not_block_completion_or_shutdown():
    async def run():
        listener = await DirectLoopback().open(0)
        listener.authorization_url = 'https://issuer.example/authorize'
        async def complete(_): return 'fixture-result'
        listener.complete = complete
        try:
            async with httpx.AsyncClient(trust_env=False) as browser:
                assert (await browser.get(listener.launch_url)).status_code == 302
            reader, writer = await asyncio.open_connection('127.0.0.1', listener.port)
            request = (f'GET /callback?state=fixture HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\n'
                       f'Cookie: {listener.cookie_name}={listener.cookie}\r\n\r\n')
            writer.write(request.encode('ascii'))
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            assert await asyncio.wait_for(listener.callback, timeout=2) == 'fixture-result'
        finally:
            await asyncio.wait_for(listener.close(), timeout=2)
    asyncio.run(run())


def test_terminal_interrupt_cancels_token_exchange_without_saving(monkeypatch, tmp_path):
    port = free_port()
    client_id = 'https://agent.example/client.json'
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {}}, issuer_metadata={'issuer': 'https://merchant.example',
        'grant_types_supported': ['authorization_code', 'refresh_token'],
        'authorization_endpoint': 'https://merchant.example/authorize', 'token_endpoint': 'https://merchant.example/token'})
    instance = []
    class CapturedLoopback(DirectLoopback):
        async def open(self, port):
            await super().open(port)
            instance.append(self)
            return self
    monkeypatch.setattr(auth, 'DirectLoopback', CapturedLoopback)
    async def metadata(*args): return {'client_id': client_id, 'redirect_uris': ['http://127.0.0.1/callback']}, None
    async def safe(_): pass
    async def pairwise(_): return 'user'
    monkeypatch.setattr(auth, '_fetch', metadata)
    monkeypatch.setattr(auth, '_assert_safe_url', safe)
    monkeypatch.setattr(oauth, '_assert_safe_url', safe)
    monkeypatch.setattr('builtins.input', lambda _: 'OPEN')
    entered, stopped = asyncio.Event(), asyncio.Event()
    async def token_handler(req):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
    monkeypatch.setattr(oauth, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(token_handler)))
    path = tmp_path / 'credential.json'
    async def run():
        task = asyncio.create_task(auth._direct_sign_in(company, client_id, Signer(ec.generate_private_key(ec.SECP256R1()), 'k'),
                                   pairwise, None, tmp_path, path, 'merchant.example', ['read'], port))
        while not instance or not instance[0].authorization_url:
            await asyncio.sleep(0)
        server = instance[0]
        async with httpx.AsyncClient(trust_env=False) as browser:
            launch = await browser.get(server.launch_url)
            values = parse_qs(urlsplit(launch.headers['location']).query)
            callback = asyncio.create_task(browser.get(server.redirect_uri, params={'state': values['state'][0], 'iss': company.identifier, 'code': 'fixture-code'}))
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2)
            assert stopped.is_set() and not server.handlers and not path.exists()
            await asyncio.gather(callback, return_exceptions=True)
    asyncio.run(run())
