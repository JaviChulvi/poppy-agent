import asyncio
import hashlib
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_hermes import auth
from poppy_hermes.loopback import DirectLoopback

import poppy_agent.oauth as oauth
from poppy_agent.conversation import Signer


class _EphemeralLoopback(DirectLoopback):
    """Bind atomically to port 0 instead of probing a free port (avoids TOCTOU races)."""

    def __init__(self, captured: list[DirectLoopback] | None = None):
        super().__init__()
        self._captured = captured

    async def open(self, port: int) -> DirectLoopback:
        assert port == 8765
        await super().open(0)
        if self._captured is not None:
            self._captured.append(self)
        return self


async def _wait_for_loopback(
    task: asyncio.Task, instance: list[DirectLoopback], attr: str
) -> DirectLoopback:
    for _ in range(200):
        if task.done():
            task.result()
            raise AssertionError("direct sign-in task finished before loopback became ready")
        if instance and getattr(instance[0], attr) is not None:
            return instance[0]
        await asyncio.sleep(0.01)
    raise TimeoutError(f"Timed out waiting for loopback.{attr}")


@pytest.mark.parametrize('declined', [False, True])
def test_genuine_direct_flow_with_loopback_browser(monkeypatch, tmp_path, capsys, declined):
    client_id = 'https://agent.example/client.json'
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {}}, issuer_metadata={'issuer': 'https://merchant.example',
        'grant_types_supported': ['authorization_code', 'refresh_token'],
        'authorization_endpoint': 'https://merchant.example/authorize', 'token_endpoint': 'https://merchant.example/token'})
    instance: list[DirectLoopback] = []
    monkeypatch.setattr(auth, 'DirectLoopback', lambda: _EphemeralLoopback(instance))
    async def fake_meta(url, *, authorize_url=None):
        assert url == client_id
        return {'client_id': client_id, 'redirect_uris': ['http://127.0.0.1/callback']}
    monkeypatch.setattr(auth, 'fetch_client_metadata', fake_meta)
    async def safe(_): pass
    monkeypatch.setattr(oauth, '_assert_safe_url', safe)
    seen = []
    exchanges = []
    def token_handler(req):
        exchanges.append(req)
        body = parse_qs(req.content.decode())
        assert body['grant_type'] == ['authorization_code'] and body['code'] == ['fixture-code']
        assert body['redirect_uri'] == [f'http://127.0.0.1:{instance[0].port}/callback']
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
        task = asyncio.create_task(auth._direct_sign_in(company, client_id, Signer(key, 'key'), None, ['read'], 8765))
        server = await _wait_for_loopback(task, instance, 'authorization_url')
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
                tokens, _ = await task
                assert tokens.refresh_token == 'fixture-refresh-secret'
        if declined:
            assert not path.exists() and not exchanges
        else:
            assert not path.exists() and len(exchanges) == 1
    asyncio.run(run())
    output = capsys.readouterr().out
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
    monkeypatch.setattr(auth, 'DirectLoopback', _EphemeralLoopback)
    async def metadata(*args, **kwargs): return {'client_id': 'https://agent.example/client', 'redirect_uris': ['https://agent.example/other']}
    monkeypatch.setattr(auth, 'fetch_client_metadata', metadata)
    key = ec.generate_private_key(ec.SECP256R1())
    async def pairwise(_): return 'u'
    async def run():
        with pytest.raises(ValueError, match='redirect URI'):
            await auth._direct_sign_in(company, 'https://agent.example/client', Signer(key, 'k'), None, ['read'], 8765)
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
            _reader, writer = await asyncio.open_connection('127.0.0.1', listener.port)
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
    client_id = 'https://agent.example/client.json'
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {}}, issuer_metadata={'issuer': 'https://merchant.example',
        'grant_types_supported': ['authorization_code', 'refresh_token'],
        'authorization_endpoint': 'https://merchant.example/authorize', 'token_endpoint': 'https://merchant.example/token'})
    instance: list[DirectLoopback] = []
    monkeypatch.setattr(auth, 'DirectLoopback', lambda: _EphemeralLoopback(instance))
    async def metadata(*args, **kwargs): return {'client_id': client_id, 'redirect_uris': ['http://127.0.0.1/callback']}
    async def safe(_): pass
    async def pairwise(_): return 'user'
    monkeypatch.setattr(auth, 'fetch_client_metadata', metadata)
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
                                   None, ['read'], 8765))
        server = await _wait_for_loopback(task, instance, 'authorization_url')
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


@pytest.mark.parametrize('par_fails', [False, True])
def test_par_is_pushed_lazily_on_browser_launch_with_full_callback_window(monkeypatch, par_fails):
    client_id = 'https://agent.example/client.json'
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {}}, issuer_metadata={'issuer': 'https://merchant.example',
        'grant_types_supported': ['authorization_code', 'refresh_token'],
        'authorization_endpoint': 'https://merchant.example/authorize',
        'pushed_authorization_request_endpoint': 'https://merchant.example/par',
        'token_endpoint': 'https://merchant.example/token'})
    instance: list[DirectLoopback] = []
    monkeypatch.setattr(auth, 'DirectLoopback', lambda: _EphemeralLoopback(instance))
    async def fake_meta(url, *, authorize_url=None):
        return {'client_id': client_id, 'redirect_uris': ['http://127.0.0.1/callback']}
    monkeypatch.setattr(auth, 'fetch_client_metadata', fake_meta)
    async def safe(_): pass
    monkeypatch.setattr(oauth, '_assert_safe_url', safe)
    monkeypatch.setattr('builtins.input', lambda _: 'OPEN')
    par_calls = []
    captured_state = []
    waits = []
    real_wait_for = asyncio.wait_for
    async def record_wait_for(aw, timeout=None):
        if instance and aw in (instance[0].launched, instance[0].callback):
            waits.append(('launched' if aw is instance[0].launched else 'callback', timeout))
        return await real_wait_for(aw, timeout=timeout)
    monkeypatch.setattr(auth.asyncio, 'wait_for', record_wait_for)
    def handler(req):
        body = parse_qs(req.content.decode())
        if req.url.path == '/par':
            par_calls.append(body)
            if par_fails:
                return httpx.Response(400, json={'error': 'invalid_client'})
            captured_state.append(body['state'][0])
            return httpx.Response(201, json={'request_uri': 'urn:par:fresh', 'expires_in': 1})
        return httpx.Response(200, json={'access_token': 'a1', 'refresh_token': 'r1', 'token_type': 'Bearer', 'scope': 'read', 'expires_in': 120})
    monkeypatch.setattr(oauth, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    key = ec.generate_private_key(ec.SECP256R1())
    async def run():
        task = asyncio.create_task(auth._direct_sign_in(company, client_id, Signer(key, 'key'), None, ['read'], 8765))
        server = await _wait_for_loopback(task, instance, 'start')
        assert not par_calls
        assert not server.launched.done() and not server.callback.done()
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as browser:
            launch = await browser.get(server.launch_url)
            assert len(par_calls) == 1
            if par_fails:
                assert launch.status_code == 400
                with pytest.raises(oauth.OAuthError, match='invalid_client'):
                    await task
                return
            assert launch.status_code == 302 and server.launched.done() and not server.callback.done()
            assert parse_qs(urlsplit(launch.headers['location']).query)['request_uri'] == ['urn:par:fresh']
            response = await browser.get(server.redirect_uri, params={'state': captured_state[0], 'iss': company.identifier, 'code': 'c'})
            assert response.status_code == 200
            tokens, _ = await task
            assert tokens.refresh_token == 'r1'
    asyncio.run(run())
    assert waits == [('launched', 180), ('callback', 180)]


@pytest.mark.parametrize('case,expected_exc,match', [
    ('disabled', oauth.OAuthError, 'sign_in_disabled'),
    ('no_auth_code', oauth.OAuthError, 'direct_sign_in_unavailable'),
    ('invalid_scope', ValueError, 'scope'),
    ('offline_only', ValueError, 'scope'),
])
def test_par_preflight_rejects_before_launch_url_or_par_call(monkeypatch, capsys, case, expected_exc, match):
    client_id = 'https://agent.example/client.json'
    company = SimpleNamespace(identifier='https://merchant.example', organization={'name': 'Merchant', 'domain': 'merchant.example'},
        document={'auth': {'disabled': case == 'disabled'}},
        issuer_metadata={'issuer': 'https://merchant.example',
        'grant_types_supported': ['refresh_token'] if case == 'no_auth_code' else ['authorization_code', 'refresh_token'],
        'authorization_endpoint': 'https://merchant.example/authorize',
        'pushed_authorization_request_endpoint': 'https://merchant.example/par',
        'token_endpoint': 'https://merchant.example/token'})
    monkeypatch.setattr(auth, 'DirectLoopback', _EphemeralLoopback)
    async def fake_meta(url, *, authorize_url=None):
        return {'client_id': client_id, 'redirect_uris': ['http://127.0.0.1/callback']}
    monkeypatch.setattr(auth, 'fetch_client_metadata', fake_meta)
    monkeypatch.setattr('builtins.input', lambda _: 'OPEN')
    monkeypatch.setattr(oauth, '_safe_client', lambda **kw: httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: pytest.fail('PAR endpoint must not be contacted'))))
    scopes = ['bad scope'] if case == 'invalid_scope' else ['offline_access'] if case == 'offline_only' else ['read']
    key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(expected_exc, match=match):
        asyncio.run(auth._direct_sign_in(company, client_id, Signer(key, 'key'), None, scopes, 8765))
    assert 'Open this local URL' not in capsys.readouterr().out


def test_loopback_allows_benign_duplicate_headers_and_rejects_duplicate_host_cookie_or_framing():
    async def run():
        listener = await DirectLoopback().open(0)
        listener.authorization_url = 'https://issuer.example/authorize'
        async def complete(_): return 'ok'
        listener.complete = complete
        try:
            async def raw_get(raw_request):
                reader, writer = await asyncio.open_connection('127.0.0.1', listener.port)
                writer.write(raw_request.encode('iso-8859-1'))
                await writer.drain()
                reply = await reader.read(4096)
                writer.close()
                await writer.wait_closed()
                return reply.decode('ascii', errors='replace')
            for bad_headers in (
                f'Host: 127.0.0.1:{listener.port}\r\nHost: 127.0.0.1:{listener.port}',
                f'Host: 127.0.0.1:{listener.port}\r\nContent-Length: 0\r\nContent-Length: 1',
                f'Host: 127.0.0.1:{listener.port}\r\nContent-Length: 0\r\nContent-Length: 0',
                f'Host: 127.0.0.1:{listener.port}\r\nContent-Length: 5',
                f'Host: 127.0.0.1:{listener.port}\r\nContent-Length: 0\x0b',
                f'Host: 127.0.0.1:{listener.port}\r\nContent-Length: 0\xa0',
                f'Host: 127.0.0.1:{listener.port}\r\nTransfer-Encoding: chunked',
                f'Host: 127.0.0.1:{listener.port}\r\nBad Name: x',
            ):
                reply = await raw_get(f'GET /start/{listener.ticket} HTTP/1.1\r\n{bad_headers}\r\n\r\n')
                assert reply.startswith('HTTP/1.1 400') and not listener.opened
            benign_dup = await raw_get(f'GET /start/{listener.ticket} HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\nAccept: text/html\r\nAccept: */*\r\nContent-Length: 0\t\r\n\r\n')
            assert benign_dup.startswith('HTTP/1.1 302') and listener.opened
            dup_cookie = await raw_get(f'GET /callback?state=s HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\nCookie: {listener.cookie_name}={listener.cookie}\r\nCookie: other=1\r\n\r\n')
            assert dup_cookie.startswith('HTTP/1.1 400') and not listener.claimed
            ok_cb = await raw_get(f'GET /callback?state=s HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\nCache-Control: no-cache\r\nCache-Control: max-age=0\r\nCookie: {listener.cookie_name}={listener.cookie}\r\n\r\n')
            assert ok_cb.startswith('HTTP/1.1 200')
            assert await asyncio.wait_for(listener.callback, timeout=2) == 'ok'
        finally:
            await listener.close()
    asyncio.run(run())


@pytest.mark.parametrize('failure', ['disconnect', 'non_ascii'])
def test_loopback_resolves_futures_if_redirect_fails_after_consuming_ticket(failure):
    async def run():
        listener = DirectLoopback()
        listener.port = 9999
        listener.authorization_url = 'https://issuer.example/caf\u00e9' if failure == 'non_ascii' else 'https://issuer.example/authorize'
        raw = f'GET /start/{listener.ticket} HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n'.encode('iso-8859-1')
        class FakeReader:
            async def readuntil(self, sep): return raw
        class FakeWriter:
            def __init__(self): self.buf = bytearray()
            def write(self, data): self.buf.extend(data)
            async def drain(self):
                if failure == 'disconnect':
                    raise ConnectionResetError('peer closed')
            def close(self): pass
            async def wait_closed(self): pass
        writer = FakeWriter()
        if failure == 'disconnect':
            with pytest.raises(ConnectionResetError):
                await listener._handle(FakeReader(), writer)
        else:
            await listener._handle(FakeReader(), writer)
            assert writer.buf.startswith(b'HTTP/1.1 400')
        assert listener.opened and listener.launched.done() and listener.callback.done()
        with pytest.raises(ConnectionResetError if failure == 'disconnect' else ValueError):
            await listener.callback
    asyncio.run(run())


def test_loopback_ignores_malformed_sibling_cookies_rejects_dup_cookie_and_non_ascii_ticket():
    async def run():
        listener = await DirectLoopback().open(0)
        listener.authorization_url = 'https://issuer.example/authorize'
        async def complete(_): return 'ok'
        listener.complete = complete
        try:
            async def raw_get(raw_request):
                reader, writer = await asyncio.open_connection('127.0.0.1', listener.port)
                writer.write(raw_request.encode('iso-8859-1'))
                await writer.drain()
                reply = await reader.read(4096)
                writer.close()
                await writer.wait_closed()
                return reply.decode('ascii', errors='replace')
            non_ascii = await raw_get(f'GET /start/caf\xe9 HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\n\r\n')
            assert non_ascii.startswith('HTTP/1.1 400') and not listener.opened
            assert (await raw_get(f'GET /start/{listener.ticket} HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\n\r\n')).startswith('HTTP/1.1 302')
            dup_in_header = await raw_get(
                f'GET /callback?state=s HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\n'
                f'Cookie: {listener.cookie_name}={listener.cookie}; {listener.cookie_name}=other\r\n\r\n'
            )
            assert dup_in_header.startswith('HTTP/1.1 400') and not listener.claimed
            ok = await raw_get(
                f'GET /callback?state=s HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\n'
                f'Cookie: bad[cookie]=val[1]; other="unterminated; {listener.cookie_name}={listener.cookie}\r\n\r\n'
            )
            assert ok.startswith('HTTP/1.1 200')
            assert await asyncio.wait_for(listener.callback, timeout=2) == 'ok'
        finally:
            await listener.close()
    asyncio.run(run())


def test_auth_cli_subparsers_reject_invalid_flags_and_accept_all_actions(monkeypatch):
    parser = auth._build_parser()
    assert parser.parse_args(['status', 'example.com']).action == 'status'
    assert parser.parse_args(['direct-sign-in', 'example.com', '--port', '8765', '--scope', 'orders:read']).port == 8765
    assert parser.parse_args(['disconnect', 'example.com', '--same-account', 'other.example']).same_account == ['other.example']
    assert parser.parse_args(['continue-conversation', 'example.com', '--reference', 'abc', '--direct', 'open']).direct == 'open'
    assert parser.parse_args(['direct-sign-in', 'example.com']).port is None
    with pytest.raises(SystemExit) as bad_flag:
        parser.parse_args(['status', 'example.com', '--replace'])
    assert bad_flag.value.code == 2
    with pytest.raises(SystemExit) as bad_port:
        parser.parse_args(['forget', 'example.com', '--port', '8765'])
    assert bad_port.value.code == 2
    # Missing --port for direct-sign-in still reaches run() validation with exit code 1
    import sys as _sys
    monkeypatch.setattr(auth.os, 'isatty', lambda _fd: True)
    monkeypatch.setattr(_sys, 'argv', ['poppy-hermes-auth', 'direct-sign-in', 'example.com', '--scope', 'orders:read'])
    monkeypatch.setattr(auth, 'run', lambda *a, **kw: (_ for _ in ()).throw(ValueError('An explicit loopback port is required')))
    with pytest.raises(SystemExit) as missing_port:
        auth.main()
    assert missing_port.value.code == 1


def test_loopback_drain_timeout_does_not_write_second_400_and_close_timeout_aborts_transport(monkeypatch):
    async def run():
        listener = DirectLoopback()
        listener.port = 9999
        listener.authorization_url = 'https://issuer.example/authorize'
        raw = f'GET /start/{listener.ticket} HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n'.encode('iso-8859-1')

        class FakeReader:
            async def readuntil(self, sep):
                return raw

        class FakeTransport:
            def __init__(self):
                self.aborted = False

            def abort(self):
                self.aborted = True

        class StalledWriter:
            def __init__(self):
                self.writes = []
                self.transport = FakeTransport()
                self.closed = False

            def write(self, data):
                self.writes.append(data)

            async def drain(self):
                raise asyncio.TimeoutError()

            def close(self):
                self.closed = True

            async def wait_closed(self):
                raise asyncio.TimeoutError()

        writer = StalledWriter()
        await listener._handle(FakeReader(), writer)
        # Must NOT append a second HTTP 400 response after 302 write timed out
        assert len(writer.writes) == 1 and writer.writes[0].startswith(b'HTTP/1.1 302 Found')
        assert writer.closed is True and writer.transport.aborted is True
        assert listener.launched.done() and listener.callback.done()
        with pytest.raises(asyncio.TimeoutError):
            await listener.callback

    asyncio.run(run())
