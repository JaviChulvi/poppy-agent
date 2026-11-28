"""Single-use loopback browser binding for an operator's Direct Sign-In."""
import asyncio
import secrets
from http.cookies import CookieError, SimpleCookie
from urllib.parse import urlsplit
from poppy_agent.oauth import OAuthError


class DirectLoopback:
    def __init__(self):
        self.ticket = secrets.token_urlsafe(32)
        self.cookie_name = 'poppy_' + secrets.token_hex(12)
        self.cookie = secrets.token_urlsafe(32)
        self.authorization_url = None
        self.opened = False
        self.claimed = False
        self.complete = None
        self.handlers = set()
        self.callback = asyncio.get_running_loop().create_future()

    async def open(self, port):
        self.server = await asyncio.start_server(self._accept, '127.0.0.1', port, limit=16384)
        self.port = self.server.sockets[0].getsockname()[1]
        self.redirect_uri = f'http://127.0.0.1:{self.port}/callback'
        return self

    @property
    def launch_url(self):
        return f'http://127.0.0.1:{self.port}/start/{self.ticket}'

    async def close(self):
        self.server.close()
        handlers = list(self.handlers)
        for handler in handlers:
            handler.cancel()
        if handlers:
            await asyncio.gather(*handlers, return_exceptions=True)
        await self.server.wait_closed()
        if not self.callback.done():
            self.callback.cancel()

    def _accept(self, reader, writer):
        task = asyncio.create_task(self._handle(reader, writer))
        self.handlers.add(task)
        def finished(done):
            writer.close()
            self.handlers.discard(done)
            if (not done.cancelled() and (error := done.exception()) is not None
                    and not isinstance(error, ConnectionError) and not self.callback.done()):
                self.callback.set_exception(error)
        task.add_done_callback(finished)

    async def _handle(self, reader, writer):
        completion = None
        try:
            raw = await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), 5)
            lines = raw.decode('iso-8859-1').split('\r\n')
            method, target, version = lines[0].split(' ')
            headers = {}
            for line in lines[1:]:
                if not line:
                    continue
                name, value = line.split(':', 1)
                name = name.lower()
                if name in headers:
                    raise ValueError('duplicate header')
                headers[name] = value.strip()
            if (method != 'GET' or version not in ('HTTP/1.0', 'HTTP/1.1')
                    or headers.get('host') != f'127.0.0.1:{self.port}' or not target.startswith('/')
                    or target.startswith('//') or len(target) > 8192):
                raise ValueError('invalid request')
            path = urlsplit(target)
            extra = []
            content_type = 'text/plain; charset=utf-8'
            policy = "default-src 'none'"
            if path.path == '/start/' + self.ticket and not path.query and not self.opened and self.authorization_url:
                self.opened = True
                location = self.authorization_url
                if '\r' in location or '\n' in location:
                    raise ValueError('invalid authorization URL')
                extra = [('Location', location), ('Set-Cookie', f'{self.cookie_name}={self.cookie}; HttpOnly; SameSite=Lax; Path=/; Max-Age=180')]
                status, body = '302 Found', b'Continue in your browser.'
            elif path.path == '/callback' and self.opened and not self.claimed and not self.callback.done() and self.complete:
                cookies = SimpleCookie()
                cookies.load(headers.get('cookie', ''))
                proof = cookies.get(self.cookie_name)
                if proof is None or not secrets.compare_digest(proof.value, self.cookie):
                    raise ValueError('browser binding missing')
                self.claimed = True
                callback_url = self.redirect_uri + ('?' + path.query if path.query else '')
                try:
                    result = await self.complete(callback_url)
                except OAuthError as exc:
                    if exc.code == 'invalid_authorization_response':
                        self.claimed = False
                        raise ValueError('invalid callback') from None
                    completion = (False, exc)
                except Exception as exc:
                    completion = (False, exc)
                else:
                    completion = (True, result)
                extra = [('Set-Cookie', f'{self.cookie_name}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0')]
                nonce = secrets.token_urlsafe(24)
                content_type = 'text/html; charset=utf-8'
                policy = f"default-src 'none'; script-src 'nonce-{nonce}'"
                status = '200 OK'
                body = (f'<!doctype html><meta charset="utf-8"><title>Return to terminal</title>'
                        f'<script nonce="{nonce}">history.replaceState(null,"","/done")</script>'
                        '<p>Return to your terminal for the result.</p>').encode('ascii')
            else:
                raise ValueError('unknown request')
            lines = [f'HTTP/1.1 {status}', 'Content-Type: ' + content_type,
                     'Cache-Control: no-store', 'Referrer-Policy: no-referrer',
                     'Content-Security-Policy: ' + policy, 'Connection: close',
                     f'Content-Length: {len(body)}']
            lines.extend(f'{key}: {value}' for key, value in extra)
            writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode('ascii') + body)
            await writer.drain()
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, UnicodeError, ValueError, CookieError):
            writer.write(b'HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            await writer.drain()
        finally:
            if completion is not None and not self.callback.done():
                (self.callback.set_result if completion[0] else self.callback.set_exception)(completion[1])
            writer.close()
            await writer.wait_closed()
