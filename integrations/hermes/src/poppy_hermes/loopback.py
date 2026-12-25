"""Single-use loopback browser binding for an operator's Direct Sign-In."""
from __future__ import annotations

import asyncio
import re
import secrets
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from poppy_agent.oauth import OAuthError

__all__ = ["DirectLoopback"]

_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def _cookie_value(header: str, name: str) -> str | None:
    """Extract a single RFC 6265 cookie by exact name, ignoring unrelated cookies and rejecting duplicates."""
    found: str | None = None
    for part in header.split(';'):
        key, sep, val = part.partition('=')
        if not sep:
            continue
        if key.strip(' \t') != name:
            continue
        if found is not None:
            return None
        found = val.strip(' \t')
    return found


class DirectLoopback:
    def __init__(self) -> None:
        self.ticket = secrets.token_urlsafe(32)
        self.cookie_name = 'poppy_' + secrets.token_hex(12)
        self.cookie = secrets.token_urlsafe(32)
        self.authorization_url: str | None = None
        self.start: Callable[[], Awaitable[str]] | None = None
        self.opened = False
        self.claimed = False
        self.complete: Callable[[str], Awaitable[Any]] | None = None
        self.handlers: set[asyncio.Task[None]] = set()
        loop = asyncio.get_running_loop()
        self.launched: asyncio.Future[None] = loop.create_future()
        self.callback: asyncio.Future[Any] = loop.create_future()

    async def open(self, port: int) -> DirectLoopback:
        self.server = await asyncio.start_server(self._accept, '127.0.0.1', port, limit=16384)
        self.port = self.server.sockets[0].getsockname()[1]
        self.redirect_uri = f'http://127.0.0.1:{self.port}/callback'
        return self

    @property
    def launch_url(self) -> str:
        return f'http://127.0.0.1:{self.port}/start/{self.ticket}'

    async def close(self) -> None:
        self.server.close()
        handlers = list(self.handlers)
        for handler in handlers:
            handler.cancel()
        if handlers:
            await asyncio.gather(*handlers, return_exceptions=True)
        await self.server.wait_closed()
        if not self.launched.done():
            self.launched.cancel()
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
        launch_consumed = False
        status = None
        response_bytes = None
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
                if not _HEADER_NAME.fullmatch(name):
                    raise ValueError('invalid header')
                if name == 'transfer-encoding':
                    raise ValueError('unexpected transfer-encoding')
                if name == 'content-length':
                    if name in headers or value.strip(' \t') != '0':
                        raise ValueError('invalid content-length')
                    headers[name] = '0'
                elif name in ('host', 'cookie'):
                    if name in headers:
                        raise ValueError('duplicate header')
                    headers[name] = value.strip(' \t')
            if (method != 'GET' or version not in ('HTTP/1.0', 'HTTP/1.1')
                    or headers.get('host') != f'127.0.0.1:{self.port}' or not target.startswith('/')
                    or target.startswith('//') or len(target) > 8192):
                raise ValueError('invalid request')
            path = urlsplit(target)
            extra = []
            content_type = 'text/plain; charset=utf-8'
            policy = "default-src 'none'"
            if (secrets.compare_digest(path.path.encode('utf-8'), ('/start/' + self.ticket).encode('ascii'))
                    and not path.query and not self.opened and (self.authorization_url or self.start)):
                self.opened = launch_consumed = True
                if self.authorization_url is None:
                    start_fn = self.start
                    if start_fn is None:
                        raise ValueError('start unavailable')
                    try:
                        location = await start_fn()
                    except Exception as exc:
                        completion = (False, exc)
                        raise ValueError('start failed') from None
                    if not isinstance(location, str) or not location or not location.isascii() or '\r' in location or '\n' in location:
                        completion = (False, ValueError('Invalid authorization URL'))
                        raise ValueError('invalid authorization URL')
                    self.authorization_url = location
                else:
                    location = self.authorization_url
                    if not isinstance(location, str) or not location or not location.isascii() or '\r' in location or '\n' in location:
                        completion = (False, ValueError('Invalid authorization URL'))
                        raise ValueError('invalid authorization URL')
                extra = [('Location', location), ('Set-Cookie', f'{self.cookie_name}={self.cookie}; HttpOnly; SameSite=Lax; Path=/; Max-Age=180')]
                status, body = '302 Found', b'Continue in your browser.'
            elif path.path == '/callback' and self.opened and not self.claimed and not self.callback.done() and self.complete:
                proof = _cookie_value(headers.get('cookie', ''), self.cookie_name)
                if proof is None or not secrets.compare_digest(proof.encode('utf-8'), self.cookie.encode('ascii')):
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
            response_bytes = ('\r\n'.join(lines) + '\r\n\r\n').encode('ascii') + body
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, UnicodeError, ValueError) as exc:
            if launch_consumed and completion is None and not self.launched.done():
                completion = (False, exc)
            try:
                writer.write(b'HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
                await asyncio.wait_for(writer.drain(), 5)
            except (OSError, asyncio.TimeoutError):
                pass
        except Exception as exc:
            if launch_consumed and completion is None and not self.launched.done():
                completion = (False, exc)
            raise
        else:
            try:
                writer.write(response_bytes)
                await asyncio.wait_for(writer.drain(), 5)
            except asyncio.TimeoutError as exc:
                if launch_consumed and completion is None and not self.launched.done():
                    completion = (False, exc)
            except Exception as exc:
                if launch_consumed and completion is None and not self.launched.done():
                    completion = (False, exc)
                raise
            else:
                if status == '302 Found' and not self.launched.done():
                    self.launched.set_result(None)
        finally:
            if completion is not None:
                if not self.launched.done():
                    self.launched.set_result(None)
                if not self.callback.done():
                    (self.callback.set_result if completion[0] else self.callback.set_exception)(completion[1])
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), 2)
            except asyncio.TimeoutError:
                if writer.transport is not None:
                    writer.transport.abort()
            except OSError:
                pass
            except BaseException:
                if writer.transport is not None:
                    writer.transport.abort()
                raise
