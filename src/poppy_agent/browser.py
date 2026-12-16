"""Host-only browser join for an agent-controlled browser.

The host's browser adapter is trusted infrastructure, never a model tool. It must
perform the navigation, extract the code and submit the form in the same private
browser context and document; see ``join_browser`` for the required contract.
"""
from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from . import _assert_safe_url
from .conversation import ProtocolError
from .session import SignedOutSession


class BrowserJoinPage(Protocol):
    """Single-document page returned by ``BrowserJoin.open_join``."""

    @property
    def url(self) -> str: ...
    async def read_code(self) -> str: ...
    async def submit(self) -> Any: ...
    async def aclose(self) -> None: ...


class BrowserJoin(Protocol):
    """Host-owned browser adapter protocol for ``join_browser``."""

    async def open_join(self, endpoint: str) -> BrowserJoinPage: ...
    async def discard(self) -> None: ...


class BrowserJoinError(Exception):
    """Sanitized browser join failure; never includes the one-time code."""


async def _browser_call(fn, *args):
    try:
        return await fn(*args)
    except asyncio.CancelledError:
        raise
    except Exception:
        raise BrowserJoinError('Browser operation failed') from None


def _browser_url(page):
    try:
        return page.url
    except Exception:
        raise BrowserJoinError('Browser operation failed') from None


async def join_browser(
    session: SignedOutSession,
    browser: BrowserJoin,
    *,
    tokens: Any | None = None,
    authorize_account: Callable[[str, frozenset[str]], bool] | None = None,
    allow_unscoped: bool = False,
) -> None:
    """Join an agent-controlled browser to this session (signed out, or signed in with ``tokens``).

    ``browser`` is explicitly trusted host infrastructure, never model-provided
    data or a user's signed-in browser. This function never returns the one-time
    code, browser cookie, access token, or Session JWT.

    When ``tokens`` is provided, the token must match this session, carry the
    ``poppy:browser-sign-in`` scope, match the endpoint's verified OAuth
    resource, and be explicitly approved via ``authorize_account``. If the
    company advertises ``web.unscoped: true``, ``allow_unscoped=True`` is also
    required.

    Required adapter contract (enforced by the host, not the SDK):
    - ``open_join(endpoint)`` opens a top-level navigation to that exact URL in a
      fresh, private agent-controlled browser context and returns a page with
      ``url``, ``read_code()``, ``submit()``, and ``aclose()`` sharing one
      document and cookie jar.
    - ``read_code()`` reads the single hidden ``code`` field from the original
      company form; ``submit()`` submits that original form from the same
      document/context to the advertised endpoint and confirms success.
    - Enforce public HTTPS destinations at connection time (including DNS
      rebinding protection) for navigation, redirects, subresources, and
      subsequent requests; block model access, logs, traces, or screenshots of
      the code.
    - ``discard()`` destroys the entire browser context on any failed or
      interrupted join; never reuse a discarded context.
    """
    if tokens is None and authorize_account is not None:
        raise ValueError('authorize_account requires tokens')
    if tokens is not None:
        from .oauth import OAuthError, Tokens, _resource_for_server, _scopes
        if not isinstance(tokens, Tokens) or not callable(authorize_account):
            raise ValueError('Signed-in browser join requires valid tokens and host authorization')
    async with contextlib.AsyncExitStack() as stack:
        if tokens is not None:
            await stack.enter_async_context(tokens._refresh_lock)
        await stack.enter_async_context(session._lock)
        if session._coverage_sid != session.sid:
            raise ProtocolError('Task coverage must be checked for this session', code='coverage_required')
        web = session.company.document.get('web')
        if not isinstance(web, dict) or web.get('disabled') is True:
            raise BrowserJoinError('Browser join is not available')
        endpoint = web.get('browser_session_endpoint')
        if not isinstance(endpoint, str):
            raise BrowserJoinError('Browser join is not advertised')
        try:
            endpoint = str(httpx.URL(endpoint))
            parts = urlsplit(endpoint)
            if not parts.path:
                endpoint += '/'
                parts = urlsplit(endpoint)
            if parts.query or parts.fragment:
                raise ValueError
            await _assert_safe_url(endpoint)
            cross_host = not parts.hostname or parts.hostname.lower().rstrip('.') != session.company_host
            if cross_host:
                if session.authorize_destination is None:
                    raise ValueError
                from . import _authorize_url
                await _authorize_url(endpoint, session.authorize_destination)
        except (ValueError, TypeError):
            raise BrowserJoinError('Browser join endpoint is not authorized') from None
        authorize_url = endpoint.rstrip('/') + '/authorize'
        validate_binding = None
        if tokens is not None:
            if session.selected_version == '0.4':
                raise ValueError('Signed-in browser join requires Poppy 1.x')
            if web.get('unscoped') is True and allow_unscoped is not True:
                raise ValueError('Unscoped browser sign-in requires explicit allow_unscoped=True')
            if (tokens.issuer != session.company.identifier or tokens.client_id != session.client_id
                    or not tokens.user_id or tokens.user_id != session.user_id
                    or tokens.refresh_status != 'ready'
                    or not isinstance(tokens.access_token, str) or not tokens.access_token
                    or not isinstance(tokens.token_type, str) or tokens.token_type.lower() not in ('bearer', 'dpop')
                    or (tokens.token_type.lower() == 'dpop' and tokens.dpop_key is None)
                    or not isinstance(tokens.scopes, (set, frozenset))
                    or not isinstance(tokens.grant_scopes, (set, frozenset))):
                raise ValueError('Credentials or browser sign-in scope do not match this session')
            token_scopes = _scopes(tokens.scopes)
            grant_scopes = _scopes(tokens.grant_scopes)
            if 'poppy:browser-sign-in' not in token_scopes or not token_scopes <= grant_scopes:
                raise ValueError('Credentials or browser sign-in scope do not match this session')
            def _binding():
                if not isinstance(tokens.scopes, (set, frozenset)) or not isinstance(tokens.grant_scopes, (set, frozenset)):
                    return None
                return (tokens.access_token, tokens.token_type, tokens.dpop_key, frozenset(tokens.scopes),
                        frozenset(tokens.grant_scopes), tokens.issuer, tokens.client_id, tokens.user_id,
                        tokens.resource, tokens.refresh_status, session.company.identifier,
                        session.client_id, session.user_id, session.sid)
            expected_binding = _binding()
            def validate_binding():
                if _binding() != expected_binding:
                    raise ProtocolError('Account binding changed', code='account_preflight_failed')
            if cross_host:
                from . import _authorize_url
                metadata_url = f'{parts.scheme}://{parts.netloc}/.well-known/oauth-protected-resource' + parts.path
                try:
                    await _authorize_url(metadata_url, session.authorize_destination)
                except (ValueError, TypeError):
                    raise BrowserJoinError('Browser join metadata destination is not authorized') from None
            try:
                resource = await _resource_for_server(endpoint, session.company_host, session.company.identifier)
            except OAuthError as exc:
                raise BrowserJoinError('Browser join resource is not verified') from exc
            validate_binding()
            if tokens.resource != resource:
                raise ValueError('Account token is for a different resource')
            if authorize_account is None:
                raise ValueError('Signed-in browser join requires valid tokens and host authorization')
            approved = await asyncio.to_thread(authorize_account, authorize_url, token_scopes)
            if approved is not True:
                raise BrowserJoinError('Signed-in browser join was not authorized')
            validate_binding()
        page = None
        try:
            # Browser.open_join must use a top-level navigation to this exact endpoint,
            # never a URL, code or page chosen by the model or another browser.
            page = await _browser_call(browser.open_join, endpoint)
            if _browser_url(page) != endpoint:
                raise BrowserJoinError('Browser join navigation changed')
            code = await _browser_call(page.read_code)
            if not isinstance(code, str) or not 1 <= len(code) <= 1024 or _browser_url(page) != endpoint:
                raise BrowserJoinError('Invalid browser join page')
            # The backend authorizes only this endpoint; no Session JWT or access token reaches the browser.
            result = await session._request_locked('POST', authorize_url,
                                                   lambda url: url == authorize_url,
                                                   True, tokens=tokens, body={'code': code},
                                                   validate_binding=validate_binding)
            if tokens is not None and result.status_code in (401, 403) and (
                    result.auth_error or result.required_scope or result.resource_metadata):
                raise ProtocolError(
                    'Browser join requires account authorization',
                    status_code=result.status_code,
                    code=result.auth_error or ('insufficient_scope' if result.status_code == 403 else 'invalid_token'),
                    required_scope=result.required_scope,
                    resource_metadata=result.resource_metadata,
                )
            if result.status_code != 204:
                raise BrowserJoinError('Browser join authorization was rejected')
            if _browser_url(page) != endpoint:
                raise BrowserJoinError('Browser join navigation changed')
            # The trusted adapter submits the original form in the original browser context.
            await _browser_call(page.submit)
            await _browser_call(page.aclose)
        except BaseException as exc:
            cleanup = asyncio.create_task(browser.discard())
            cancelled = None
            while True:
                try:
                    await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError as cancellation:
                    if cleanup.cancelled():
                        if hasattr(exc, 'add_note'):
                            exc.add_note('Browser context disposal failed; do not use it')
                        break
                    cancelled = cancellation
                    if cleanup.done():
                        try:
                            cleanup.result()
                        except BaseException:
                            if hasattr(exc, 'add_note'):
                                exc.add_note('Browser context disposal failed; do not use it')
                        break
                except BaseException:
                    if hasattr(exc, 'add_note'):
                        exc.add_note('Browser context disposal failed; do not use it')
                    break
            if isinstance(exc, asyncio.CancelledError):
                raise
            if cancelled is not None:
                raise cancelled
            if isinstance(exc, (BrowserJoinError, ProtocolError)):
                raise
            raise BrowserJoinError('Browser join failed') from None
