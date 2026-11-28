"""Host-only browser join for an agent-controlled browser.

The host's browser adapter is trusted infrastructure, never a model tool. It must
perform the navigation, extract the code and submit the form in the same private
browser context and document; see the BrowserJoin protocol in the README.
"""
import asyncio
from urllib.parse import urlsplit

import httpx

from . import _assert_safe_url
from .conversation import ProtocolError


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


async def join_browser(session, browser):
    """Join an agent-controlled browser to this signed-out session.

    ``browser`` is an explicitly trusted host adapter, not model-provided data.
    This function never returns the one-time code, browser cookie, or Session JWT.
    """
    async with session._lock:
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
            if parts.hostname.lower().rstrip('.') != session.company_host:
                if session.authorize_destination is None:
                    raise ValueError
                from . import _authorize_url
                await _authorize_url(endpoint, session.authorize_destination)
        except (ValueError, TypeError):
            raise BrowserJoinError('Browser join endpoint is not authorized') from None
        authorize_url = endpoint.rstrip('/') + '/authorize'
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
            # The backend authorizes only this endpoint; no Session JWT reaches the browser.
            result = await session._request_locked('POST', authorize_url,
                                                   lambda url: url == authorize_url,
                                                   True, body={'code': code})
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
