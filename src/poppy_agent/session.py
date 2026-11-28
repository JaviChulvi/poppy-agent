"""Signed-out sessions for explicitly authorized read-only requests."""
import asyncio
import json
import re
import secrets
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from . import _AddressLookupFailed, _assert_safe_url, _authorize_url, _rate_limited, _retry_delay, _safe_client, discover_async
from .conversation import ProtocolError, RetryLater


_SSE_LINE_END = re.compile(rb'[\r\n]')


@dataclass
class SessionResponse:
    status_code: int
    data: object
    headers: object = None
    auth_error: str | None = None
    required_scope: str | None = None
    resource_metadata: str | None = None


def _validate_task_coverage(data, company):
    index = data.get('skill_index')
    if index is not None:
        if not isinstance(index, dict) or index.get('$schema') != 'https://schemas.agentskills.io/discovery/0.2.0/schema.json':
            data.pop('skill_index', None)
        elif isinstance(index.get('skills'), list):
            index['skills'] = [entry for entry in index['skills'] if isinstance(entry, dict) and entry.get('type') == 'skill-md']
        else:
            data.pop('skill_index', None)
    excluded = data.get('excluded_tasks', [])
    if not isinstance(excluded, list):
        raise ProtocolError('Invalid task coverage')
    apis = {(a['type'], a['url']) for a in company.document.get('apis', [])
            if isinstance(a, dict) and isinstance(a.get('type'), str) and isinstance(a.get('url'), str)}
    for item in excluded:
        if not isinstance(item, dict) or not isinstance(item.get('task'), str):
            raise ProtocolError('Invalid task coverage')
        alternative = item.get('alternative')
        if alternative is not None:
            if not isinstance(alternative, dict):
                raise ProtocolError('Invalid task alternative')
            refs = alternative.get('references', [])
            if not isinstance(refs, list):
                raise ProtocolError('Invalid task alternative')
            valid = []
            for ref in refs:
                if not isinstance(ref, dict) or not isinstance(ref.get('type'), str) or not isinstance(ref.get('url'), str):
                    continue
                kind, url = ref['type'], ref['url']
                try:
                    parsed = urlsplit(url)
                    web = (kind == 'web' and parsed.scheme == 'https' and parsed.hostname
                           and parsed.username is None and parsed.password is None and parsed.port in (None, 443))
                except ValueError:
                    continue
                api = (kind in ('openapi', 'mcp') and (kind, url) in apis and
                       isinstance(ref.get('operation_id' if kind == 'openapi' else 'tool'), str))
                if web or api:
                    valid.append(ref)
            alternative['references'] = valid
    return data


class SignedOutSession:
    """A host-owned identity and one session; company responses are untrusted data."""

    def __init__(self, domain, *, client_id, pairwise_user_id, signer, authorize_destination=None):
        self.domain, self.client_id = domain, client_id
        self.pairwise_user_id, self.signer = pairwise_user_id, signer
        self.authorize_destination = authorize_destination
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        self.company = await discover_async(self.domain)
        if not self.company.protocol_version.startswith('1.'):
            raise ValueError('Signed-out sessions require Poppy 1.x')
        self.company_host = self.company.organization['domain'].lower().rstrip('.')
        if self.company_host != self.domain.lower().rstrip('.'):
            if self.authorize_destination is None:
                raise ValueError('Company discovery redirected to a different domain')
            await _authorize_url(self.company.source_url, self.authorize_destination)
        self.user_id = await self.pairwise_user_id(self.company.identifier) if callable(self.pairwise_user_id) else self.pairwise_user_id
        if not isinstance(self.user_id, str) or not self.user_id:
            raise ValueError('Pairwise user ID is required')
        self.sid = secrets.token_urlsafe(24)
        self._coverage_sid = None
        self._coverage_unavailable_sid = None
        self.selected_version = self.company.protocol_version
        self.delegation = self.signer.delegate(self.client_id)
        self.http = _safe_client()
        return self

    async def __aexit__(self, *_):
        await self.http.aclose()

    async def request(self, method, url, *, params=None, authorize_url=None):
        """Send an explicitly approved GET, without following redirects or sending access tokens."""
        return await self._request(method, url, params=params, authorize_url=authorize_url, coverage=False)

    async def _request(self, method, url, *, params=None, authorize_url=None, coverage=False, recover=True, mcp_body=None, mcp_headers=None, mcp_cleanup=False, mcp_on_headers=None, tokens=None):
        if (method != 'GET' and not (method == 'POST' and mcp_body is not None) and not (method == 'DELETE' and mcp_cleanup)) or authorize_url is None:
            raise ValueError('An explicitly authorized GET is required')
        try:
            if params is not None and '?' in url:
                raise ValueError('Use either URL query or params, not both')
            url = str(httpx.URL(url, params=params)) if params is not None else str(httpx.URL(url))
        except (httpx.InvalidURL, TypeError) as exc:
            raise ValueError('Invalid request URL') from exc
        async with self._lock:
            if not coverage and self._coverage_sid != self.sid:
                raise ProtocolError('Task coverage must be checked for this session', code='coverage_required')
            try:
                return await self._request_locked(method, url, authorize_url, recover, mcp_body, mcp_headers, mcp_cleanup, mcp_on_headers, tokens)
            except _AddressLookupFailed as exc:
                if not coverage:
                    raise
                self._coverage_unavailable_sid = self.sid
                raise ProtocolError('Task coverage unavailable', code='coverage_unavailable') from exc
            except ProtocolError as exc:
                if coverage and exc.code == 'request_unavailable':
                    self._coverage_unavailable_sid = self.sid
                    raise ProtocolError('Task coverage unavailable', code='coverage_unavailable') from exc
                raise

    async def _request_locked(self, method, url, authorize_url, recover, mcp_body=None, mcp_headers=None, mcp_cleanup=False, mcp_on_headers=None, tokens=None, *, body=None):
        await _assert_safe_url(url)
        await _authorize_url(url, authorize_url)
        host = urlsplit(url).hostname.lower().rstrip('.')
        if host != self.company_host:
            if self.authorize_destination is None:
                raise ValueError('Destination is not on the company domain')
            await _authorize_url(url, self.authorize_destination)
        parts = urlsplit(url)
        origin = f'{parts.scheme}://{parts.netloc}'
        remaining = _rate_limited(origin)
        if remaining is None or remaining > 0:
            raise RetryLater(float('inf') if remaining is None else remaining)
        if time.time() >= self.delegation.expires - 30:
            self.delegation = self.signer.delegate(self.client_id)
        headers = {'Accept-Encoding': 'identity', 'Poppy-Version': '1.0',
                   'Poppy-Session': self.delegation.session(self.client_id, self.company.identifier,
                                                            self.sid, self.user_id, method, url,
                                                            tokens.access_token if tokens else None)}
        if mcp_headers:
            headers.update(mcp_headers)
        if tokens:
            headers['Authorization'] = tokens.token_type + ' ' + tokens.access_token
            if tokens.token_type.lower() == 'dpop':
                headers['DPoP'] = tokens.dpop(method, url)
        response_started = False
        async def fetch():
            nonlocal response_started
            async with self.http.stream(method, url, headers=headers, json=body if body is not None else mcp_body,
                                        follow_redirects=False, timeout=20) as response:
                response_started = True
                if (tokens and tokens.token_type.lower() == 'dpop' and response.status_code == 401
                        and 'use_dpop_nonce' in response.headers.get('www-authenticate', '').lower()):
                    nonce = response.headers.get('dpop-nonce', '')
                    if nonce and len(nonce) <= 1024:
                        return nonce
                if mcp_on_headers is not None and response.status_code == 200:
                    mcp_on_headers(response.headers)
                if response.status_code == 429:
                    delay = _retry_delay(response.headers.get('retry-after', ''))
                    delay = 60 if delay is None else delay
                    remaining = _rate_limited(origin, delay)
                    raise RetryLater(float('inf') if remaining is None else remaining)
                if response.headers.get('content-encoding', 'identity').lower().strip() != 'identity':
                    raise ProtocolError('Compressed response is not supported', status_code=response.status_code)
                content = bytearray()
                is_sse = (mcp_body is not None and response.status_code == 200 and
                          response.headers.get('content-type', '').lower().split(';')[0].strip() == 'text/event-stream')
                total = scan = last_yield = 0
                event_data = []
                lines_processed = 0
                first_line = True
                skip_lf = False
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > 1024 * 1024:
                        raise ProtocolError('Response too large')
                    content.extend(chunk)
                    if is_sse and total - last_yield >= 65536:
                        last_yield = total
                        await asyncio.sleep(0)
                    if not is_sse:
                        continue
                    start = 0
                    while True:
                        if skip_lf:
                            if start == len(content):
                                scan = start
                                break
                            if content[start] == 10:
                                start += 1
                            scan = start
                            skip_lf = False
                        match = _SSE_LINE_END.search(content, scan)
                        if match is None:
                            scan = len(content)
                            break
                        end = match.start()
                        line = bytes(content[start:end])
                        skip_lf = content[end] == 13
                        start = scan = end + 1
                        if first_line:
                            line = line.removeprefix(b'\xef\xbb\xbf')
                            first_line = False
                        lines_processed += 1
                        if lines_processed % 256 == 0:
                            await asyncio.sleep(0)
                        if line.startswith(b'data:'):
                            value = line[5:]
                            event_data.append(value[1:] if value.startswith(b' ') else value)
                        elif not line:
                            payload = b'\n'.join(event_data)
                            event_data.clear()
                            if not payload:
                                continue
                            try:
                                message = json.loads(payload)
                            except (ValueError, UnicodeDecodeError) as exc:
                                raise ProtocolError('Invalid MCP event') from exc
                            if isinstance(message, dict) and message.get('id') == mcp_body.get('id') and ('result' in message or 'error' in message):
                                return SessionResponse(response.status_code, message, dict(response.headers))
                    if start:
                        del content[:start]
                        scan -= start
                if is_sse:
                    raise ProtocolError('MCP stream ended without a response')
                if 300 <= response.status_code < 400:
                    raise ProtocolError('Redirect refused', status_code=response.status_code)
                if body is not None and response.status_code == 204 and method == 'POST':
                    return SessionResponse(response.status_code, None)
                if mcp_cleanup and response.status_code in (200, 204, 405):
                    return SessionResponse(response.status_code, None, dict(response.headers))
                if response.status_code == 202 and mcp_body is not None and 'id' not in mcp_body:
                    return SessionResponse(response.status_code, None, dict(response.headers))
                error = required_scope = metadata_url = None
                if tokens and response.status_code in (401, 403):
                    challenge = response.headers.get('www-authenticate', '')[:2048]
                    match = re.search(r'\berror\s*=\s*"(invalid_token|insufficient_scope)"', challenge)
                    scope = re.search(r'\bscope\s*=\s*"([\x21\x23-\x5b\x5d-\x7e ]{1,512})"', challenge)
                    metadata = re.search(r'\bresource_metadata\s*=\s*"([^"\s]{1,1024})"', challenge)
                    error = match.group(1) if match else None
                    required_scope = scope.group(1) if scope else None
                    if metadata:
                        try:
                            parsed = urlsplit(metadata.group(1))
                            if parsed.scheme == 'https' and parsed.hostname and parsed.username is None and parsed.password is None and parsed.port in (None, 443) and not parsed.fragment:
                                metadata_url = metadata.group(1)
                        except ValueError:
                            pass
                    if not content:
                        return SessionResponse(response.status_code, None, None, error, required_scope, metadata_url)
                try:
                    data = json.loads(content)
                except (ValueError, UnicodeDecodeError) as exc:
                    if tokens and response.status_code in (401, 403):
                        return SessionResponse(response.status_code, None, None, error, required_scope, metadata_url)
                    if mcp_body is not None and mcp_body.get('method') == 'server/discover' and response.status_code in (400, 404, 405):
                        return SessionResponse(response.status_code, None, dict(response.headers), error, required_scope, metadata_url)
                    raise ProtocolError('Invalid JSON response', status_code=response.status_code) from exc
                return SessionResponse(response.status_code, data, None if tokens else dict(response.headers), error, required_scope, metadata_url)
        try:
            result = await asyncio.wait_for(fetch(), timeout=20)
            if isinstance(result, str):
                headers['DPoP'] = tokens.dpop(method, url, result)
                headers['Poppy-Session'] = self.delegation.session(self.client_id, self.company.identifier,
                                                                  self.sid, self.user_id, method, url, tokens.access_token)
                result = await asyncio.wait_for(fetch(), timeout=20)
                if isinstance(result, str):
                    raise ProtocolError('DPoP nonce rejected', status_code=401)
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            raise ProtocolError('Company request failed', code='protocol_error' if response_started else 'request_unavailable') from exc
        error = result.data.get('error') if result.status_code == 400 and isinstance(result.data, dict) else None
        if error not in ('session_ended', 'version_unsupported'):
            return result
        self._coverage_sid = None
        self._coverage_unavailable_sid = None
        if not recover:
            raise ProtocolError('Company rejected retry', status_code=400, code=error)
        if error == 'version_unsupported':
            company = await discover_async(self.domain)
            if (company.identifier != self.company.identifier or company.protocol_version == self.selected_version
                    or not company.protocol_version.startswith('1.')):
                raise ProtocolError('Company version is unsupported', status_code=400, code=error)
            host = company.organization['domain'].lower().rstrip('.')
            if host != self.domain.lower().rstrip('.'):
                if self.authorize_destination is None:
                    raise ValueError('Company discovery redirected to a different domain')
                await _authorize_url(company.source_url, self.authorize_destination)
            self.company, self.company_host = company, host
            self.selected_version = company.protocol_version
        self.sid = secrets.token_urlsafe(24)
        self._coverage_sid = None
        raise ProtocolError('Session changed; check task coverage again', status_code=400, code='coverage_required')

    def continue_without_task_coverage(self):
        """Explicitly continue after no tasks response, for this Session only."""
        if self._coverage_unavailable_sid != self.sid or self._coverage_sid == self.sid:
            raise ValueError('Task coverage was not unavailable for this session')
        self._coverage_sid = self.sid
        self._coverage_unavailable_sid = None

    async def task_coverage(self):
        """Fetch untrusted coverage for this session only; None means not advertised."""
        self._coverage_unavailable_sid = None
        tasks = self.company.document.get('tasks')
        if tasks is None:
            self._coverage_sid = self.sid
            return None
        if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
            raise ProtocolError('Invalid tasks endpoint')
        endpoint = tasks['endpoint']
        endpoint = str(httpx.URL(endpoint))
        try:
            result = await self._request('GET', endpoint, authorize_url=lambda url: url == endpoint, coverage=True)
        except ProtocolError as exc:
            if exc.code != 'coverage_required':
                raise
            tasks = self.company.document.get('tasks')
            if tasks is None:
                self._coverage_sid = self.sid
                return None
            if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
                raise ProtocolError('Invalid tasks endpoint')
            endpoint = str(httpx.URL(tasks['endpoint']))
            result = await self._request('GET', endpoint, authorize_url=lambda url: url == endpoint, coverage=True, recover=False)
        if result.status_code != 200 or not isinstance(result.data, dict):
            raise ProtocolError('Task coverage request failed', status_code=result.status_code)
        data = _validate_task_coverage(result.data, self.company)
        self._coverage_sid = self.sid
        return data
