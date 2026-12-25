"""Signed-out sessions for explicitly authorized requests and feedback."""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import posixpath
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, NoReturn, Protocol, TypedDict, cast
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from . import (
    DiscoveryResult,
    FeedbackNotSent,
    FeedbackOutcomeUnknown,
    _AddressLookupFailed,
    _assert_identity_encoding,
    _assert_safe_url,
    _authorize_cross_host,
    _authorize_url,
    _is_https_url,
    _parse_json_strict,
    _rate_limited,
    _read_bounded_bytes,
    _read_identity_body,
    _retry_delay,
    _safe_client,
    _validate_discovery_result,
    discover_async,
)
from .conversation import (
    _ID,
    ProtocolError,
    RetryLater,
    _canonical_json,
    _is_p256_key,
    _json,
)
from .oauth import _DPOP_NONCE

if TYPE_CHECKING:
    from .conversation import Signer, _Delegation

__all__ = [
    "OperationPreview",
    "PageContent",
    "SessionResponse",
    "SignedOutSession",
    "TaskAlternative",
    "TaskCoverage",
    "TaskExclusion",
    "normalize_page_url",
]


class _TaskAlternativeBase(TypedDict, total=False):
    instructions: Any
    references: list[dict[str, Any]]


class TaskAlternative(_TaskAlternativeBase):
    pass


class _TaskExclusionRequired(TypedDict):
    task: str


class TaskExclusion(_TaskExclusionRequired, total=False):
    alternative: TaskAlternative | None


class TaskCoverage(TypedDict, total=False):
    excluded_tasks: list[TaskExclusion]
    feedback: Any
    skill_index: dict[str, Any] | None


class _OperationPreviewRequired(TypedDict):
    operation_id: str
    revision: str
    terms: dict[str, Any]
    expires_at: str
    company: str


class OperationPreview(_OperationPreviewRequired, total=False):
    summary: str
    tool: str
    task: str | None
    coverage: TaskCoverage | None


class PageContent(TypedDict):
    url: str
    title: str
    text: str
    truncated: bool


class _SignedRequestOwner(Protocol):
    company: DiscoveryResult
    company_host: str
    authorize_destination: Callable[[str], bool] | None
    delegation: _Delegation
    signer: Signer
    client_id: str
    sid: str
    user_id: str
    selected_version: str
    http: httpx.AsyncClient
    _coverage_sid: str | None
    _coverage_unavailable_sid: str | None


_SSE_LINE_END = re.compile(rb'[\r\n]')
_SF_STRING = r'"((?:[\x20\x21\x23-\x5b\x5d-\x7e]|\\["\\])+)"'
_EXTENSION_ITEM = re.compile(rf'{_SF_STRING}; *v={_SF_STRING}')
_EXTENSION_SEP = re.compile(r'[ \t]*,[ \t]*')
_AUTH_TOKEN = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+"
_AUTH_PARAM = re.compile(rf'({_AUTH_TOKEN})[ \t]*=[ \t]*(?:"((?:[\x20\x21\x23-\x5b\x5d-\x7e\t]|\\[\x20-\x7e\t])*)"|({_AUTH_TOKEN}))')
_AUTH_SCHEME = re.compile(rf'({_AUTH_TOKEN})(?=[ \t,]|$)')
_SF_KEY = re.compile(r'([a-z*][a-z0-9_.*-]*)')
_SF_PARAM = re.compile(r';([a-z*][a-z0-9_.*-]*)(?:=(?:"(?:[\x20\x21\x23-\x5b\x5d-\x7e]|\\["\\])*"|\?[01]|-?[0-9]+(?:\.[0-9]+)?|:[A-Za-z0-9+/=]*:|[*A-Za-z][!#$%&\'*+\-.^_`|~0-9A-Za-z:/]*))?')
_SF_COMP = re.compile(r'"([a-z0-9@!#$%&\'*+\-.^_`|~]+)"')
_SF_BYTES = re.compile(r':[A-Za-z0-9+/=]+:')
_OPERATOR_SIG_HEADERS = frozenset({'signature', 'signature-input', 'signature-agent'})


class _OperatorSignatureError(ValueError):
    pass


def _parse_signature_input(header):
    pos, n, members = 0, len(header), {}
    while pos < n:
        key_match = _SF_KEY.match(header, pos)
        if key_match is None:
            return None
        label = key_match.group(1)
        if label in members:
            return None
        pos = key_match.end()
        if not header.startswith('=(', pos):
            return None
        pos += 2
        components = set()
        while pos < n and header[pos] == ' ':
            pos += 1
        while pos < n and header[pos] != ')':
            comp_match = _SF_COMP.match(header, pos)
            if comp_match is None:
                return None
            name = comp_match.group(1)
            pos = comp_match.end()
            param_names = set()
            while True:
                p = _SF_PARAM.match(header, pos)
                if p is None:
                    break
                param_names.add(p.group(1))
                pos = p.end()
            if param_names <= {'bs'}:
                components.add(name)
            if pos < n and header[pos] == ' ':
                while pos < n and header[pos] == ' ':
                    pos += 1
            elif pos >= n or header[pos] != ')':
                return None
        if pos >= n or header[pos] != ')':
            return None
        pos += 1
        while True:
            p = _SF_PARAM.match(header, pos)
            if p is None:
                break
            pos = p.end()
        members[label] = components
        if pos == n:
            return members
        sep = _EXTENSION_SEP.match(header, pos)
        if sep is None or sep.end() == n:
            return None
        pos = sep.end()
    return None


def _parse_signature_labels(header):
    pos, n, labels = 0, len(header), set()
    while pos < n:
        key_match = _SF_KEY.match(header, pos)
        if key_match is None:
            return None
        label = key_match.group(1)
        if label in labels:
            return None
        pos = key_match.end()
        if pos >= n or header[pos] != '=':
            return None
        pos += 1
        b = _SF_BYTES.match(header, pos)
        if b is None:
            return None
        raw_b64 = b.group(0)[1:-1]
        if not raw_b64 or len(raw_b64) % 4 != 0:
            return None
        try:
            if not base64.b64decode(raw_b64, validate=True):
                return None
        except ValueError:
            return None
        pos = b.end()
        while True:
            p = _SF_PARAM.match(header, pos)
            if p is None:
                break
            pos = p.end()
        labels.add(label)
        if pos == n:
            return labels
        sep = _EXTENSION_SEP.match(header, pos)
        if sep is None or sep.end() == n:
            return None
        pos = sep.end()
    return None


def _sign_operator_request(operator_signer, method, url, headers, body=b''):
    if operator_signer is None:
        return
    for existing in [k for k in headers if k.lower() in _OPERATOR_SIG_HEADERS]:
        del headers[existing]
    try:
        extra = operator_signer(method, url, dict(headers), body)
    except Exception as exc:
        raise _OperatorSignatureError('Operator signer failed') from exc
    if not isinstance(extra, Mapping):
        raise _OperatorSignatureError('Operator signer must return a header mapping')
    normalized = {}
    for key, value in extra.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise _OperatorSignatureError('Operator signature headers must be strings')
        lower = key.lower()
        if lower not in _OPERATOR_SIG_HEADERS:
            raise _OperatorSignatureError('Operator signer may only return RFC 9421 signature headers')
        if not value or len(value) > 4096 or any(ord(c) < 0x20 or ord(c) >= 0x7f for c in value):
            raise _OperatorSignatureError('Invalid operator signature header value')
        if lower in normalized:
            raise _OperatorSignatureError('Duplicate operator signature header')
        normalized[lower] = (key, value)
    if 'signature' not in normalized or 'signature-input' not in normalized:
        raise _OperatorSignatureError('Operator signer must return both Signature and Signature-Input')
    members = _parse_signature_input(normalized['signature-input'][1])
    labels = _parse_signature_labels(normalized['signature'][1])
    if not members or not labels or set(members) != labels:
        raise _OperatorSignatureError('Invalid RFC 9421 signature headers')
    has_auth = any(k.lower() == 'authorization' for k in headers)
    if not all('poppy-session' in members[label] and (not has_auth or 'authorization' in members[label])
               for label in labels):
        raise _OperatorSignatureError('Operator signature must cover poppy-session and authorization when present')
    for key, value in normalized.values():
        headers[key] = value


def _check_rate_limit(origin: str, *, rate_limited: Callable[..., float | None] | None = None) -> None:
    remaining = (rate_limited or _rate_limited)(origin)
    if remaining is None or remaining > 0:
        raise RetryLater(float('inf') if remaining is None else remaining)


def _raise_rate_limit(origin: str, response: httpx.Response, *, default_delay: float = 60,
                      rate_limited: Callable[..., float | None] | None = None) -> NoReturn:
    delay = _retry_delay(response.headers.get('retry-after', ''))
    limit = default_delay if delay is None else delay
    remaining = (rate_limited or _rate_limited)(origin, limit)
    raise RetryLater(default_delay if remaining is None else remaining)


def _build_signed_headers(session_obj: Any, *, method: str, url: str, issuer: str | None, poppy_version: str,
                          body_bytes: bytes = b'', has_body: bool = False, target_url: str | None = None,
                          tokens: Any = None, dpop_nonce: str | None = None, extra_headers: Mapping[str, str] | None = None,
                          refresh_delegation: bool = True) -> dict[str, str]:
    if refresh_delegation and time.time() >= session_obj.delegation.expires - 30:
        session_obj.delegation = session_obj.signer.delegate(session_obj.client_id)
    headers: dict[str, str] = {
        'Accept-Encoding': 'identity', 'Poppy-Version': poppy_version,
        'Poppy-Session': session_obj.delegation.session(session_obj.client_id, issuer, session_obj.sid,
                                                        session_obj.user_id, method, url,
                                                        tokens.access_token if tokens else None),
    }
    if extensions := getattr(session_obj, 'extensions', None):
        headers['Poppy-Extensions'] = extensions
    if extra_headers:
        headers.update(extra_headers)
    if has_body:
        headers['Content-Type'] = 'application/json'
    if tokens:
        headers['Authorization'] = tokens.token_type + ' ' + tokens.access_token
        if tokens.token_type.lower() == 'dpop':
            headers['DPoP'] = tokens.dpop(method, url, dpop_nonce)
    _sign_operator_request(getattr(session_obj, 'operator_signer', None), method, target_url or url, headers, body_bytes)
    return headers


def _parse_poppy_extensions(header):
    if not isinstance(header, str) or not header or len(header) > 2048 or not header.isascii():
        raise ValueError('Invalid Poppy-Extensions header')
    pos, items, seen = 0, [], set()
    while True:
        match = _EXTENSION_ITEM.match(header, pos)
        if match is None:
            raise ValueError('Invalid Poppy-Extensions header')
        name = re.sub(r'\\(["\\])', r'\1', match.group(1))
        version = re.sub(r'\\(["\\])', r'\1', match.group(2))
        if not name or not version or name in seen:
            raise ValueError('Invalid Poppy-Extensions header')
        seen.add(name)
        items.append((name, version))
        pos = match.end()
        if pos == len(header):
            return tuple(items)
        sep = _EXTENSION_SEP.match(header, pos)
        if sep is None or sep.end() == len(header):
            raise ValueError('Invalid Poppy-Extensions header')
        pos = sep.end()


def _parse_auth_challenges(text, *, detect_duplicates=False):
    if not isinstance(text, str) or not text or len(text) > 2048:
        return []
    challenges = []
    pos, n = 0, len(text)
    while pos < n:
        while pos < n and text[pos] in ' \t,':
            pos += 1
        if pos >= n:
            break
        scheme_match = _AUTH_SCHEME.match(text, pos)
        if scheme_match is None:
            break
        scheme = scheme_match.group(1).lower()
        pos = scheme_match.end()
        params = {}
        duplicates = set()
        while pos < n and text[pos] in ' \t':
            pos += 1
        if pos < n and text[pos] != ',':
            if _AUTH_PARAM.match(text, pos) is None:
                while pos < n and text[pos] != ',':
                    pos += 1
            else:
                while True:
                    param = _AUTH_PARAM.match(text, pos)
                    if param is None:
                        break
                    key = param.group(1).lower()
                    val = re.sub(r'\\(.)', r'\1', param.group(2)) if param.group(2) is not None else param.group(3)
                    if key in params:
                        duplicates.add(key)
                    else:
                        params[key] = val
                    pos = param.end()
                    while pos < n and text[pos] in ' \t':
                        pos += 1
                    if pos >= n or text[pos] != ',':
                        break
                    next_pos = pos + 1
                    while next_pos < n and text[next_pos] in ' \t':
                        next_pos += 1
                    if _AUTH_PARAM.match(text, next_pos) is None:
                        pos = next_pos
                        break
                    pos = next_pos
        challenges.append((scheme, params, duplicates) if detect_duplicates else (scheme, params))
    return challenges


def _is_dpop_nonce_challenge(headers) -> bool:
    raw = headers.get('www-authenticate', '')
    if not isinstance(raw, str) or not raw or len(raw) > 2048:
        return False
    dpop = [c for c in _parse_auth_challenges(raw, detect_duplicates=True) if c[0] == 'dpop']
    if len(dpop) != 1:
        return False
    _, params, duplicates = dpop[0]
    return 'error' not in duplicates and params.get('error') == 'use_dpop_nonce'


def _extract_challenge_fields(params, duplicates):
    if duplicates & {'error', 'scope', 'resource_metadata'}:
        return None, None, None
    error = params.get('error')
    if error not in ('invalid_token', 'insufficient_scope'):
        error = None
    scope = params.get('scope')
    required_scope = (scope if isinstance(scope, str) and 1 <= len(scope) <= 512
                      and re.fullmatch(r'[\x21\x23-\x5b\x5d-\x7e ]+', scope) else None)
    metadata = params.get('resource_metadata')
    metadata_url = (metadata if isinstance(metadata, str) and 1 <= len(metadata) <= 1024
                    and not any(c.isspace() or c == '"' for c in metadata) and _is_https_url(metadata) else None)
    return error, required_scope, metadata_url


def _extract_auth_challenge(headers, *, preferred_scheme=None):
    raw = headers.get('www-authenticate', '')
    if not isinstance(raw, str) or not raw:
        return None, None, None
    challenges = [c for c in _parse_auth_challenges(raw, detect_duplicates=True) if c[0] in ('bearer', 'dpop')]
    if not challenges:
        return None, None, None
    if preferred_scheme in ('bearer', 'dpop'):
        matched = [c for c in challenges if c[0] == preferred_scheme]
        if matched:
            if len(matched) != 1:
                return None, None, None
            return _extract_challenge_fields(matched[0][1], matched[0][2])
    by_scheme: dict[str, list[Any]] = {}
    for item in challenges:
        by_scheme.setdefault(item[0], []).append(item)
    for items in by_scheme.values():
        if len(items) != 1:
            continue
        fields = _extract_challenge_fields(items[0][1], items[0][2])
        if any(fields):
            return fields
    return None, None, None


async def _iter_sse_payloads(response, *, too_large_message='Response too large'):
    content = bytearray()
    total = scan = last_yield = lines_processed = 0
    first_line, skip_lf = True, False
    event_data = []
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > 1024 * 1024:
            raise ProtocolError(too_large_message)
        content.extend(chunk)
        if total - last_yield >= 65536:
            last_yield = total
            await asyncio.sleep(0)
        start = 0
        while True:
            if skip_lf:
                if start == len(content):
                    scan = start
                    break
                if content[start] == 10:
                    start += 1
                scan, skip_lf = start, False
            match = _SSE_LINE_END.search(content, scan)
            if match is None:
                scan = len(content)
                break
            end = match.start()
            line = bytes(content[start:end])
            skip_lf = content[end] == 13
            start = scan = end + 1
            if first_line:
                line, first_line = line.removeprefix(b'\xef\xbb\xbf'), False
            lines_processed += 1
            if lines_processed % 256 == 0:
                await asyncio.sleep(0)
            if line.startswith(b'data:'):
                value = line[5:]
                event_data.append(value[1:] if value.startswith(b' ') else value)
            elif not line:
                payload = b'\n'.join(event_data)
                event_data.clear()
                if payload:
                    yield payload
        if start:
            del content[:start]
            scan -= start


@dataclass
class SessionResponse:
    status_code: int
    data: object
    headers: object = None
    auth_error: str | None = None
    required_scope: str | None = None
    resource_metadata: str | None = None
    retry_after: int | float | None = None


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
    apis = _advertised_apis(company)
    for item in excluded:
        if not isinstance(item, dict) or not isinstance(item.get('task'), str):
            raise ProtocolError('Invalid task coverage')
        if item.get('alternative') is not None:
            item['alternative'] = _validate_alternative(item['alternative'], apis)
    return data



def _advertised_apis(company):
    return {(a['type'], a['url']) for a in company.document.get('apis', [])
            if isinstance(a, dict) and isinstance(a.get('type'), str) and isinstance(a.get('url'), str)}


def _validate_alternative(alternative, apis):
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
                   and parsed.username is None and parsed.password is None
                   and not any(ord(c) < 33 or ord(c) == 127 for c in url)
                   and (parsed.port is None or 0 <= parsed.port <= 65535))
        except ValueError:
            continue
        name = ref.get('operation_id' if kind == 'openapi' else 'tool')
        api = (kind in ('openapi', 'mcp') and (kind, url) in apis and
               isinstance(name, str) and bool(name.strip()))
        if web or api:
            valid.append(ref)
    alternative['references'] = valid
    return alternative

def _normalize_task_key(text: str) -> str:
    cleaned = ' '.join(re.sub(r'[^\w\s]+', ' ', text.casefold()).split())
    return cleaned or ' '.join(text.casefold().split())


def _parse_operation_expiry(value: str) -> datetime:
    from . import _parse_rfc3339

    return _parse_rfc3339(value)


def _validate_operation_object(operation: Any) -> tuple[dict[str, Any], datetime]:
    if (not isinstance(operation, dict)
            or any(not isinstance(operation.get(k), str) or not _ID.fullmatch(operation[k]) for k in ('operation_id', 'revision'))
            or not isinstance(operation.get('terms'), dict)
            or not isinstance(operation.get('expires_at'), str)
            or ('summary' in operation and (not isinstance(operation['summary'], str) or not operation['summary']))):
        raise ProtocolError('Invalid operation')
    try:
        expiry = _parse_operation_expiry(operation['expires_at'])
    except ValueError as exc:
        raise ProtocolError('Invalid operation expiry') from exc
    return operation, expiry


def _validate_user_approval_inputs(*, input_type: str | None = 'typed', reference: str | None = None) -> None:
    if input_type is not None:
        if (not isinstance(input_type, str) or not 1 <= len(input_type) <= 64
                or any(ord(c) < 0x20 or ord(c) >= 0x7f for c in input_type)):
            raise ValueError('Operation preview or approval is invalid')
    if reference is not None and (not isinstance(reference, str) or not _ID.fullmatch(reference)):
        raise ValueError('Operation preview or approval is invalid')


def _build_user_approval(operation_id: str, revision: str, *, input_type: str | None = 'typed', reference: str | None = None) -> dict[str, Any]:
    approval: dict[str, Any] = {
        'operation_id': operation_id,
        'revision': revision,
        'approver': 'user',
        'approved_at': int(time.time()),
    }
    if input_type is not None:
        approval['input_type'] = input_type
    if reference is not None:
        approval['reference'] = reference
    return approval


def _sanitize_operation_decline(decline: Any, company: Any) -> dict[str, Any] | None:
    if not isinstance(decline, dict) or not all(isinstance(decline.get(k), str) and _ID.fullmatch(decline[k]) for k in ('operation_id', 'revision')):
        return None
    if 'reason' in decline and (not isinstance(decline['reason'], str) or not decline['reason']):
        decline.pop('reason', None)
    if 'alternative' in decline:
        try:
            decline['alternative'] = _validate_alternative(decline['alternative'], _advertised_apis(company))
        except ProtocolError:
            decline.pop('alternative', None)
    return decline


class _OperationState:
    """Shared Operations v3 revision, expiry, and submission tracker across transports."""

    def __init__(self) -> None:
        self.current: dict[str, Any] | None = None
        self.binding: tuple[Any, ...] | None = None
        self.payload: Any = None
        self.revisions: dict[tuple[str, str], tuple[bytes, bytes]] = {}
        self.latest: dict[str, str] = {}
        self.completed: set[tuple[str, str]] = set()
        self.retired: set[tuple[str, str]] = set()
        self.submitted: set[tuple[str, str]] = set()
        self.uncertain: set[tuple[str, str]] = set()

    def _check_capacity(self, key: tuple[str, str], max_revisions: int) -> None:
        if (key not in self.revisions and key not in self.completed
                and len(self.revisions.keys() | self.completed) >= max_revisions):
            raise ProtocolError('Operation revision limit reached')

    def clear_current(self) -> None:
        self.current = self.binding = self.payload = None

    def retire_all(self) -> None:
        self.retired.update(self.revisions)
        self.clear_current()

    def record_decline(self, raw_decline: Any, company: Any, *, max_revisions: int) -> dict[str, Any] | None:
        decline = _sanitize_operation_decline(raw_decline, company)
        if decline is None:
            return None
        key = (decline['operation_id'], decline['revision'])
        self._check_capacity(key, max_revisions)
        self.completed.add(key)
        if self.current and (self.current['operation_id'], self.current['revision']) == key:
            self.clear_current()
        return decline

    def capture(
        self,
        raw_operation: Any,
        *,
        company_name: str,
        owner: tuple[Any, ...],
        max_revisions: int,
        context: Any = None,
        call_binding: Any = None,
        payload: Any = None,
        extra_preview: dict[str, Any] | None = None,
    ) -> bool:
        operation, _ = _validate_operation_object(raw_operation)
        key = (operation['operation_id'], operation['revision'])
        if key in self.completed or key in self.retired or key in self.submitted or key in self.uncertain:
            return False
        self._check_capacity(key, max_revisions)
        fp_data = ([operation['terms'], operation['expires_at']] if call_binding is None
                   else [operation['terms'], operation['expires_at'], call_binding])
        terms_hash = hashlib.sha256(_canonical_json(fp_data).encode()).digest()
        context_hash = hashlib.sha256(_canonical_json(context).encode()).digest()
        previous = self.revisions.get(key)
        if previous is not None:
            previous_terms, previous_context = previous
            if previous_terms != terms_hash:
                raise ProtocolError('Operation revision changed terms')
            if self.latest.get(operation['operation_id']) != operation['revision'] or previous_context != context_hash:
                return False
        self.revisions[key] = (terms_hash, context_hash)
        self.latest[operation['operation_id']] = operation['revision']
        preview: dict[str, Any] = {k: copy.deepcopy(operation[k]) for k in ('operation_id', 'revision', 'summary', 'terms', 'expires_at') if k in operation}
        preview['company'] = company_name
        if extra_preview:
            preview.update(copy.deepcopy(extra_preview))
        self.current = preview
        self.binding = owner
        self.payload = payload
        return True

    def pending_with_payload(self, *, owner: tuple[Any, ...], block_if_any_uncertain: bool = False) -> tuple[dict[str, Any] | None, Any]:
        if self.current is None or self.binding != owner:
            return None, None
        if block_if_any_uncertain and self.uncertain:
            return None, None
        key = (self.current['operation_id'], self.current['revision'])
        if key in self.submitted or key in self.completed or key in self.uncertain:
            return None, None
        if _parse_operation_expiry(self.current['expires_at']) <= datetime.now(timezone.utc):
            return None, None
        return copy.deepcopy(self.current), copy.deepcopy(self.payload)

    def is_current(
        self,
        preview: dict[str, Any],
        *,
        owner: tuple[Any, ...],
        expected_payload: Any = None,
        check_payload: bool = False,
        block_if_any_uncertain: bool = False,
    ) -> bool:
        if self.current != preview or self.binding != owner:
            return False
        if block_if_any_uncertain and self.uncertain:
            return False
        if check_payload and self.payload != expected_payload:
            return False
        key = (preview['operation_id'], preview['revision'])
        if key in self.submitted or key in self.completed or key in self.uncertain:
            return False
        return _parse_operation_expiry(preview['expires_at']) > datetime.now(timezone.utc)

    def mark_submitted(self, key: tuple[str, str]) -> None:
        self.submitted.add(key)
        if self.current and (self.current['operation_id'], self.current['revision']) == key:
            self.clear_current()

    def mark_uncertain(self, key: tuple[str, str], *, clear_current: bool = True) -> None:
        self.uncertain.add(key)
        if clear_current and self.current and (self.current['operation_id'], self.current['revision']) == key:
            self.clear_current()

    def snapshot(self) -> tuple[Any, ...]:
        return (self.current, self.binding, self.payload, self.revisions.copy(),
                self.latest.copy(), self.completed.copy(), self.retired.copy())

    def restore(self, state: tuple[Any, ...]) -> None:
        (self.current, self.binding, self.payload, self.revisions,
         self.latest, self.completed, self.retired) = state


def normalize_page_url(url: str) -> str:
    """Accept only unambiguous HTTPS page paths, before URL normalization."""
    if not isinstance(url, str) or not url or len(url) > 4096 or not url.isascii():
        raise ValueError('Invalid website URL')
    if any(ord(c) < 33 or ord(c) == 127 for c in url) or any(c in url for c in ('%', '\\', ';', '?', '#')):
        raise ValueError('Ambiguous website URL')
    try:
        parts = urlsplit(url)
        if (parts.scheme.lower() != 'https' or not parts.hostname or parts.hostname.endswith('.') or parts.username is not None
                or parts.password is not None or parts.port not in (None, 443)
                or '//' in parts.path or any(part in ('.', '..') for part in parts.path.split('/'))):
            raise ValueError
        return str(httpx.URL(url))
    except (ValueError, httpx.InvalidURL) as exc:
        raise ValueError('Invalid website URL') from exc


def _page_excluded(url, company, client_id, skill_index):
    """Keep known protocol destinations out of the website-page channel."""
    parts = urlsplit(url)
    path = parts.path.lower().rstrip('/') or '/'
    if path == '/.well-known' or path.startswith('/.well-known/'):
        return True
    document = company.document
    blocked = [getattr(company, 'source_url', None), getattr(company, 'document_source_url', None), client_id]
    blocked.extend(a.get('url') for a in document.get('apis', []) if isinstance(a, dict))
    agent = document.get('agent')
    if isinstance(agent, dict):
        blocked.extend(a.get('endpoint') for a in agent.get('protocols', []) if isinstance(a, dict))
    for key, field in (('tasks', 'endpoint'), ('web', 'browser_session_endpoint')):
        value = document.get(key)
        if isinstance(value, dict):
            blocked.append(value.get(field))
    versions = document.get('supported_versions')
    if isinstance(versions, dict):
        blocked.extend(versions.values())
    metadata = getattr(company, 'issuer_metadata', None)
    if isinstance(metadata, dict):
        blocked.extend(value for key, value in metadata.items() if key.endswith('_endpoint') or key == 'jwks_uri')
    if skill_index is not None:
        _, base, entries = skill_index
        blocked.extend(urljoin(base, entry[2]) for entry in entries if isinstance(entry[2], str))
    for item in blocked:
        if not isinstance(item, str):
            continue
        try:
            known = urlsplit(item)
            if known.scheme.lower() != 'https' or not known.hostname:
                continue
            if known.hostname.lower().rstrip('.') != parts.hostname.lower().rstrip('.'):
                continue
            prefix = known.path
            for _ in range(4):
                decoded = unquote(prefix)
                if decoded == prefix:
                    break
                prefix = decoded
            if '%' in prefix or '\\' in prefix:
                return True
            prefix = posixpath.normpath('/' + prefix.lstrip('/')).lower().rstrip('/') or '/'
            if path == prefix or prefix == '/' or path.startswith(prefix + '/'):
                return True
        except ValueError:
            continue
    return False


async def _signed_request(
    owner: _SignedRequestOwner,
    method: str,
    url: str,
    authorize_url: Callable[[str], bool],
    recover: bool,
    mcp_body: dict[str, Any] | None = None,
    mcp_headers: Mapping[str, str] | None = None,
    mcp_cleanup: bool = False,
    mcp_on_headers: Callable[[Any], None] | None = None,
    tokens: Any = None,
    *,
    body: dict[str, Any] | None = None,
    capture_challenge: bool = False,
    validate_binding: Callable[[], None] | None = None,
    account_preflight: Callable[[], Awaitable[None]] | None = None,
    dpop_nonce: str | None = None,
    on_dpop_nonce: Callable[[str], None] | None = None,
    on_dispatch: Callable[[bool], None] | None = None,
) -> SessionResponse:
    await _assert_safe_url(url)
    await _authorize_url(url, authorize_url)
    parts = urlsplit(url)
    await _authorize_cross_host(
        url,
        owner.company_host,
        owner.authorize_destination,
        ValueError('Destination is not on the company domain'),
        target_host=parts.hostname,
        strip_trailing_dot=True,
    )
    origin = f'{parts.scheme}://{parts.netloc}'
    _check_rate_limit(origin)
    if time.time() >= owner.delegation.expires - 30:
        owner.delegation = owner.signer.delegate(owner.client_id)
    if account_preflight is not None:
        await account_preflight()
    if validate_binding is not None:
        validate_binding()
    request_payload = body if body is not None else mcp_body
    body_bytes = _json(request_payload) if request_payload is not None else b''

    def make_headers(nonce: str | None = None) -> dict[str, str]:
        return _build_signed_headers(
            owner,
            method=method,
            url=url,
            issuer=owner.company.identifier,
            poppy_version='0.4' if owner.selected_version == '0.4' else '1.0',
            body_bytes=body_bytes,
            has_body=request_payload is not None,
            tokens=tokens,
            dpop_nonce=nonce,
            extra_headers=mcp_headers,
            refresh_delegation=False,
        )

    effective_nonce = dpop_nonce if dpop_nonce is not None else (tokens.dpop_nonce(origin) if tokens else None)
    headers = make_headers(effective_nonce)
    response_started = False

    async def fetch(req_headers: dict[str, str]) -> SessionResponse | str:
        nonlocal response_started
        if validate_binding is not None:
            validate_binding()
        if on_dispatch is not None:
            on_dispatch(True)
        async with owner.http.stream(
            method,
            url,
            headers=req_headers,
            content=body_bytes if request_payload is not None else None,
            follow_redirects=False,
            timeout=20,
        ) as response:
            response_started = True
            if tokens and tokens.token_type.lower() == 'dpop':
                nonce = response.headers.get('dpop-nonce', '')
                if _DPOP_NONCE.fullmatch(nonce):
                    tokens.set_dpop_nonce(origin, nonce)
                    if on_dpop_nonce is not None:
                        on_dpop_nonce(nonce)
                    if response.status_code == 401 and _is_dpop_nonce_challenge(response.headers):
                        if on_dispatch is not None:
                            on_dispatch(False)
                        return nonce
            if mcp_on_headers is not None and response.status_code == 200:
                mcp_on_headers(response.headers)
            if response.status_code == 429:
                _raise_rate_limit(origin, response)
            if mcp_body is not None and response.status_code == 503:
                raw_retry = response.headers.get('retry-after', '')
                delay = _retry_delay(raw_retry) if isinstance(raw_retry, str) else None
                retry_after = _rate_limited(origin, delay) if delay is not None and delay > 0 else None
                return SessionResponse(response.status_code, None, None if tokens else dict(response.headers), retry_after=retry_after)
            _assert_identity_encoding(response, ProtocolError('Compressed response is not supported', status_code=response.status_code))
            if (mcp_body is not None and response.status_code == 200
                    and response.headers.get('content-type', '').lower().split(';')[0].strip() == 'text/event-stream'):
                async for payload in _iter_sse_payloads(response):
                    try:
                        message = _parse_json_strict(payload)
                    except (ValueError, UnicodeDecodeError) as exc:
                        raise ProtocolError('Invalid MCP event') from exc
                    if isinstance(message, dict) and message.get('id') == mcp_body.get('id') and ('result' in message or 'error' in message):
                        return SessionResponse(response.status_code, message, None if tokens else dict(response.headers))
                raise ProtocolError('MCP stream ended without a response')
            content = await _read_bounded_bytes(response, 1024 * 1024, ProtocolError('Response too large'))
            if 300 <= response.status_code < 400:
                raise ProtocolError('Redirect refused', status_code=response.status_code)
            if body is not None and response.status_code == 204 and method == 'POST':
                return SessionResponse(response.status_code, None)
            if mcp_cleanup and response.status_code in (200, 204, 405):
                return SessionResponse(response.status_code, None, None if tokens else dict(response.headers))
            if response.status_code == 202 and mcp_body is not None and 'id' not in mcp_body:
                return SessionResponse(response.status_code, None, None if tokens else dict(response.headers))
            if capture_challenge and response.status_code == 401:
                return SessionResponse(response.status_code, None, dict(response.headers))
            error = required_scope = metadata_url = None
            parse_auth_challenge = response.status_code in (401, 403) and (tokens or mcp_body is not None or 'www-authenticate' in response.headers)
            if parse_auth_challenge:
                preferred = tokens.token_type.lower() if tokens and isinstance(tokens.token_type, str) else None
                error, required_scope, metadata_url = _extract_auth_challenge(response.headers, preferred_scheme=preferred)
                if not content:
                    if capture_challenge and response.status_code == 403:
                        return SessionResponse(response.status_code, None, dict(response.headers))
                    return SessionResponse(response.status_code, None, None if tokens else dict(response.headers), error, required_scope, metadata_url)
            try:
                data = _parse_json_strict(content)
            except (ValueError, UnicodeDecodeError) as exc:
                if capture_challenge and response.status_code == 403:
                    return SessionResponse(response.status_code, None, dict(response.headers))
                if parse_auth_challenge:
                    return SessionResponse(response.status_code, None, None if tokens else dict(response.headers), error, required_scope, metadata_url)
                if mcp_body is not None and mcp_body.get('method') == 'server/discover' and response.status_code in (400, 404, 405):
                    return SessionResponse(response.status_code, None, dict(response.headers), error, required_scope, metadata_url)
                raise ProtocolError('Invalid JSON response', status_code=response.status_code) from exc
            if response.status_code == 403 and isinstance(data, dict) and data.get('error') == 'extension_required':
                ext = data.get('extension')
                raise ProtocolError('Request requires an extension', status_code=403, code='extension_required',
                                    extension=ext if isinstance(ext, str) and 1 <= len(ext) <= 128 else None)
            if capture_challenge and response.status_code == 403:
                return SessionResponse(response.status_code, None, dict(response.headers))
            return SessionResponse(response.status_code, data, None if tokens else dict(response.headers), error, required_scope, metadata_url)

    try:
        result = await asyncio.wait_for(fetch(headers), timeout=20)
        if isinstance(result, str):
            if account_preflight is not None:
                await account_preflight()
            if validate_binding is not None:
                validate_binding()
            result = await asyncio.wait_for(fetch(make_headers(result)), timeout=20)
            if isinstance(result, str):
                raise ProtocolError('DPoP nonce rejected', status_code=401, code='use_dpop_nonce')
    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
        raise ProtocolError('Company request failed', code='protocol_error' if response_started else 'request_unavailable') from exc
    error = result.data.get('error') if result.status_code == 400 and isinstance(result.data, dict) else None
    if error not in ('session_ended', 'version_unsupported'):
        return result
    owner._coverage_sid = None
    owner._coverage_unavailable_sid = None
    if isinstance(owner, SignedOutSession):
        owner._skill_index = None
    if not recover:
        raise ProtocolError('Company rejected retry', status_code=400, code=error)
    if error == 'version_unsupported' and isinstance(owner, SignedOutSession):
        if mcp_body is not None or mcp_cleanup:
            try:
                await owner._rediscover_version()
            except Exception as exc:
                if isinstance(exc, ProtocolError):
                    raise
                raise ProtocolError('Company version is unsupported', status_code=400, code='version_unsupported') from exc
        else:
            await owner._rediscover_version()
    owner.sid = secrets.token_urlsafe(24)
    owner._coverage_sid = None
    if mcp_body is not None or mcp_cleanup:
        raise ProtocolError('Session changed; start a new MCP client after checking task coverage', status_code=400, code=error)
    raise ProtocolError('Session changed; check task coverage again', status_code=400, code='coverage_required')


class SignedOutSession:
    """A host-owned signed-out session for authorized reads and explicit feedback."""

    def __init__(
        self,
        domain: str,
        *,
        client_id: str,
        pairwise_user_id: str | Callable[[str], Awaitable[str]],
        signer: Signer,
        company: DiscoveryResult | None = None,
        authorize_destination: Callable[[str], bool] | None = None,
        allow_legacy_openapi: bool = False,
        extensions: str | None = None,
        enable_operations: bool = False,
        operator_signer: Callable[[str, str, dict[str, str], bytes], Mapping[str, str]] | None = None,
    ) -> None:
        if not _is_https_url(client_id):
            raise ValueError('client_id must be an HTTPS URL')
        if operator_signer is not None and not callable(operator_signer):
            raise ValueError('operator_signer must be callable')
        self._initial_company: DiscoveryResult | None = (
            _validate_discovery_result(company, domain) if company is not None else None
        )
        pairs = _parse_poppy_extensions(extensions) if extensions is not None else ()
        declared_names = {name for name, _ in pairs}
        if 'browser-control' in declared_names:
            raise ValueError('SignedOutSession does not support browser-control')
        if 'operations' in declared_names:
            raise ValueError('Pass enable_operations=True for MCP Operations v3 sessions')
        self._enable_operations = enable_operations is True
        if self._enable_operations:
            if allow_legacy_openapi:
                raise ValueError('Operations v3 requires Poppy 1.x')
            pairs = (*pairs, ('operations', '3'))
            extensions = (extensions + ', ' if extensions else '') + '"operations";v="3"'
        self._extension_pairs = pairs
        self._extensions = extensions
        self._operator_signer = operator_signer
        self.domain, self.client_id = domain, client_id
        self.pairwise_user_id, self.signer = pairwise_user_id, signer
        self.authorize_destination = authorize_destination
        self.allow_legacy_openapi = allow_legacy_openapi
        self._lock = asyncio.Lock()
        self._coverage_sid: str | None = None
        self._coverage_unavailable_sid: str | None = None
        self._skill_index: tuple[str, str, tuple[tuple[Any, Any, Any, Any, Any], ...]] | None = None
        self._skill_generation: int = 0
        self._feedback_coverage: tuple[str, dict[str, Any]] | None = None
        self._feedback_reports: dict[str, str] = {}

    @property
    def extensions(self) -> str | None:
        return self._extensions

    @property
    def operator_signer(self) -> Callable[[str, str, dict[str, str], bytes], Mapping[str, str]] | None:
        return self._operator_signer

    def _check_advertised_extensions(self, company):
        if not self._extension_pairs:
            return
        advertised = company.document.get('extensions')
        if not isinstance(advertised, dict):
            raise ValueError('Declared extension is not advertised by the company')
        for name, version in self._extension_pairs:
            entries = advertised.get(name)
            if not isinstance(entries, list) or not any(isinstance(item, dict) and item.get('version') == version for item in entries):
                raise ValueError('Declared extension is not advertised by the company')

    async def __aenter__(self) -> SignedOutSession:
        self.company = (
            copy.deepcopy(self._initial_company)
            if self._initial_company is not None
            else await discover_async(self.domain)
        )
        if not self.company.protocol_version.startswith('1.'):
            if self.company.protocol_version != '0.4' or self.allow_legacy_openapi is not True:
                raise ValueError('Signed-out sessions require Poppy 1.x or explicit 0.4 OpenAPI opt-in')
            if not _is_p256_key(self.signer.key):
                raise ValueError('Poppy 0.4 requires a P-256 identity key')
        self._check_advertised_extensions(self.company)
        self.company_host = self.company.organization['domain'].lower().rstrip('.')
        await _authorize_cross_host(
            lambda: self.company.source_url,
            self.domain,
            self.authorize_destination,
            ValueError('Company discovery redirected to a different domain'),
            target_host=self.company_host,
            strip_trailing_dot=True,
        )
        if not isinstance(self.company.identifier, str) or not self.company.identifier:
            raise ValueError('Company identifier is required')
        self.user_id = await self.pairwise_user_id(self.company.identifier) if callable(self.pairwise_user_id) else self.pairwise_user_id
        if not isinstance(self.user_id, str) or not self.user_id:
            raise ValueError('Pairwise user ID is required')
        self.sid = secrets.token_urlsafe(24)
        self._coverage_sid = None
        self._coverage_unavailable_sid = None
        self._skill_index = None
        self._skill_generation = 0
        self._feedback_coverage = None
        self._feedback_reports = {}
        self.selected_version = self.company.protocol_version
        self.delegation = self.signer.delegate(self.client_id)
        self.http = _safe_client()
        return self

    async def __aexit__(self, *_: Any) -> None:
        self._skill_index = None
        self._feedback_coverage = None
        self._skill_generation += 1
        await self.http.aclose()

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        authorize_url: Callable[[str], bool] | None = None,
    ) -> SessionResponse:
        """Send an explicitly approved GET, without following redirects or sending access tokens."""
        return await self._request(method, url, params=params, authorize_url=authorize_url, coverage=False)

    async def read_page(self, url: str, *, authorize_page: Callable[[str], bool]) -> PageContent:
        """Read an explicitly approved public website page, returning untrusted text."""
        if self._enable_operations:
            raise ValueError('Sessions with enable_operations=True only support task coverage and MCP Operations')
        if self.selected_version == '0.4':
            raise ValueError('Website pages require Poppy 1.x')
        from ._page_content import extract_page_content

        if not callable(authorize_page):
            raise ValueError('Page authorization callback is required')
        url = normalize_page_url(url)
        if (urlsplit(url).hostname or '').lower().rstrip('.') != self.company_host:
            raise ValueError('Initial page must be on the company domain')
        expected_sid = None
        request_sid: str | None = None
        for attempt in range(2):
            try:
                async with self._lock:
                    if expected_sid is not None and self.sid != expected_sid:
                        raise ProtocolError('Session changed; check task coverage again', code='coverage_required')
                    if self._coverage_sid != self.sid:
                        raise ProtocolError('Task coverage must be checked for this session', code='coverage_required')

                    request_sid = self.sid

                    async def fetch():
                        nonlocal url
                        for _ in range(6):
                            url = normalize_page_url(url)
                            if _page_excluded(url, self.company, self.client_id, self._skill_index):
                                raise ValueError('Protocol destinations are not website pages')
                            await _authorize_url(url, authorize_page)
                            await _assert_safe_url(url)
                            parts = urlsplit(url)
                            same_host = (parts.hostname or '').lower().rstrip('.') == self.company_host
                            origin = f'{parts.scheme}://{parts.netloc}'
                            _check_rate_limit(origin)
                            if same_host:
                                headers = _build_signed_headers(self, method='GET', url=url, issuer=self.company.identifier, poppy_version='1.0')
                            else:
                                headers = {'Accept-Encoding': 'identity'}
                            async with _safe_client() as client:
                                async with client.stream('GET', url, headers=headers, follow_redirects=False, timeout=20) as response:
                                    if response.status_code == 429:
                                        _raise_rate_limit(origin, response)
                                    if response.is_redirect:
                                        location = response.headers.get('location')
                                        if not location or any(c in location for c in ('%', '\\', ';', '?', '#')):
                                            raise ValueError('Invalid page redirect')
                                        target = urlsplit(location)
                                        if '//' in target.path or any(part in ('.', '..') for part in target.path.split('/')):
                                            raise ValueError('Invalid page redirect')
                                        url = urljoin(url, location)
                                        continue
                                    content = await _read_identity_body(response, 262144,
                                        ProtocolError('Compressed page response is not supported'),
                                        ProtocolError('Page response is too large'))
                                    if response.status_code != 200:
                                        try:
                                            payload = _parse_json_strict(content)
                                            error = payload.get('error') if isinstance(payload, dict) else None
                                        except (ValueError, AttributeError, UnicodeDecodeError):
                                            payload, error = None, None
                                        if same_host and response.status_code == 403 and error == 'extension_required':
                                            ext = payload.get('extension') if isinstance(payload, dict) else None
                                            raise ProtocolError('Request requires an extension', status_code=403, code='extension_required',
                                                                extension=ext if isinstance(ext, str) and 1 <= len(ext) <= 128 else None)
                                        code = error if same_host and error in ('invalid_session', 'version_unsupported', 'session_ended') else 'page_request_failed'
                                        raise ProtocolError('Page request failed', status_code=response.status_code, code=code)
                                    try:
                                        parsed = extract_page_content(bytes(content), response.headers.get('content-type', ''))
                                    except ValueError as exc:
                                        raise ProtocolError('Invalid website page', code='invalid_page') from exc
                                    return cast(PageContent, {'url': url, **parsed})
                        raise ValueError('Too many page redirects')

                    try:
                        return await asyncio.wait_for(fetch(), timeout=30)
                    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                        raise ProtocolError('Page request failed', code='page_request_failed') from exc

            except ProtocolError as exc:
                if exc.status_code != 400 or exc.code not in ('session_ended', 'version_unsupported'):
                    raise
                async with self._lock:
                    if self.sid != request_sid:
                        raise ProtocolError('Session changed; check task coverage again', code='coverage_required') from exc
                    self._coverage_sid = self._coverage_unavailable_sid = self._skill_index = None
                    self._feedback_coverage = None
                    self._skill_generation += 1
                    if attempt:
                        raise
                    if exc.code == 'version_unsupported':
                        # Page reads only support the 1.0 wire version, including for 1.x documents.
                        await discover_async(self.domain)
                        raise
                    self.sid = expected_sid = secrets.token_urlsafe(24)
                    renewed_coverage = await self._task_coverage(page_recovery=True)
                    if renewed_coverage and renewed_coverage.get('excluded_tasks'):
                        self._coverage_sid = None
                        hold = ProtocolError('Session changed; check task coverage again', code='coverage_required')
                        hold.task_coverage = cast(dict[str, Any], copy.deepcopy(renewed_coverage))
                        raise hold from exc
        raise ProtocolError('Page request failed', code='page_request_failed')

    async def _request(self, method, url, *, params=None, authorize_url=None, coverage=False, recover=True, mcp_body=None, mcp_headers=None, mcp_cleanup=False, mcp_on_headers=None, tokens=None, capture_challenge=False, validate_binding=None, account_preflight=None, dpop_nonce=None, on_dpop_nonce=None, legacy_openapi=False, on_dispatch=None):
        if self._enable_operations and not (coverage or mcp_body is not None or mcp_cleanup):
            raise ValueError('Sessions with enable_operations=True only support task coverage and MCP Operations')
        if self.selected_version == '0.4' and (method != 'GET' or not (coverage or legacy_openapi) or tokens is not None or mcp_body is not None or mcp_headers is not None or mcp_cleanup):
            raise ValueError('Poppy 0.4 session only supports signed-out OpenAPI reads and task coverage')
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
                return await self._request_locked(method, url, authorize_url, recover, mcp_body, mcp_headers, mcp_cleanup, mcp_on_headers, tokens, capture_challenge=capture_challenge, validate_binding=validate_binding, account_preflight=account_preflight, dpop_nonce=dpop_nonce, on_dpop_nonce=on_dpop_nonce, on_dispatch=on_dispatch)
            except _AddressLookupFailed as exc:
                if not coverage:
                    raise
                self._coverage_unavailable_sid = self.sid
                raise ProtocolError('Task coverage unavailable', code='coverage_unavailable') from exc
            except ProtocolError as exc:
                if coverage and (exc.code == 'request_unavailable' or exc.status_code == 404 or (exc.status_code is not None and exc.status_code >= 500)):
                    self._coverage_unavailable_sid = self.sid
                    raise ProtocolError('Task coverage unavailable', status_code=exc.status_code, code='coverage_unavailable') from exc
                raise

    async def _request_locked(self, method, url, authorize_url, recover, mcp_body=None, mcp_headers=None, mcp_cleanup=False, mcp_on_headers=None, tokens=None, *, body=None, capture_challenge=False, validate_binding=None, account_preflight=None, dpop_nonce=None, on_dpop_nonce=None, on_dispatch=None):
        return await _signed_request(
            self,
            method,
            url,
            authorize_url,
            recover,
            mcp_body,
            mcp_headers,
            mcp_cleanup,
            mcp_on_headers,
            tokens,
            body=body,
            capture_challenge=capture_challenge,
            validate_binding=validate_binding,
            account_preflight=account_preflight,
            dpop_nonce=dpop_nonce,
            on_dpop_nonce=on_dpop_nonce,
            on_dispatch=on_dispatch,
        )

    async def _rediscover_version(self):
        company = await discover_async(self.domain)
        if (company.identifier != self.company.identifier or company.protocol_version == self.selected_version
                or not company.protocol_version.startswith('1.')):
            raise ProtocolError('Company version is unsupported', status_code=400, code='version_unsupported')
        host = company.organization['domain'].lower().rstrip('.')
        await _authorize_cross_host(
            lambda: company.source_url,
            self.domain,
            self.authorize_destination,
            ValueError('Company discovery redirected to a different domain'),
            target_host=host,
            strip_trailing_dot=True,
        )
        try:
            self._check_advertised_extensions(company)
        except ValueError as exc:
            raise ProtocolError('Company version does not advertise declared extensions', status_code=400, code='version_unsupported') from exc
        self.company, self.company_host = company, host
        self.selected_version = company.protocol_version

    def continue_without_task_coverage(self) -> None:
        """Explicitly continue after no tasks response, for this Session only."""
        if self._coverage_unavailable_sid != self.sid or self._coverage_sid == self.sid:
            raise ValueError('Task coverage was not unavailable for this session')
        self._coverage_sid = self.sid
        self._coverage_unavailable_sid = None

    async def task_coverage(self) -> TaskCoverage | None:
        """Fetch untrusted coverage for this session only; None means not advertised."""
        return await self._task_coverage()

    async def _task_coverage(self, *, page_recovery: bool = False) -> TaskCoverage | None:
        self._skill_index = None
        self._feedback_coverage = None
        self._skill_generation += 1
        generation = self._skill_generation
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
            if page_recovery:
                result = await self._request_locked('GET', endpoint, lambda url: url == endpoint, False)
            else:
                result = await self._request('GET', endpoint, authorize_url=lambda url: url == endpoint, coverage=True)
        except _AddressLookupFailed as exc:
            if not page_recovery:
                raise
            self._coverage_unavailable_sid = self.sid
            raise ProtocolError('Task coverage unavailable', code='coverage_unavailable') from exc
        except ProtocolError as exc:
            if page_recovery and (exc.code == 'request_unavailable' or exc.status_code == 404 or (exc.status_code is not None and exc.status_code >= 500)):
                self._coverage_unavailable_sid = self.sid
                raise ProtocolError('Task coverage unavailable', status_code=exc.status_code, code='coverage_unavailable') from exc
            if exc.code != 'coverage_required':
                raise
            tasks = self.company.document.get('tasks')
            if tasks is None:
                self._coverage_sid = self.sid
                return None
            if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
                raise ProtocolError('Invalid tasks endpoint') from None
            endpoint = str(httpx.URL(tasks['endpoint']))
            result = await self._request('GET', endpoint, authorize_url=lambda url: url == endpoint, coverage=True, recover=False)
        if result.status_code == 404 or result.status_code >= 500:
            self._coverage_unavailable_sid = self.sid
            raise ProtocolError('Task coverage unavailable', status_code=result.status_code, code='coverage_unavailable')
        if result.status_code != 200 or not isinstance(result.data, dict):
            raise ProtocolError('Task coverage request failed', status_code=result.status_code)
        index = result.data.get('skill_index')
        entries: tuple[tuple[Any, Any, Any, Any, Any], ...] = ()
        if (isinstance(index, dict) and index.get('$schema') == 'https://schemas.agentskills.io/discovery/0.2.0/schema.json'
                and isinstance(index.get('skills'), list)):
            entries = tuple((e.get('name'), e.get('type'), e.get('url'), e.get('digest'), e.get('description'))
                            for e in index['skills'] if isinstance(e, dict))
        data = _validate_task_coverage(result.data, self.company)
        self._coverage_sid = self.sid
        if generation == self._skill_generation:
            self._skill_index = (self.sid, endpoint, entries)
            self._feedback_coverage = (self.sid, copy.deepcopy(data))
        return cast(TaskCoverage, data)

    async def send_feedback(
        self,
        task: str,
        description: str,
        *,
        authorize_report: Callable[[str, str, str, dict[str, Any]], bool],
    ) -> dict[str, Any] | None:
        """Submit one host-reviewed unmet-task report; never retry an uncertain outcome."""
        if self._enable_operations:
            raise ValueError('Sessions with enable_operations=True only support task coverage and MCP Operations')
        if self.selected_version == '0.4':
            raise ValueError('Feedback requires Poppy 1.x')
        if not callable(authorize_report):
            raise ValueError('Feedback authorization callback is required')
        if not isinstance(task, str) or not isinstance(description, str):
            raise ValueError('Feedback task and description must be text')
        task, description = task.strip(), description.strip()
        if (not task or not description or len(task) > 200 or len(description) > 2000
                or any((ord(c) < 32 and c not in '\n\t') or ord(c) == 127 for c in task + description)):
            raise ValueError('Invalid feedback task or description')
        key = _normalize_task_key(task)
        async with self._lock:
            snapshot = self._feedback_coverage
            if snapshot is None or snapshot[0] != self.sid or self._coverage_sid != self.sid:
                raise ProtocolError('Current task coverage is required', code='coverage_required')
            coverage = snapshot[1]
            feedback = coverage.get('feedback')
            if not isinstance(feedback, dict) or not isinstance(feedback.get('endpoint'), str):
                raise ValueError('Feedback endpoint not advertised')
            try:
                endpoint = str(httpx.URL(feedback['endpoint']))
            except (httpx.InvalidURL, ValueError) as exc:
                raise ValueError('Invalid feedback endpoint') from exc
            if key in {_normalize_task_key(item['task']) for item in coverage.get('excluded_tasks', [])}:
                raise ValueError('Excluded tasks must not be reported')
            report_key = key
            if report_key in self._feedback_reports:
                raise ValueError('Feedback was already sent or has an unknown outcome')
            await _assert_safe_url(endpoint)
            parts = urlsplit(endpoint)
            await _authorize_cross_host(
                endpoint,
                self.company_host,
                self.authorize_destination,
                ValueError('Feedback destination is not authorized'),
                target_host=parts.hostname,
                strip_trailing_dot=True,
            )
            origin = f'{parts.scheme}://{parts.netloc}'
            _check_rate_limit(origin)
            if self._feedback_coverage is not snapshot or self.sid != snapshot[0] or self._coverage_sid != self.sid:
                raise ProtocolError('Task coverage changed', code='coverage_required')
            if time.time() >= self.delegation.expires - 30:
                self.delegation = self.signer.delegate(self.client_id)
            try:
                approved = await asyncio.to_thread(authorize_report, endpoint, task, description, copy.deepcopy(coverage))
            except Exception as exc:
                raise FeedbackNotSent('Feedback was not authorized or sent') from exc
            if approved is not True:
                raise FeedbackNotSent('Feedback was not authorized or sent')
            if self._feedback_coverage is not snapshot or self.sid != snapshot[0] or self._coverage_sid != self.sid:
                raise FeedbackNotSent('Task coverage changed; feedback was not sent')
            remaining = _rate_limited(origin)
            if remaining is None or remaining > 0:
                raise FeedbackNotSent('Rate limit became active; feedback was not sent')
            if time.time() >= self.delegation.expires - 30:
                raise FeedbackNotSent('Delegation expired during review; feedback was not sent')
            try:
                body_bytes = _json({'task': task, 'description': description})
                headers = _build_signed_headers(self, method='POST', url=endpoint, issuer=self.company.identifier,
                    poppy_version='1.0', body_bytes=body_bytes, has_body=True, refresh_delegation=False)
            except Exception as exc:
                raise FeedbackNotSent('Feedback could not be signed and was not sent') from exc
            self._feedback_reports[report_key] = 'unknown'
            dispatch_started = False
            rejection = None
            rejection_status = None
            async def submit():
                nonlocal dispatch_started, rejection, rejection_status
                async with _safe_client() as client:
                    if (self._feedback_coverage is not snapshot or self.sid != snapshot[0]
                            or self._coverage_sid != self.sid or time.time() >= self.delegation.expires - 30):
                        self._feedback_reports.pop(report_key, None)
                        raise FeedbackNotSent('Feedback review expired before dispatch')
                    dispatch_started = True
                    async with client.stream('POST', endpoint, headers=headers, content=body_bytes,
                                             follow_redirects=False, timeout=20) as response:
                        if response.status_code == 429:
                            self._feedback_reports.pop(report_key, None)
                            _raise_rate_limit(origin, response)
                        if response.status_code >= 500 or response.status_code == 408 or response.is_redirect:
                            raise FeedbackOutcomeUnknown('Feedback outcome is unknown; do not resend automatically')
                        if 200 <= response.status_code < 300 and response.status_code not in (200, 202):
                            raise FeedbackOutcomeUnknown('Feedback may have been accepted; its response was unexpected')
                        if response.status_code not in (200, 202):
                            rejection = 'feedback_rejected'
                            rejection_status = response.status_code
                            if response.status_code in (400, 403) and response.headers.get('content-encoding', 'identity').lower().strip() == 'identity':
                                error_body = bytearray()
                                async for chunk in response.aiter_bytes():
                                    if len(error_body) + len(chunk) > 4096:
                                        break
                                    error_body.extend(chunk)
                                try:
                                    err_payload = _parse_json_strict(error_body)
                                    error = err_payload.get('error') if isinstance(err_payload, dict) else None
                                except (ValueError, AttributeError, UnicodeDecodeError):
                                    err_payload, error = None, None
                                if response.status_code == 400 and error in ('session_ended', 'version_unsupported'):
                                    rejection = error
                                elif response.status_code == 403 and error == 'extension_required':
                                    ext = err_payload.get('extension') if isinstance(err_payload, dict) else None
                                    self._feedback_reports.pop(report_key, None)
                                    rejection = None
                                    raise ProtocolError('Request requires an extension', status_code=403, code='extension_required',
                                                        extension=ext if isinstance(ext, str) and 1 <= len(ext) <= 128 else None)
                            raise ProtocolError('Feedback request rejected', status_code=response.status_code, code='feedback_rejected')
                        self._feedback_reports[report_key] = 'sent'
                        unreadable = FeedbackOutcomeUnknown('Feedback was accepted but its response could not be read')
                        body = await _read_identity_body(response, 32768, unreadable, unreadable)
                        if response.status_code == 202:
                            if body:
                                raise FeedbackOutcomeUnknown('Feedback was accepted but its response could not be read')
                            return None
                        try:
                            alternative = _parse_json_strict(body)
                            if not isinstance(alternative, dict):
                                raise ValueError
                            cleaned = _validate_alternative(alternative, _advertised_apis(self.company))
                            instructions = cleaned.get('instructions')
                            if instructions is not None and (not isinstance(instructions, str) or not instructions.strip()):
                                raise ValueError
                            if not instructions and not cleaned['references']:
                                raise ValueError
                            return cleaned
                        except (ValueError, UnicodeDecodeError, ProtocolError) as exc:
                            raise FeedbackOutcomeUnknown('Feedback was accepted but its response could not be read') from exc
            try:
                return await asyncio.wait_for(submit(), timeout=30)
            except Exception as exc:
                if rejection is not None:
                    self._feedback_reports.pop(report_key, None)
                    if rejection in ('session_ended', 'version_unsupported'):
                        self._coverage_sid = self._coverage_unavailable_sid = self._skill_index = self._feedback_coverage = None
                        self._skill_generation += 1
                        if rejection == 'version_unsupported':
                            try:
                                await self._rediscover_version()
                            except Exception:
                                raise ProtocolError('Feedback was rejected; version rediscovery did not select a new compatible version', status_code=400, code='feedback_rejected') from None
                        self.sid = secrets.token_urlsafe(24)
                        raise ProtocolError('Feedback was rejected; check task coverage again', status_code=400, code='coverage_required') from None
                    raise ProtocolError('Feedback request rejected', status_code=rejection_status, code='feedback_rejected') from None
                if not dispatch_started:
                    self._feedback_reports.pop(report_key, None)
                    raise FeedbackNotSent('Feedback could not be dispatched') from exc
                if isinstance(exc, (httpx.HTTPError, asyncio.TimeoutError)):
                    raise FeedbackOutcomeUnknown('Feedback outcome is unknown; do not resend automatically') from exc
                raise

    async def read_skill(self, name: str) -> str:
        """Fetch one current skill-md as verified, untrusted UTF-8 text; never execute it."""
        if self.selected_version == '0.4':
            raise ValueError('Skills require Poppy 1.x')
        snapshot = self._skill_index
        generation = self._skill_generation
        if snapshot is None or snapshot[0] != self.sid or self._coverage_sid != self.sid:
            raise ValueError('Current session task coverage is required')
        matches = [entry for entry in snapshot[2] if entry[0] == name]
        if not isinstance(name, str) or not name or len(matches) != 1:
            raise ValueError('Skill name is missing or ambiguous')
        _, kind, reference, digest, description = matches[0]
        if (kind != 'skill-md' or not isinstance(reference, str) or not reference
                or not isinstance(description, str) or not description
                or not isinstance(digest, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', digest)):
            raise ValueError('Invalid or unsupported skill entry')
        url = urljoin(snapshot[1], reference)
        async def fetch():
            nonlocal url
            async with _safe_client() as client:
                for _ in range(6):
                    url = str(httpx.URL(url))
                    await _assert_safe_url(url)
                    parts = urlsplit(url)
                    await _authorize_cross_host(
                        url,
                        self.company_host,
                        self.authorize_destination,
                        ValueError('Skill destination is not authorized'),
                        target_host=parts.hostname,
                        strip_trailing_dot=True,
                    )
                    origin = f'{parts.scheme}://{parts.netloc}'
                    _check_rate_limit(origin)
                    client.cookies.clear()
                    async with client.stream('GET', url, headers={'Accept-Encoding': 'identity', 'Cache-Control': 'no-cache'}, follow_redirects=False) as response:
                        if response.status_code == 429:
                            _raise_rate_limit(origin, response)
                        if response.is_redirect:
                            location = response.headers.get('location')
                            if not location:
                                raise ValueError('Invalid skill redirect')
                            url = urljoin(url, location)
                            continue
                        if response.status_code != 200:
                            raise ProtocolError('Skill request failed', status_code=response.status_code)
                        return bytes(await _read_identity_body(response, 16384,
                            ValueError('Compressed skill response is not supported'),
                            ValueError('Skill response is too large')))
                raise ValueError('Too many skill redirects')
        content = await asyncio.wait_for(fetch(), timeout=30)
        if generation != self._skill_generation or snapshot is not self._skill_index or snapshot[0] != self.sid:
            raise ValueError('Session or task coverage changed')
        if 'sha256:' + hashlib.sha256(content).hexdigest() != digest:
            raise ValueError('Skill digest mismatch')
        return content.decode('utf-8')
