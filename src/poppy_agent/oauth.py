"""Host-controlled OAuth authorization; credentials remain with the host."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import ipaddress
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict, cast
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from . import (
    PoppyError,
    _assert_safe_url,
    _authorize_url,
    _fetch,
    _is_https_url,
    _parse_json_strict,
    _rate_limited,
    _read_identity_body,
    _retry_delay,
    _safe_client,
    _well_known_url,
)
from ._core import _b64, _is_p256_key, _jwt, _p256_jwk

if TYPE_CHECKING:
    from . import DiscoveryResult
    from ._core import Signer

__all__ = [
    "CompanyScopeInfo",
    "DeviceAuthorizationDetails",
    "DeviceSignIn",
    "DirectAuthorizationDetails",
    "DirectLoopback",
    "DirectSignIn",
    "OAuthError",
    "RefreshStatus",
    "ScopeHint",
    "ScopeInput",
    "SignInCapabilities",
    "SignInFlowSupport",
    "TokenRecord",
    "Tokens",
    "available_sign_in_flows",
    "company_scopes",
    "fetch_client_metadata",
    "is_valid_scope",
    "normalize_scope_hints",
    "parse_scopes",
    "refresh_persisted",
    "revoke_persisted",
    "sign_in_capabilities",
]

_DEVICE_GRANT = 'urn:ietf:params:oauth:grant-type:device_code'
_ASSERTION = 'urn:ietf:params:oauth:client-assertion-type:jwt-bearer'
_SCOPE_TOKEN = r'[\x21\x23-\x5b\x5d-\x7e]+'
_SCOPE = re.compile(rf'^{_SCOPE_TOKEN}$')
_SCOPE_LIST = re.compile(rf'^{_SCOPE_TOKEN}(?: {_SCOPE_TOKEN})*$')
_DPOP_NONCE = re.compile(r'^[\x21-\x7e]{1,1024}$')
_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_RESERVED_REDIRECT_PARAMS = frozenset({'state', 'iss', 'code', 'error'})
ScopeInput: TypeAlias = list[str] | tuple[str, ...] | set[str] | frozenset[str]
RefreshStatus: TypeAlias = Literal["ready", "unknown", "replaced", "revoked"]
_REFRESH_STATUSES = frozenset({"ready", "unknown", "replaced", "revoked"})


class DeviceAuthorizationDetails(TypedDict):
    organization: str
    domain: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str | None
    expires_in: int
    interval: int


class DirectAuthorizationDetails(TypedDict):
    authorization_url: str
    expires_in: int | None


class ScopeHint(TypedDict):
    changes: Literal["none", "reversible", "irreversible"]
    personal_data: bool


class CompanyScopeInfo(TypedDict):
    description: str | None
    hint: ScopeHint | None


class TokenRecord(TypedDict):
    access_token: str
    token_type: str
    refresh_token: str | None
    scopes: list[str]
    grant_scopes: list[str]
    expires_in: int | None
    issuer: str | None
    client_id: str | None
    resource: str | None
    user_id: str | None
    refresh_status: RefreshStatus
    offline_access_granted: bool
    dpop_key: str | None


class SignInFlowSupport(TypedDict):
    """Per-flow sign-in support: ``enabled`` reflects auth/DPoP/PAR policy; ``endpoint_advertised`` confirms the flow endpoint is present."""

    advertised: bool | None
    enabled: bool | None
    endpoint_advertised: bool
    sdk_flow_implemented: bool


class SignInCapabilities(TypedDict):
    scope_descriptions: list[dict[str, Any]] | None
    scope_descriptions_incomplete: bool
    scope_hints: dict[str, ScopeHint] | None
    scope_hints_incomplete: bool
    issuer_scopes_supported: list[str] | None
    issuer_scopes_incomplete: bool
    resource_scopes_supported: list[str] | None
    resource_scopes_incomplete: bool
    sign_in_disabled: bool
    issuer_metadata_verified: bool
    dpop_supported: bool
    par_advertised: bool
    par_required: bool
    direct: SignInFlowSupport
    device: SignInFlowSupport
    poppy_1x: bool


class OAuthError(PoppyError):
    """A sanitized authorization error. The code never contains server text."""
    def __init__(self, code: str, *, retry_after: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


def is_valid_scope(name: Any, *, max_length: int | None = None) -> bool:
    """Return True if *name* is a syntactically valid RFC 6749 OAuth scope token."""
    if not isinstance(name, str) or not name:
        return False
    if max_length is not None and len(name) > max_length:
        return False
    return _SCOPE.fullmatch(name) is not None


def _validate_refresh_status(status: Any) -> RefreshStatus:
    if not isinstance(status, str) or status not in _REFRESH_STATUSES:
        raise ValueError('Invalid refresh_status field')
    return cast(RefreshStatus, status)


def parse_scopes(value: ScopeInput) -> frozenset[str]:
    """Validate and return a non-empty frozenset of RFC 6749 OAuth scope tokens."""
    if not isinstance(value, (list, tuple, set, frozenset)) or not value or any(not is_valid_scope(s) for s in value):
        raise ValueError('At least one valid scope is required')
    return frozenset(value)


def _validate_redirect_uri(uri: Any, client_host: str) -> tuple[SplitResult, list[tuple[str, str]], bool]:
    """Validate an OAuth redirect URI per RFC 6749 / RFC 8252 and Poppy 1.0."""
    if (not isinstance(uri, str) or not uri or not uri.isascii() or '#' in uri or '\\' in uri
        or any(ord(c) < 0x21 or ord(c) >= 0x7f for c in uri)):
        raise ValueError('Invalid redirect URI')
    try:
        parts = urlsplit(uri)
        _ = parts.port
        loopback = False
        if parts.hostname:
            try:
                loopback = ipaddress.ip_address(parts.hostname).is_loopback
            except ValueError:
                pass
        if (not parts.hostname or parts.username is not None or parts.password is not None or parts.fragment
            or not (parts.scheme == 'https' or (parts.scheme == 'http' and loopback))):
            raise ValueError('Invalid redirect URI')
        if parts.scheme == 'https' and parts.hostname.lower() != client_host.lower():
            raise ValueError('Invalid redirect URI: HTTPS host must match client_id host')
        static = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=100)
        if any(key in _RESERVED_REDIRECT_PARAMS for key, _ in static):
            raise ValueError('Invalid redirect URI: must not include reserved OAuth parameters')
    except ValueError as exc:
        raise ValueError(str(exc) or 'Invalid redirect URI') from None
    return parts, static, loopback


def _url_origin(url: str) -> str | None:
    try:
        parts = urlsplit(url)
        if not parts.scheme or not parts.netloc:
            return None
        return f'{parts.scheme}://{parts.netloc}'
    except ValueError:
        return None


async def fetch_client_metadata(client_id: str, *,
    authorize_url: Callable[[str], bool] | None = None) -> dict[str, Any]:
    """Fetch and validate a published Poppy client metadata document."""
    async with _safe_client() as http:
        metadata, _ = await _fetch(http, client_id, authorize_url)
    if metadata.get('client_id') != client_id or not isinstance(metadata.get('redirect_uris'), list):
        raise ValueError('Published client metadata is invalid')
    return metadata


def _url(value):
    if not _is_https_url(value):
        raise OAuthError('invalid_metadata')
    return urlsplit(value)


async def _resource_for_server(server, company_host, identifier, *, require_issuer=False):
    try:
        metadata_url = _well_known_url(server, 'oauth-protected-resource')
    except ValueError:
        raise OAuthError('invalid_metadata') from None
    async with _safe_client() as client:
        metadata, _ = await _fetch(client, metadata_url, None, optional=True)
    if metadata is None:
        return None
    resource = metadata.get('resource')
    domain_resource = 'https://' + company_host
    if resource == server:
        issuers = metadata.get('authorization_servers', [])
        if not isinstance(issuers, list) or any(not _is_https_url(item, allow_query=False) for item in issuers):
            raise OAuthError('invalid_metadata')
        if (issuers and identifier not in issuers) or (require_issuer and identifier not in issuers):
            raise OAuthError('resource_issuer_mismatch')
        return None if server == domain_resource else server
    if resource == domain_resource:
        return None
    raise OAuthError('invalid_metadata')


class Tokens:
    """Credentials for one user. Persist securely together with the DPoP key."""
    def __init__(self, access_token: str, token_type: str, refresh_token: str | None,
        scopes: set[str] | frozenset[str], dpop_key: ec.EllipticCurvePrivateKey | None,
        expires_in: int | None = None, grant_scopes: set[str] | frozenset[str] | None = None,
        issuer: str | None = None, client_id: str | None = None, refresh_status: str = "ready",
        resource: str | None = None, user_id: str | None = None, offline_access_granted: bool = False) -> None:
        self.access_token, self.token_type, self.refresh_token = access_token, token_type, refresh_token
        self.scopes, self.dpop_key, self.expires_in = scopes, dpop_key, expires_in
        self.grant_scopes = grant_scopes if grant_scopes is not None else scopes
        self.issuer, self.client_id = issuer, client_id
        self.resource = resource
        self.user_id = user_id
        self.offline_access_granted = bool(offline_access_granted)
        if refresh_status not in ("ready", "unknown", "replaced", "revoked"):
            raise ValueError("Invalid refresh status")
        self.refresh_status = refresh_status
        self._refresh_lock = asyncio.Lock()
        self._dpop_nonces: dict[str, str] = {}

    def dpop_nonce(self, url: str) -> str | None:
        """Return the last cached DPoP nonce for the URL's origin, if any."""
        origin = _url_origin(url)
        return self._dpop_nonces.get(origin) if origin is not None else None

    def set_dpop_nonce(self, url: str, nonce: str) -> None:
        """Cache a validated DPoP nonce for the URL's origin."""
        if not isinstance(nonce, str) or not _DPOP_NONCE.fullmatch(nonce):
            return
        origin = _url_origin(url)
        if origin is None:
            return
        if origin not in self._dpop_nonces and len(self._dpop_nonces) >= 64:
            self._dpop_nonces.pop(next(iter(self._dpop_nonces)))
        self._dpop_nonces[origin] = nonce

    def to_dict(self) -> TokenRecord:
        """Serialize credentials and any DPoP private key into a JSON-safe dictionary."""
        key = self.dpop_key
        if key is not None and not _is_p256_key(key):
            raise ValueError('Invalid DPoP key')
        if self.token_type.lower() == 'dpop' and key is None:
            raise ValueError('DPoP tokens require a P-256 DPoP key')
        if not isinstance(self.offline_access_granted, bool):
            raise ValueError('Invalid offline_access_granted field')
        status = _validate_refresh_status(self.refresh_status)
        return {
            'access_token': self.access_token,
            'token_type': self.token_type,
            'refresh_token': self.refresh_token,
            'scopes': sorted(self.scopes),
            'grant_scopes': sorted(self.grant_scopes),
            'expires_in': self.expires_in,
            'issuer': self.issuer,
            'client_id': self.client_id,
            'resource': self.resource,
            'user_id': self.user_id,
            'refresh_status': status,
            'offline_access_granted': self.offline_access_granted,
            'dpop_key': (
                key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption()).decode('ascii')
                if key is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Tokens:
        """Deserialize credentials produced by :meth:`to_dict`, validating P-256 DPoP keys."""
        if not isinstance(data, Mapping):
            raise ValueError('Token record must be a mapping')
        offline = data.get('offline_access_granted', False)
        if not isinstance(offline, bool):
            raise ValueError('Invalid offline_access_granted field')
        raw_scopes = data['scopes']
        raw_grant_scopes = data['grant_scopes']
        if (isinstance(raw_scopes, (str, bytes)) or not isinstance(raw_scopes, Sequence)
                or any(not is_valid_scope(s) for s in raw_scopes)):
            raise ValueError('Invalid scopes field')
        if (isinstance(raw_grant_scopes, (str, bytes)) or not isinstance(raw_grant_scopes, Sequence)
                or any(not is_valid_scope(s) for s in raw_grant_scopes)):
            raise ValueError('Invalid grant_scopes field')
        expires_in = data['expires_in']
        if expires_in is not None and (isinstance(expires_in, bool) or not isinstance(expires_in, int)):
            raise ValueError('Invalid expires_in field')
        refresh_status = _validate_refresh_status(data['refresh_status'])
        token_type = data['token_type']
        if not isinstance(token_type, str) or not token_type:
            raise ValueError('Invalid token_type field')
        key: ec.EllipticCurvePrivateKey | None = None
        raw_key = data['dpop_key']
        if raw_key is not None:
            if not isinstance(raw_key, str) or not raw_key:
                raise ValueError('Invalid DPoP key')
            try:
                loaded_key = serialization.load_pem_private_key(raw_key.encode(), password=None)
            except (TypeError, ValueError, UnsupportedAlgorithm) as exc:
                raise ValueError('Invalid DPoP key') from exc
            if not _is_p256_key(loaded_key):
                raise ValueError('Invalid DPoP key')
            key = loaded_key
        if token_type.lower() == 'dpop' and key is None:
            raise ValueError('DPoP tokens require a P-256 DPoP key')
        return cls(data['access_token'], token_type, data['refresh_token'], frozenset(raw_scopes), key,
            expires_in, frozenset(raw_grant_scopes), data['issuer'], data['client_id'], refresh_status,
            resource=data.get('resource'), user_id=data.get('user_id'), offline_access_granted=offline)

    def bind_user(self, user_id: str) -> None:
        """Bind credentials to the host-verified pairwise user for this company."""
        if not isinstance(user_id, str) or not user_id or (self.user_id is not None and self.user_id != user_id):
            raise OAuthError('token_user_mismatch')
        self.user_id = user_id

    def dpop(self, method: str, url: str, nonce: str | None = None) -> str:
        if self.dpop_key is None:
            raise OAuthError('dpop_unavailable')
        return _proof(self.dpop_key, method, url, nonce, self.access_token)


def _valid_session_tokens(tokens: Any, *, issuer: str | None, client_id: str, user_id: str | None) -> bool:
    return (isinstance(tokens, Tokens) and tokens.issuer == issuer and tokens.client_id == client_id
            and bool(tokens.user_id) and tokens.user_id == user_id and tokens.refresh_status == 'ready'
            and isinstance(tokens.access_token, str) and bool(tokens.access_token)
            and isinstance(tokens.token_type, str) and tokens.token_type.lower() in ('bearer', 'dpop')
            and (tokens.token_type.lower() != 'dpop' or tokens.dpop_key is not None))


def _token_binding(tokens: Tokens, session: Any, *extra: Any) -> tuple[Any, ...]:
    return (tokens.access_token, tokens.token_type, tokens.dpop_key, frozenset(tokens.scopes),
            frozenset(tokens.grant_scopes), tokens.issuer, tokens.client_id, tokens.user_id,
            tokens.resource, tokens.refresh_status, session.company.identifier,
            session.client_id, session.user_id, session.sid, *extra)


def _proof(key, method, url, nonce=None, access_token=None):
    _url(url)
    p = urlsplit(str(httpx.URL(url)))
    jwk = _p256_jwk(key)
    claims = {'jti': secrets.token_urlsafe(24), 'htm': method.upper(), 'htu': urlunsplit((p.scheme, p.netloc, p.path or '/', '', '')), 'iat': int(time.time())}
    if nonce:
        claims['nonce'] = nonce
    if access_token is not None:
        claims['ath'] = _b64(hashlib.sha256(access_token.encode()).digest())
    return _jwt({'typ': 'dpop+jwt', 'alg': 'ES256', 'jwk': jwk}, claims, key)


class _OAuthClient:
    """Shared issuer, credential and transport handling for one user."""
    def __init__(self, company: DiscoveryResult, client_id: str, signer: Signer, *,
        authorize_destination: Callable[[str], bool] | None = None, http: httpx.AsyncClient | None = None) -> None:
        metadata = company.issuer_metadata
        if not isinstance(metadata, dict) or metadata.get('issuer') != company.identifier:
            raise OAuthError('invalid_issuer')
        _url(client_id)
        self.company, self.client_id, self.signer, self.metadata = company, client_id, signer, metadata
        self.authorize_destination = authorize_destination
        self.http = http or _safe_client()
        self._owns_http = http is None
        self.dpop_key = None
        if 'dpop_signing_alg_values_supported' in metadata:
            if not isinstance(metadata['dpop_signing_alg_values_supported'], list) or 'ES256' not in metadata['dpop_signing_alg_values_supported']:
                raise OAuthError('dpop_unavailable')
            self.dpop_key = ec.generate_private_key(ec.SECP256R1())
        self._requested_offline_access = False
        self._nonce: str | None = None
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        if self._owns_http:
            await self.http.aclose()

    def _assertion(self):
        now = int(time.time())
        key = self.signer.key
        alg = 'PS384' if isinstance(key, rsa.RSAPrivateKey) else 'ES256'
        return _jwt({'alg': alg, 'typ': 'JWT', 'kid': self.signer.key_id},
                    {'iss': self.client_id, 'sub': self.client_id, 'aud': self.company.identifier,
                     'iat': now, 'exp': now + 300, 'jti': secrets.token_urlsafe(24)}, key)

    async def _prepare_endpoint(self, endpoint: Any) -> str:
        _url(endpoint)
        await _assert_safe_url(endpoint)
        if self.authorize_destination is not None:
            await _authorize_url(endpoint, self.authorize_destination)
        return endpoint

    async def _post(self, endpoint, data, *, dpop_key=None, expected_status=None, tokens: Tokens | None = None, on_dispatch=None):
        await self._prepare_endpoint(endpoint)
        rate_key = "oauth:" + (self.company.identifier or "")
        active_nonce = tokens.dpop_nonce(endpoint) if tokens is not None else None
        if active_nonce is None:
            active_nonce = self._nonce
        for attempt in range(2):
            remaining = _rate_limited(rate_key)
            if remaining > 0:
                raise OAuthError("retry_later", retry_after=remaining)
            headers = {'Accept-Encoding': 'identity'}
            if dpop_key:
                headers['DPoP'] = _proof(dpop_key, 'POST', endpoint, active_nonce)
            form = {**data, 'client_id': self.client_id, 'client_assertion_type': _ASSERTION, 'client_assertion': self._assertion()}
            if on_dispatch is not None and attempt == 0:
                on_dispatch()
            try:
                async with self.http.stream('POST', endpoint, data=form, headers=headers, follow_redirects=False, timeout=20) as response:
                    if response.status_code == 429:
                        delay = _retry_delay(response.headers.get('retry-after', ''))
                        retry_after = _rate_limited(rate_key, delay) if delay is not None else None
                        raise OAuthError('retry_later', retry_after=retry_after)
                    raw = await asyncio.wait_for(
                        _read_identity_body(response, 65536, OAuthError('invalid_response'), OAuthError('invalid_response'), strip=False),
                        timeout=20)
                    status, nonce = response.status_code, response.headers.get('DPoP-Nonce')
                parsed = _parse_json_strict(raw) if raw else {}
            except (httpx.TimeoutException, asyncio.TimeoutError):
                raise OAuthError('request_timeout') from None
            except (httpx.HTTPError, ValueError, UnicodeDecodeError):
                raise OAuthError('request_failed') from None
            if not isinstance(parsed, dict):
                raise OAuthError('invalid_response')
            if dpop_key and nonce and _DPOP_NONCE.fullmatch(nonce):
                self._nonce = active_nonce = nonce
                if tokens is not None:
                    tokens.set_dpop_nonce(endpoint, nonce)
                if status == 400 and parsed.get('error') == 'use_dpop_nonce' and attempt == 0:
                    continue
            if status < 200 or status >= 300:
                code = parsed.get('error') if 400 <= status < 500 else None
                allowed = {'authorization_pending', 'slow_down', 'access_denied', 'expired_token', 'invalid_grant', 'invalid_scope', 'invalid_client', 'unauthorized_client', 'invalid_target', 'use_dpop_nonce'}
                raise OAuthError(code if isinstance(code, str) and code in allowed else 'request_failed')
            if expected_status is not None and status != expected_status:
                raise OAuthError('invalid_response')
            return parsed
        raise OAuthError('request_failed')

    def _needs_offline_access(self):
        supported = self.metadata.get('scopes_supported')
        return isinstance(supported, list) and 'offline_access' in supported

    def _business_scopes(self, scopes, *, validate_browser_sign_in: bool = False):
        requested = parse_scopes(scopes) - {'offline_access'}
        if not requested:
            raise ValueError('At least one valid scope is required')
        if validate_browser_sign_in and 'poppy:browser-sign-in' in requested:
            web = self.company.document.get('web')
            if not isinstance(web, dict) or web.get('disabled') is True or not _is_https_url(web.get('browser_session_endpoint')):
                raise OAuthError('invalid_scope')
        return requested

    def _wire_scope(self, scopes, *, include_offline):
        wire = set(scopes)
        if include_offline:
            wire.add('offline_access')
        return ' '.join(sorted(wire))

    def _tokens(self, data, requested, previous, key, grant_scopes=None, resource=None, user_id=None, *, offline_access_requested=False, offline_access_granted=False):
        access, kind, refresh = data.get('access_token'), data.get('token_type'), data.get('refresh_token', previous)
        if not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh or not isinstance(kind, str) or kind.lower() not in ('bearer', 'dpop') or (kind.lower() == 'dpop' and key is None):
            raise OAuthError('invalid_response')
        scope = data.get('scope')
        if scope is None:
            granted = requested
        else:
            try:
                raw_granted = parse_scopes(scope.split(' ') if isinstance(scope, str) else [])
            except ValueError:
                raise OAuthError('invalid_response') from None
            granted = raw_granted - {'offline_access'}
            if not granted:
                raise OAuthError('access_denied' if previous is None else 'invalid_response')
        if not granted <= requested:
            raise OAuthError('invalid_response')
        grant_offline = bool(offline_access_requested) if previous is None else bool(offline_access_granted)
        expiry = data.get('expires_in')
        if expiry is not None and (isinstance(expiry, bool) or not isinstance(expiry, int) or expiry < 0):
            raise OAuthError('invalid_response')
        return Tokens(access, kind, refresh, granted, key, expiry, grant_scopes, self.company.identifier, self.client_id,
                      resource=resource, user_id=user_id, offline_access_granted=grant_offline)

    def _finish_token_issue(self, data: dict[str, Any], requested: frozenset[str] | None) -> Tokens:
        issued = self._tokens(data, requested, None, self.dpop_key,
                              offline_access_requested=self._requested_offline_access)
        if self._nonce:
            issued.set_dpop_nonce(self.metadata['token_endpoint'], self._nonce)
        return issued

    async def refresh(self, tokens: Tokens, *, scopes: ScopeInput | None = None,
        resource: str | None = None) -> Tokens:
        self._check_tokens(tokens)
        requested = tokens.grant_scopes if scopes is None else self._business_scopes(scopes)
        if not requested <= tokens.grant_scopes:
            raise ValueError('Refresh scopes exceed the grant')
        form = {'grant_type': 'refresh_token', 'refresh_token': tokens.refresh_token}
        if scopes is not None:
            form['scope'] = self._wire_scope(requested, include_offline=tokens.offline_access_granted and self._needs_offline_access())
        if resource is not None:
            _url(resource)
            form['resource'] = resource
        async with tokens._refresh_lock:
            if tokens.refresh_status != 'ready':
                raise OAuthError({'unknown': 'refresh_outcome_unknown', 'replaced': 'refresh_token_replaced', 'revoked': 'refresh_token_revoked'}[tokens.refresh_status])
            dispatched = False
            def mark_dispatched():
                nonlocal dispatched
                dispatched = True
                tokens.refresh_status = 'unknown'
            try:
                data = await self._post(self.metadata.get('token_endpoint'), form, dpop_key=tokens.dpop_key,
                                        tokens=tokens, on_dispatch=mark_dispatched)
                refreshed = self._tokens(data, requested, tokens.refresh_token, tokens.dpop_key, tokens.grant_scopes,
                                         resource, tokens.user_id, offline_access_granted=tokens.offline_access_granted)
            except OAuthError as exc:
                if not dispatched or exc.code in {'retry_later', 'invalid_grant', 'invalid_scope', 'invalid_client', 'unauthorized_client', 'invalid_target', 'use_dpop_nonce', 'invalid_metadata'}:
                    tokens.refresh_status = 'ready'
                    raise
                raise OAuthError('refresh_outcome_unknown') from None
            except BaseException:
                if not dispatched:
                    tokens.refresh_status = 'ready'
                raise
            refreshed._dpop_nonces.update(tokens._dpop_nonces)
            tokens.refresh_status = 'replaced'
            return refreshed

    def _check_tokens(self, tokens):
        if not isinstance(tokens, Tokens) or tokens.issuer != self.company.identifier or tokens.client_id != self.client_id:
            raise OAuthError('token_identity_mismatch')

    async def revoke(self, tokens: Tokens) -> None:
        self._check_tokens(tokens)
        async with tokens._refresh_lock:
            if tokens.refresh_status in ('replaced', 'revoked'):
                raise OAuthError('refresh_token_' + tokens.refresh_status)
            previous = tokens.refresh_status
            dispatched = False
            def mark_dispatched():
                nonlocal dispatched
                dispatched = True
                tokens.refresh_status = 'unknown'
            try:
                await self._post(self.metadata.get('revocation_endpoint'), {'token': tokens.refresh_token, 'token_type_hint': 'refresh_token'},
                                 on_dispatch=mark_dispatched)
            except OAuthError as exc:
                if not dispatched or exc.code in {'retry_later', 'invalid_client', 'unauthorized_client', 'invalid_metadata'}:
                    tokens.refresh_status = previous
                raise
            except BaseException:
                if not dispatched:
                    tokens.refresh_status = previous
                raise
            tokens.refresh_status = 'revoked'


class DeviceSignIn(_OAuthClient):
    """One user and one company; host displays the safe verification details."""

    def __init__(self, company: DiscoveryResult, client_id: str, signer: Signer, *,
        authorize_destination: Callable[[str], bool] | None = None, http: httpx.AsyncClient | None = None) -> None:
        super().__init__(company, client_id, signer, authorize_destination=authorize_destination, http=http)
        self._device_code: str | None = None

    async def start(self, scopes: ScopeInput) -> DeviceAuthorizationDetails:
        async with self._lock:
            if self.company.document.get('auth', {}).get('disabled') is True:
                raise OAuthError('sign_in_disabled')
            if _DEVICE_GRANT not in self.metadata.get('grant_types_supported', []):
                raise OAuthError('device_sign_in_unavailable')
            requested_scopes = self._business_scopes(scopes, validate_browser_sign_in=True)
            offline_requested = self._needs_offline_access()
            data = await self._post(self.metadata['device_authorization_endpoint'], {'scope': self._wire_scope(requested_scopes, include_offline=offline_requested)})
            device, user, uri = data.get('device_code'), data.get('user_code'), data.get('verification_uri')
            expires, interval = data.get('expires_in'), data.get('interval', 5)
            if any(not isinstance(v, str) or not v for v in (device, user, uri)) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (expires, interval)):
                raise OAuthError('invalid_response')
            identifier = self.company.identifier
            issuer_host = urlsplit(identifier).hostname if isinstance(identifier, str) else None
            if not issuer_host:
                raise OAuthError('invalid_issuer')
            allowed = (issuer_host.lower().rstrip('.'), self.company.organization['domain'].lower().rstrip('.'))
            def valid_link(link: Any) -> bool:
                raw_host = _url(link).hostname
                if not raw_host:
                    return False
                host = raw_host.lower().rstrip('.')
                return any(host == base or host.endswith('.' + base) for base in allowed)
            if not valid_link(uri) or (data.get('verification_uri_complete') is not None and not valid_link(data['verification_uri_complete'])):
                raise OAuthError('invalid_verification_uri')
            self.requested_scopes = requested_scopes
            self._requested_offline_access = offline_requested
            self._device_code, self._deadline, self._interval = device, time.monotonic() + expires, interval
            self._next_poll = time.monotonic() + interval
            return {'organization': self.company.organization['name'], 'domain': self.company.organization['domain'], 'user_code': user, 'verification_uri': uri, 'verification_uri_complete': data.get('verification_uri_complete'), 'expires_in': expires, 'interval': interval}

    @property
    def poll_after(self) -> float | None:
        """Seconds until the next permitted poll, accounting for slow_down."""
        return max(0.0, self._next_poll - time.monotonic()) if self._device_code else None

    async def poll(self) -> Tokens | None:
        async with self._lock:
            if not self._device_code or time.monotonic() >= self._deadline:
                self._device_code = None
                raise OAuthError('expired_token')
            delay = self._next_poll - time.monotonic()
            if delay > 0:
                raise OAuthError('poll_too_early')
            self._next_poll = time.monotonic() + self._interval
            try:
                data = await self._post(self.metadata['token_endpoint'], {'grant_type': _DEVICE_GRANT, 'device_code': self._device_code}, dpop_key=self.dpop_key)
            except OAuthError as exc:
                if exc.code in ('slow_down', 'request_timeout'):
                    self._interval = self._interval * 2 if exc.code == 'request_timeout' else self._interval + 5
                    self._next_poll = time.monotonic() + self._interval
                if exc.code in ('access_denied', 'expired_token'):
                    self._device_code = None
                raise
            self._device_code = None
            return self._finish_token_issue(data, self.requested_scopes)


class DirectSignIn(_OAuthClient):
    """One pending authorization request, held by the host for one user."""
    def __init__(self, company: DiscoveryResult, client_id: str, signer: Signer, *, redirect_uri: str,
        registered_redirect_uris: ScopeInput, authorize_callback: Callable[[Any], bool],
        authorize_destination: Callable[[str], bool] | None = None, http: httpx.AsyncClient | None = None) -> None:
        if not callable(authorize_callback):
            raise ValueError('Trusted callback authorization is required')
        if not isinstance(registered_redirect_uris, (list, tuple, set, frozenset)):
            raise ValueError('Redirect URI must match a registered URI')
        client_host = _url(client_id).hostname
        if not client_host:
            raise ValueError('Invalid redirect URI')
        parts, static, loopback = _validate_redirect_uri(redirect_uri, client_host)
        registered = redirect_uri in registered_redirect_uris
        if not registered and parts.scheme == 'http' and loopback:
            for candidate in registered_redirect_uris:
                try:
                    original, _, cand_loopback = _validate_redirect_uri(candidate, client_host)
                except ValueError:
                    continue
                if (original.scheme == 'http' and cand_loopback and original.hostname == parts.hostname
                        and original.path == parts.path and original.query == parts.query):
                    registered = True
                    break
        if not registered:
            raise ValueError('Invalid redirect URI: must match a registered URI')
        super().__init__(company, client_id, signer, authorize_destination=authorize_destination, http=http)
        self.authorize_callback = authorize_callback
        self.redirect_uri = redirect_uri
        self._redirect_parts = parts
        self._redirect_query = static
        self._state: str | None = None
        self._verifier: str | None = None
        self._requested_scopes: frozenset[str] | None = None

    def preflight(self, scopes: ScopeInput) -> frozenset[str]:
        """Validate Direct Sign-In preconditions and requested scopes before network calls."""
        doc = self.company.document if isinstance(self.company.document, dict) else {}
        auth = doc.get('auth')
        if isinstance(auth, dict) and auth.get('disabled') is True:
            raise OAuthError('sign_in_disabled')
        grants = self.metadata.get('grant_types_supported', []) if isinstance(self.metadata, dict) else []
        if not isinstance(grants, list) or 'authorization_code' not in grants:
            raise OAuthError('direct_sign_in_unavailable')
        return self._business_scopes(scopes, validate_browser_sign_in=True)

    async def start(self, scopes: ScopeInput) -> DirectAuthorizationDetails:
        async with self._lock:
            requested = self.preflight(scopes)
            offline_requested = self._needs_offline_access()
            endpoint = self.metadata.get('authorization_endpoint')
            parts = _url(endpoint)
            if self.authorize_destination is not None:
                await _authorize_url(endpoint, self.authorize_destination)
            try:
                existing = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=100)
            except ValueError:
                raise OAuthError('invalid_metadata') from None
            reserved = {'response_type', 'client_id', 'redirect_uri', 'scope', 'state', 'code_challenge', 'code_challenge_method', 'request_uri', 'prompt'}
            if any(key in reserved for key, _ in existing):
                raise OAuthError('invalid_metadata')
            verifier = secrets.token_urlsafe(64)
            state = secrets.token_urlsafe(32)
            params = {'response_type': 'code', 'client_id': self.client_id, 'redirect_uri': self.redirect_uri,
                      'scope': self._wire_scope(requested, include_offline=offline_requested), 'state': state,
                      'code_challenge': _b64(hashlib.sha256(verifier.encode('ascii')).digest()),
                      'code_challenge_method': 'S256', 'prompt': 'consent'}
            par = self.metadata.get('pushed_authorization_request_endpoint')
            if self.metadata.get('require_pushed_authorization_requests') is True and not par:
                raise OAuthError('par_required')
            if par:
                result = await self._post(par, params, dpop_key=self.dpop_key, expected_status=201)
                request_uri, expires = result.get('request_uri'), result.get('expires_in')
                try:
                    if (not isinstance(request_uri, str) or len(request_uri) > 4096 or not urlsplit(request_uri).scheme
                            or any(ord(c) < 33 or ord(c) == 127 for c in request_uri)
                            or isinstance(expires, bool) or not isinstance(expires, int) or expires <= 0):
                        raise ValueError
                except ValueError:
                    raise OAuthError('invalid_response') from None
                params = {'client_id': self.client_id, 'request_uri': request_uri}
            else:
                expires = None
            url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(existing + list(params.items())), ''))
            await _assert_safe_url(url)
            self._state, self._verifier, self._requested_scopes = state, verifier, requested
            self._requested_offline_access = offline_requested
            return {'authorization_url': url, 'expires_in': expires}

    async def finish(self, callback_url: str, *, provenance: Any) -> Tokens:
        async with self._lock:
            if self._state is None:
                raise OAuthError('authorization_not_pending')
            try:
                parts = urlsplit(callback_url)
                expected = self._redirect_parts
                if (parts.scheme, parts.netloc, parts.path) != (expected.scheme, expected.netloc, expected.path) or parts.fragment:
                    raise ValueError
                pairs = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=100)
                for item in self._redirect_query:
                    pairs.remove(item)
                values = {}
                for key, value in pairs:
                    if key in {'state', 'iss', 'code', 'error'}:
                        if key in values:
                            raise ValueError
                        values[key] = value
                if not secrets.compare_digest(values.get('state', ''), self._state) or values.get('iss') != self.company.identifier:
                    raise ValueError
                if bool(values.get('code')) == bool(values.get('error')):
                    raise ValueError
            except (ValueError, TypeError):
                raise OAuthError('invalid_authorization_response') from None
            verifier, requested = self._verifier, self._requested_scopes
            self._state = self._verifier = None
            try:
                approved = provenance is not None and await asyncio.to_thread(self.authorize_callback, provenance)
            except Exception:
                raise OAuthError('callback_not_authorized') from None
            if approved is not True:
                raise OAuthError('callback_not_authorized')
            if 'error' in values:
                raise OAuthError('access_denied' if values['error'] == 'access_denied' else 'authorization_failed')
            data = await self._post(self.metadata['token_endpoint'], {'grant_type': 'authorization_code', 'code': values['code'],
                                    'redirect_uri': self.redirect_uri, 'code_verifier': verifier}, dpop_key=self.dpop_key)
            return self._finish_token_issue(data, requested)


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
    """Single-use RFC 8252 loopback HTTP callback receiver for Direct Sign-In."""

    def __init__(self) -> None:
        self.ticket = secrets.token_urlsafe(32)
        self.cookie_name = 'poppy_' + secrets.token_hex(12)
        self.cookie = secrets.token_urlsafe(32)
        self.authorization_url: str | None = None
        self.start: Callable[[], Awaitable[str]] | None = None
        self.server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.redirect_uri: str = ''
        self._has_opened = False
        self._closed = False
        self.opened = False
        self.claimed = False
        self.complete: Callable[[str], Awaitable[Any]] | None = None
        self.handlers: set[asyncio.Task[None]] = set()
        loop = asyncio.get_running_loop()
        self.launched: asyncio.Future[None] = loop.create_future()
        self.callback: asyncio.Future[Any] = loop.create_future()

    async def open(self, port: int) -> DirectLoopback:
        if self._closed:
            raise RuntimeError('DirectLoopback is already closed')
        if self._has_opened or self.server is not None:
            raise RuntimeError('DirectLoopback is single-use and already opened')
        self._has_opened = True
        server = await asyncio.start_server(self._accept, '127.0.0.1', port, limit=16384)
        if self._closed:
            server.close()
            await server.wait_closed()
            raise RuntimeError('DirectLoopback was closed during startup')
        self.server = server
        self.port = server.sockets[0].getsockname()[1]
        self.redirect_uri = f'http://127.0.0.1:{self.port}/callback'
        return self

    @property
    def launch_url(self) -> str:
        return f'http://127.0.0.1:{self.port}/start/{self.ticket}'

    async def close(self) -> None:
        self._closed = True
        server = self.server
        self.server = None
        if server is not None:
            server.close()
        handlers = list(self.handlers)
        for handler in handlers:
            handler.cancel()
        if handlers:
            await asyncio.gather(*handlers, return_exceptions=True)
        if server is not None:
            await server.wait_closed()
        if not self.launched.done():
            self.launched.cancel()
        if not self.callback.done():
            self.callback.cancel()

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle(reader, writer))
        self.handlers.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            writer.close()
            self.handlers.discard(done)
            if (not done.cancelled() and (error := done.exception()) is not None
                    and not isinstance(error, ConnectionError) and not self.callback.done()):
                self.callback.set_exception(error)

        task.add_done_callback(finished)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        completion: tuple[bool, Any] | None = None
        launch_consumed = False
        status: str | None = None
        response_bytes: bytes | None = None

        def fail_launch(exc: BaseException) -> None:
            nonlocal completion
            if launch_consumed and completion is None and not self.launched.done():
                completion = (False, exc)

        try:
            raw = await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), 5)
            lines = raw.decode('iso-8859-1').split('\r\n')
            method, target, version = lines[0].split(' ')
            headers: dict[str, str] = {}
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
            extra: list[tuple[str, str]] = []
            content_type = 'text/plain; charset=utf-8'
            policy = "default-src 'none'"
            if (secrets.compare_digest(path.path.encode('utf-8'), ('/start/' + self.ticket).encode('ascii'))
                    and not path.query and not self.opened and (self.authorization_url or self.start)):
                self.opened = launch_consumed = True
                location: Any
                if self.authorization_url is None and self.start is not None:
                    try:
                        location = await self.start()
                    except Exception as exc:
                        completion = (False, exc)
                        raise ValueError('start failed') from None
                else:
                    location = self.authorization_url
                if not isinstance(location, str) or not location or not location.isascii() or '\r' in location or '\n' in location:
                    completion = (False, ValueError('Invalid authorization URL'))
                    raise ValueError('invalid authorization URL')
                self.authorization_url = location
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
            resp_lines = [f'HTTP/1.1 {status}', 'Content-Type: ' + content_type, 'Cache-Control: no-store',
                'Referrer-Policy: no-referrer', 'Content-Security-Policy: ' + policy, 'Connection: close',
                f'Content-Length: {len(body)}']
            resp_lines.extend(f'{key}: {value}' for key, value in extra)
            response_bytes = ('\r\n'.join(resp_lines) + '\r\n\r\n').encode('ascii') + body
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, UnicodeError, ValueError) as exc:
            fail_launch(exc)
            try:
                writer.write(b'HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
                await asyncio.wait_for(writer.drain(), 5)
            except (OSError, asyncio.TimeoutError):
                pass
        except Exception as exc:
            fail_launch(exc)
            raise
        else:
            try:
                assert response_bytes is not None
                writer.write(response_bytes)
                await asyncio.wait_for(writer.drain(), 5)
            except asyncio.TimeoutError as exc:
                fail_launch(exc)
            except Exception as exc:
                fail_launch(exc)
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


def _call_persist(persist: Callable[[Tokens, str | None], None], tokens: Tokens, status: str | None) -> None:
    fn: Callable[[Tokens, str | None], Any] = persist
    result = fn(tokens, status)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError('persist callback must be synchronous')


async def refresh_persisted(
    client: Any,
    tokens: Tokens,
    *,
    persist: Callable[[Tokens, str | None], None],
    scopes: ScopeInput | None = None,
    resource: str | None = None,
) -> Tokens:
    """Refresh *tokens* with crash-safe durability, persisting ``'unknown'`` synchronously before dispatch."""
    if inspect.iscoroutinefunction(persist):
        raise TypeError('persist callback must be synchronous')
    if isinstance(tokens, Tokens):
        status = _validate_refresh_status(tokens.refresh_status)
        if status != 'ready':
            raise OAuthError(
                {'unknown': 'refresh_outcome_unknown', 'replaced': 'refresh_token_replaced', 'revoked': 'refresh_token_revoked'}[status])
        if scopes is not None:
            needed = parse_scopes(scopes) - {'offline_access'}
            if not needed:
                raise ValueError('At least one valid scope is required')
            if not needed <= tokens.grant_scopes:
                raise ValueError('Refresh scopes exceed the grant')
    _call_persist(persist, tokens, 'unknown')
    try:
        if scopes is None and resource is None:
            refreshed = await client.refresh(tokens)
        else:
            refreshed = await client.refresh(tokens, scopes=scopes, resource=resource)
    except BaseException:
        _call_persist(persist, tokens, getattr(tokens, 'refresh_status', 'unknown'))
        raise
    _call_persist(persist, refreshed, None)
    return refreshed


async def revoke_persisted(
    client: Any,
    tokens: Tokens,
    *,
    persist: Callable[[Tokens, str | None], None],
) -> None:
    """Revoke *tokens* with crash-safe durability, persisting ``'unknown'`` synchronously before dispatch."""
    if inspect.iscoroutinefunction(persist):
        raise TypeError('persist callback must be synchronous')
    if isinstance(tokens, Tokens):
        status = _validate_refresh_status(tokens.refresh_status)
        if status in ('replaced', 'revoked'):
            raise OAuthError('refresh_token_' + status)
    _call_persist(persist, tokens, 'unknown')
    try:
        await client.revoke(tokens)
    finally:
        _call_persist(persist, tokens, getattr(tokens, 'refresh_status', 'unknown'))


def _normalize_scope_hint(value: Any) -> ScopeHint | None:
    if not isinstance(value, Mapping):
        return None
    changes, personal_data = value.get('changes'), value.get('personal_data')
    if not isinstance(changes, str) or not isinstance(personal_data, bool):
        return None
    normalized: Literal['none', 'reversible', 'irreversible'] = (
        'none' if changes == 'none' else ('reversible' if changes == 'reversible' else 'irreversible'))
    return {'changes': normalized, 'personal_data': personal_data}


def normalize_scope_hints(
    raw: Any,
    *,
    max_scopes: int = 20,
    max_scope_length: int | None = 200,
) -> tuple[dict[str, ScopeHint] | None, bool]:
    """Normalize and bound a Poppy ``auth.scope_hints`` mapping, returning ``(hints, incomplete)``."""
    if not isinstance(raw, Mapping):
        return None, False
    entries = list(islice(raw.items(), max_scopes))
    hints: dict[str, ScopeHint] = {}
    for name, value in entries:
        normalized = _normalize_scope_hint(value) if is_valid_scope(name, max_length=max_scope_length) else None
        if normalized is not None:
            hints[name] = normalized
    return hints, len(raw) > max_scopes or len(hints) != len(entries)


def sign_in_capabilities(
    company: Any,
    *,
    max_scopes: int = 20,
    max_scope_length: int | None = 200,
    max_description_length: int = 500,
) -> SignInCapabilities:
    """Summarize public OAuth sign-in grants and bounded scope metadata without exposing URLs."""
    document = getattr(company, 'document', None)
    auth = document.get('auth', {}) if isinstance(document, dict) else {}
    disabled = isinstance(auth, dict) and auth.get('disabled') is True
    metadata = getattr(company, 'issuer_metadata', None)
    identifier = getattr(company, 'identifier', None)
    verified = isinstance(metadata, dict) and isinstance(identifier, str) and metadata.get('issuer') == identifier
    grants = metadata.get('grant_types_supported') if verified and isinstance(metadata, dict) else None
    known = isinstance(grants, list) and all(isinstance(grant, str) for grant in grants)

    def advertised(grant: str) -> bool | None:
        return grant in grants if known and isinstance(grants, list) else None

    dpop_supported = True
    par_advertised = False
    par_required = False
    if verified and isinstance(metadata, dict):
        if 'dpop_signing_alg_values_supported' in metadata:
            dpop_algs = metadata['dpop_signing_alg_values_supported']
            dpop_supported = isinstance(dpop_algs, list) and 'ES256' in dpop_algs
        par_advertised = bool(metadata.get('pushed_authorization_request_endpoint'))
        par_required = metadata.get('require_pushed_authorization_requests') is True

    descriptions = auth.get('scopes') if isinstance(auth, dict) else None
    desc_entries = list(islice(descriptions.items(), max_scopes)) if isinstance(descriptions, dict) else []
    scope_descriptions = [
        {'name': name, 'description': desc[:max_description_length], 'description_truncated': len(desc) > max_description_length}
        for name, desc in desc_entries
        if is_valid_scope(name, max_length=max_scope_length) and isinstance(desc, str)]

    hints, hints_incomplete = normalize_scope_hints(
        auth.get('scope_hints') if isinstance(auth, dict) else None,
        max_scopes=max_scopes,
        max_scope_length=max_scope_length,
    )

    supported = metadata.get('scopes_supported') if verified and isinstance(metadata, dict) else None
    issuer_names = [name for name in supported[:max_scopes] if is_valid_scope(name, max_length=max_scope_length)] if isinstance(supported, list) else []

    prm = getattr(company, 'protected_resource_metadata', None)
    organization = getattr(company, 'organization', None)
    domain = organization.get('domain') if isinstance(organization, dict) else None
    prm_verified = isinstance(prm, dict) and isinstance(domain, str) and prm.get('resource') == f'https://{domain.lower()}'
    resource_supported = prm.get('scopes_supported') if prm_verified and isinstance(prm, dict) else None
    resource_names = (
        [name for name in resource_supported[:max_scopes] if is_valid_scope(name, max_length=max_scope_length)]
        if isinstance(resource_supported, list) else [])
    direct_adv = advertised('authorization_code')
    device_adv = advertised(_DEVICE_GRANT)
    direct_endpoint = bool(verified and isinstance(metadata, dict) and metadata.get('authorization_endpoint'))
    device_endpoint = bool(verified and isinstance(metadata, dict) and metadata.get('device_authorization_endpoint'))
    direct_enabled = False if (disabled or not dpop_supported or (par_required and not par_advertised)) else direct_adv
    device_enabled = False if (disabled or not dpop_supported) else device_adv
    version = getattr(company, 'protocol_version', None)
    return {
        'scope_descriptions': scope_descriptions if isinstance(descriptions, dict) else None,
        'scope_descriptions_incomplete': isinstance(descriptions, dict) and (len(descriptions) > max_scopes or len(scope_descriptions) != len(desc_entries)),
        'scope_hints': hints,
        'scope_hints_incomplete': hints_incomplete,
        'issuer_scopes_supported': issuer_names if isinstance(supported, list) else None,
        'issuer_scopes_incomplete': isinstance(supported, list) and (len(supported) > max_scopes or len(issuer_names) != len(supported)),
        'resource_scopes_supported': resource_names if isinstance(resource_supported, list) else None,
        'resource_scopes_incomplete': isinstance(resource_supported, list) and (len(resource_supported) > max_scopes or len(resource_names) != len(resource_supported)),
        'sign_in_disabled': disabled,
        'issuer_metadata_verified': verified,
        'dpop_supported': dpop_supported,
        'par_advertised': par_advertised,
        'par_required': par_required,
        'direct': {
            'advertised': direct_adv,
            'enabled': direct_enabled,
            'endpoint_advertised': direct_endpoint,
            'sdk_flow_implemented': True,
        },
        'device': {
            'advertised': device_adv,
            'enabled': device_enabled,
            'endpoint_advertised': device_endpoint,
            'sdk_flow_implemented': True,
        },
        'poppy_1x': isinstance(version, str) and version.startswith('1.'),
    }


def available_sign_in_flows(company: Any) -> list[str]:
    """Return human-readable OAuth sign-in flow labels usable against *company*."""
    caps = sign_in_capabilities(company)
    if not caps['issuer_metadata_verified']:
        return []
    flows: list[str] = []
    if caps['direct']['enabled'] is True and caps['direct']['endpoint_advertised']:
        flows.append('direct' + (' (PAR)' if caps['par_advertised'] else ''))
    if caps['device']['enabled'] is True and caps['device']['endpoint_advertised']:
        flows.append('device')
    return flows


def company_scopes(company: DiscoveryResult, *,
    openapi_documents: Sequence[Mapping[str, Any]] = ()) -> dict[str, CompanyScopeInfo]:
    """Merge advertised scope names, descriptions, and normalized scope_hints per Poppy 1.0 §4.7."""
    scopes: dict[str, CompanyScopeInfo] = {}

    def ensure(name: str) -> CompanyScopeInfo | None:
        if name == 'offline_access' or not is_valid_scope(name):
            return None
        return scopes.setdefault(name, {'description': None, 'hint': None})

    for metadata in (getattr(company, 'issuer_metadata', None), getattr(company, 'protected_resource_metadata', None)):
        supported = metadata.get('scopes_supported') if isinstance(metadata, Mapping) else None
        if isinstance(supported, list):
            for name in supported:
                ensure(name)

    for doc in openapi_documents:
        if not isinstance(doc, Mapping):
            continue
        components = doc.get('components')
        schemes = components.get('securitySchemes') if isinstance(components, Mapping) else None
        if not isinstance(schemes, Mapping):
            continue
        for scheme in schemes.values():
            if not isinstance(scheme, Mapping) or scheme.get('type') != 'oauth2':
                continue
            flows = scheme.get('flows')
            if not isinstance(flows, Mapping):
                continue
            for flow in flows.values():
                flow_scopes = flow.get('scopes') if isinstance(flow, Mapping) else None
                if not isinstance(flow_scopes, Mapping):
                    continue
                for name, desc in flow_scopes.items():
                    entry = ensure(name)
                    if entry is not None and isinstance(desc, str) and entry['description'] is None:
                        entry['description'] = desc

    auth = company.document.get('auth') if isinstance(getattr(company, 'document', None), Mapping) else None
    if isinstance(auth, Mapping):
        raw_scopes = auth.get('scopes')
        if isinstance(raw_scopes, Mapping):
            for name, desc in raw_scopes.items():
                entry = ensure(name)
                if entry is not None and isinstance(desc, str):
                    entry['description'] = desc
        raw_hints = auth.get('scope_hints')
        if isinstance(raw_hints, Mapping):
            for name, hint in raw_hints.items():
                normalized = _normalize_scope_hint(hint)
                entry = ensure(name) if normalized is not None else None
                if entry is not None and normalized is not None:
                    entry['hint'] = normalized
    return scopes
