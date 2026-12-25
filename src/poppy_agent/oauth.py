"""Host-controlled OAuth authorization; credentials remain with the host."""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import re
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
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
from .conversation import _b64, _jwt, _p256_jwk

if TYPE_CHECKING:
    from . import DiscoveryResult
    from .conversation import Signer

__all__ = [
    "CompanyScopeInfo",
    "DeviceAuthorizationDetails",
    "DeviceSignIn",
    "DirectAuthorizationDetails",
    "DirectSignIn",
    "OAuthError",
    "ScopeHint",
    "ScopeInput",
    "Tokens",
    "company_scopes",
    "fetch_client_metadata",
    "is_valid_scope",
    "parse_scopes",
]

_DEVICE_GRANT = 'urn:ietf:params:oauth:grant-type:device_code'
_ASSERTION = 'urn:ietf:params:oauth:client-assertion-type:jwt-bearer'
_SCOPE_TOKEN = r'[\x21\x23-\x5b\x5d-\x7e]+'
_SCOPE = re.compile(rf'^{_SCOPE_TOKEN}$')
_SCOPE_LIST = re.compile(rf'^{_SCOPE_TOKEN}(?: {_SCOPE_TOKEN})*$')
_DPOP_NONCE = re.compile(r'^[\x21-\x7e]{1,1024}$')
_MCP_SESSION_ID = re.compile(r'^[\x21-\x7e]{1,256}$')
ScopeInput: TypeAlias = list[str] | tuple[str, ...] | set[str] | frozenset[str]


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


def parse_scopes(value: ScopeInput) -> frozenset[str]:
    """Validate and return a non-empty frozenset of RFC 6749 OAuth scope tokens."""
    if not isinstance(value, (list, tuple, set, frozenset)) or not value or any(not is_valid_scope(s) for s in value):
        raise ValueError('At least one valid scope is required')
    return frozenset(value)


_scopes = parse_scopes


async def fetch_client_metadata(
    client_id: str,
    *,
    authorize_url: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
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
    def __init__(
        self,
        access_token: str,
        token_type: str,
        refresh_token: str | None,
        scopes: set[str] | frozenset[str],
        dpop_key: ec.EllipticCurvePrivateKey | None,
        expires_in: int | None = None,
        grant_scopes: set[str] | frozenset[str] | None = None,
        issuer: str | None = None,
        client_id: str | None = None,
        refresh_status: str = "ready",
        resource: str | None = None,
        user_id: str | None = None,
        offline_access_granted: bool = False,
    ) -> None:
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
        try:
            parts = urlsplit(url)
            if not parts.scheme or not parts.netloc:
                return None
            return self._dpop_nonces.get(f'{parts.scheme}://{parts.netloc}')
        except ValueError:
            return None

    def set_dpop_nonce(self, url: str, nonce: str) -> None:
        """Cache a validated DPoP nonce for the URL's origin."""
        if not isinstance(nonce, str) or not _DPOP_NONCE.fullmatch(nonce):
            return
        try:
            parts = urlsplit(url)
            if not parts.scheme or not parts.netloc:
                return
            origin = f'{parts.scheme}://{parts.netloc}'
        except ValueError:
            return
        if origin not in self._dpop_nonces and len(self._dpop_nonces) >= 64:
            self._dpop_nonces.pop(next(iter(self._dpop_nonces)))
        self._dpop_nonces[origin] = nonce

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
    def __init__(
        self,
        company: DiscoveryResult,
        client_id: str,
        signer: Signer,
        *,
        authorize_destination: Callable[[str], bool] | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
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
        self._device_code = None
        self._requested_offline_access = False
        self._nonce = None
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
            if remaining is None or remaining > 0:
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
                        remaining = _rate_limited(rate_key, delay) if delay is not None else None
                        raise OAuthError('retry_later', retry_after=remaining)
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
        requested = _scopes(scopes) - {'offline_access'}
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
                raw_granted = _scopes(scope.split(' ') if isinstance(scope, str) else [])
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

    async def refresh(
        self,
        tokens: Tokens,
        *,
        scopes: ScopeInput | None = None,
        resource: str | None = None,
    ) -> Tokens:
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
            issued = self._tokens(data, self.requested_scopes, None, self.dpop_key,
                                  offline_access_requested=self._requested_offline_access)
            if self._nonce:
                issued.set_dpop_nonce(self.metadata['token_endpoint'], self._nonce)
            return issued



class DirectSignIn(_OAuthClient):
    """One pending authorization request, held by the host for one user."""
    def __init__(
        self,
        company: DiscoveryResult,
        client_id: str,
        signer: Signer,
        *,
        redirect_uri: str,
        registered_redirect_uris: ScopeInput,
        authorize_callback: Callable[[Any], bool],
        authorize_destination: Callable[[str], bool] | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        if not callable(authorize_callback):
            raise ValueError('Trusted callback authorization is required')
        if not isinstance(registered_redirect_uris, (list, tuple, set, frozenset)):
            raise ValueError('Redirect URI must match a registered URI')
        try:
            parts = urlsplit(redirect_uri)
            loopback = False
            if parts.hostname:
                try:
                    loopback = ipaddress.ip_address(parts.hostname).is_loopback
                except ValueError:
                    pass
            if (not parts.hostname or parts.username is not None or parts.password is not None or parts.fragment
                    or not (parts.scheme == 'https' or (parts.scheme == 'http' and loopback))):
                raise ValueError
            _ = parts.port
            client_host = _url(client_id).hostname
            if not client_host or (parts.scheme == 'https' and parts.hostname.lower() != client_host.lower()):
                raise ValueError
            registered = redirect_uri in registered_redirect_uris
            if not registered and parts.scheme == 'http' and loopback:
                for candidate in registered_redirect_uris:
                    try:
                        original = urlsplit(candidate)
                        _ = original.port
                        if (original.scheme == 'http' and original.hostname == parts.hostname
                                and original.username is None and original.password is None and not original.fragment
                                and original.path == parts.path and original.query == parts.query):
                            registered = True
                            break
                    except (TypeError, ValueError):
                        continue
            if not registered:
                raise ValueError('Redirect URI must match a registered URI')
            static = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=100)
            if any(k in {'state', 'iss', 'code', 'error'} for k, _ in static):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError('Invalid redirect URI') from None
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
            issued = self._tokens(data, requested, None, self.dpop_key,
                                  offline_access_requested=self._requested_offline_access)
            if self._nonce:
                issued.set_dpop_nonce(self.metadata['token_endpoint'], self._nonce)
            return issued


def company_scopes(
    company: DiscoveryResult,
    *,
    openapi_documents: Sequence[Mapping[str, Any]] = (),
) -> dict[str, CompanyScopeInfo]:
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
                if not isinstance(hint, Mapping):
                    continue
                changes = hint.get('changes')
                personal_data = hint.get('personal_data')
                if not isinstance(changes, str) or not isinstance(personal_data, bool):
                    continue
                entry = ensure(name)
                if entry is not None:
                    normalized_changes: Literal["none", "reversible", "irreversible"] = (
                        "none" if changes == "none" else ("reversible" if changes == "reversible" else "irreversible")
                    )
                    entry['hint'] = {
                        'changes': normalized_changes,
                        'personal_data': personal_data,
                    }
    return scopes
