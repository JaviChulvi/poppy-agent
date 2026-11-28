"""Host-controlled device authorization; credentials never enter model-facing output."""
import asyncio
import hashlib
import json
import re
import secrets
import time
from urllib.parse import urlsplit, urlunsplit

import httpx
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from . import _assert_safe_url, _authorize_url, _rate_limited, _retry_delay, _safe_client
from .conversation import _b64, _jwt

_DEVICE_GRANT = 'urn:ietf:params:oauth:grant-type:device_code'
_ASSERTION = 'urn:ietf:params:oauth:client-assertion-type:jwt-bearer'
_SCOPE = re.compile(r'^[\x21\x23-\x5b\x5d-\x7e]+$')


class OAuthError(Exception):
    """A sanitized authorization error. The code never contains server text."""
    def __init__(self, code, *, retry_after=None):
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


def _scopes(value):
    if not isinstance(value, (list, tuple, set, frozenset)) or not value or any(not isinstance(s, str) or not _SCOPE.fullmatch(s) for s in value):
        raise ValueError('At least one valid scope is required')
    return frozenset(value)


def _url(value):
    try:
        p = urlsplit(value)
        if p.scheme != 'https' or not p.hostname or p.username is not None or p.password is not None or p.port not in (None, 443) or p.fragment:
            raise ValueError
        return p
    except (TypeError, ValueError):
        raise OAuthError('invalid_metadata') from None


class Tokens:
    """Credentials for one user. Persist securely together with the DPoP key."""
    def __init__(self, access_token, token_type, refresh_token, scopes, dpop_key, expires_in=None, grant_scopes=None, issuer=None, client_id=None, refresh_status="ready", resource=None):
        self.access_token, self.token_type, self.refresh_token = access_token, token_type, refresh_token
        self.scopes, self.dpop_key, self.expires_in = scopes, dpop_key, expires_in
        self.grant_scopes = grant_scopes if grant_scopes is not None else scopes
        self.issuer, self.client_id = issuer, client_id
        self.resource = resource
        if refresh_status not in ("ready", "unknown", "replaced", "revoked"):
            raise ValueError("Invalid refresh status")
        self.refresh_status = refresh_status
        self._refresh_lock = asyncio.Lock()

    def dpop(self, method, url, nonce=None):
        if self.dpop_key is None:
            raise OAuthError('dpop_unavailable')
        return _proof(self.dpop_key, method, url, nonce, self.access_token)


def _proof(key, method, url, nonce=None, access_token=None):
    p = _url(url)
    numbers = key.public_key().public_numbers()
    jwk = {'kty': 'EC', 'crv': 'P-256', 'x': _b64(numbers.x.to_bytes(32, 'big')), 'y': _b64(numbers.y.to_bytes(32, 'big'))}
    claims = {'jti': secrets.token_urlsafe(24), 'htm': method.upper(), 'htu': urlunsplit((p.scheme, p.netloc, p.path or '/', '', '')), 'iat': int(time.time())}
    if nonce:
        claims['nonce'] = nonce
    if access_token is not None:
        claims['ath'] = _b64(hashlib.sha256(access_token.encode()).digest())
    return _jwt({'typ': 'dpop+jwt', 'alg': 'ES256', 'jwk': jwk}, claims, key)


class DeviceSignIn:
    """One user and one company; host displays the safe verification details."""
    def __init__(self, company, client_id, signer, *, authorize_destination=None, http=None):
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
        self._nonce = None
        self._lock = asyncio.Lock()

    async def aclose(self):
        if self._owns_http:
            await self.http.aclose()

    def _assertion(self):
        now = int(time.time())
        key = self.signer.key
        alg = 'PS384' if isinstance(key, rsa.RSAPrivateKey) else 'ES256'
        return _jwt({'alg': alg, 'typ': 'JWT', 'kid': self.signer.key_id},
                    {'iss': self.client_id, 'sub': self.client_id, 'aud': self.company.identifier,
                     'iat': now, 'exp': now + 300, 'jti': secrets.token_urlsafe(24)}, key)

    async def _post(self, endpoint, data, *, dpop_key=None):
        _url(endpoint)
        await _assert_safe_url(endpoint)
        if self.authorize_destination is not None:
            await _authorize_url(endpoint, self.authorize_destination)
        for attempt in range(2):
            remaining = _rate_limited("oauth:" + self.company.identifier)
            if remaining is None or remaining > 0:
                raise OAuthError("retry_later", retry_after=remaining)
            headers = {'Accept-Encoding': 'identity'}
            if dpop_key:
                headers['DPoP'] = _proof(dpop_key, 'POST', endpoint, self._nonce)
            form = {**data, 'client_id': self.client_id, 'client_assertion_type': _ASSERTION, 'client_assertion': self._assertion()}
            try:
                async with self.http.stream('POST', endpoint, data=form, headers=headers, follow_redirects=False, timeout=20) as response:
                    if response.status_code == 429:
                        delay = _retry_delay(response.headers.get('retry-after', ''))
                        remaining = _rate_limited('oauth:' + self.company.identifier, delay) if delay is not None else None
                        raise OAuthError('retry_later', retry_after=remaining)
                    if response.headers.get('content-encoding', 'identity').lower() != 'identity':
                        raise OAuthError('invalid_response')
                    async def read_body():
                        raw = bytearray()
                        async for chunk in response.aiter_bytes():
                            raw.extend(chunk)
                            if len(raw) > 65536:
                                raise OAuthError('invalid_response')
                        return raw
                    raw = await asyncio.wait_for(read_body(), timeout=20)
                    status, nonce = response.status_code, response.headers.get('DPoP-Nonce')
                parsed = json.loads(raw) if raw else {}
            except (httpx.TimeoutException, asyncio.TimeoutError):
                raise OAuthError('request_timeout') from None
            except (httpx.HTTPError, ValueError, UnicodeDecodeError):
                raise OAuthError('request_failed') from None
            if not isinstance(parsed, dict):
                raise OAuthError('invalid_response')
            if dpop_key and nonce and len(nonce) <= 1024:
                self._nonce = nonce
            if status == 400 and parsed.get('error') == 'use_dpop_nonce' and nonce and dpop_key and attempt == 0:
                continue
            if status < 200 or status >= 300:
                code = parsed.get('error') if 400 <= status < 500 else None
                allowed = {'authorization_pending', 'slow_down', 'access_denied', 'expired_token', 'invalid_grant', 'invalid_scope', 'invalid_client', 'unauthorized_client', 'invalid_target', 'use_dpop_nonce'}
                raise OAuthError(code if isinstance(code, str) and code in allowed else 'request_failed')
            return parsed
        raise OAuthError('request_failed')

    async def start(self, scopes):
        async with self._lock:
            if self.company.document.get('auth', {}).get('disabled') is True:
                raise OAuthError('sign_in_disabled')
            if _DEVICE_GRANT not in self.metadata.get('grant_types_supported', []):
                raise OAuthError('device_sign_in_unavailable')
            requested_scopes = _scopes(scopes)
            data = await self._post(self.metadata['device_authorization_endpoint'], {'scope': ' '.join(sorted(requested_scopes))})
            device, user, uri = data.get('device_code'), data.get('user_code'), data.get('verification_uri')
            expires, interval = data.get('expires_in'), data.get('interval', 5)
            if any(not isinstance(v, str) or not v for v in (device, user, uri)) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (expires, interval)):
                raise OAuthError('invalid_response')
            def valid_link(link):
                host = _url(link).hostname.lower().rstrip('.')
                allowed = (urlsplit(self.company.identifier).hostname.lower().rstrip('.'), self.company.organization['domain'].lower().rstrip('.'))
                return any(host == base or host.endswith('.' + base) for base in allowed)
            if not valid_link(uri) or (data.get('verification_uri_complete') is not None and not valid_link(data['verification_uri_complete'])):
                raise OAuthError('invalid_verification_uri')
            self.requested_scopes = requested_scopes
            self._device_code, self._deadline, self._interval = device, time.monotonic() + expires, interval
            self._next_poll = time.monotonic() + interval
            return {'organization': self.company.organization['name'], 'domain': self.company.organization['domain'], 'user_code': user, 'verification_uri': uri, 'verification_uri_complete': data.get('verification_uri_complete'), 'expires_in': expires, 'interval': interval}

    @property
    def poll_after(self):
        """Seconds until the next permitted poll, accounting for slow_down."""
        return max(0.0, self._next_poll - time.monotonic()) if self._device_code else None

    async def poll(self):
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
            tokens = self._tokens(data, self.requested_scopes, None, self.dpop_key)
            self._device_code = None
            return tokens

    def _tokens(self, data, requested, previous, key, grant_scopes=None, resource=None):
        access, kind, refresh = data.get('access_token'), data.get('token_type'), data.get('refresh_token', previous)
        if not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh or not isinstance(kind, str) or kind.lower() not in ('bearer', 'dpop') or (kind.lower() == 'dpop' and key is None):
            raise OAuthError('invalid_response')
        scope = data.get('scope')
        try:
            granted = _scopes(scope.split(' ') if isinstance(scope, str) else requested if scope is None else [])
        except ValueError:
            raise OAuthError('invalid_response') from None
        if not granted <= requested:
            raise OAuthError('invalid_response')
        expiry = data.get('expires_in')
        if expiry is not None and (isinstance(expiry, bool) or not isinstance(expiry, int) or expiry < 0):
            raise OAuthError('invalid_response')
        return Tokens(access, kind, refresh, granted, key, expiry, grant_scopes, self.company.identifier, self.client_id, resource=resource)

    async def refresh(self, tokens, *, scopes=None, resource=None):
        self._check_tokens(tokens)
        requested = tokens.grant_scopes if scopes is None else _scopes(scopes)
        if not requested <= tokens.grant_scopes:
            raise ValueError('Refresh scopes exceed the grant')
        form = {'grant_type': 'refresh_token', 'refresh_token': tokens.refresh_token}
        if scopes is not None:
            form['scope'] = ' '.join(sorted(requested))
        if resource is not None:
            _url(resource)
            form['resource'] = resource
        async with tokens._refresh_lock:
            if tokens.refresh_status != 'ready':
                raise OAuthError({'unknown': 'refresh_outcome_unknown', 'replaced': 'refresh_token_replaced', 'revoked': 'refresh_token_revoked'}[tokens.refresh_status])
            tokens.refresh_status = 'unknown'
            try:
                data = await self._post(self.metadata['token_endpoint'], form, dpop_key=tokens.dpop_key)
                refreshed = self._tokens(data, requested, tokens.refresh_token, tokens.dpop_key, tokens.grant_scopes, resource)
            except OAuthError as exc:
                if exc.code in {'retry_later', 'invalid_grant', 'invalid_scope', 'invalid_client', 'unauthorized_client', 'invalid_target', 'use_dpop_nonce'}:
                    tokens.refresh_status = 'ready'
                    raise
                raise OAuthError('refresh_outcome_unknown') from None
            tokens.refresh_status = 'replaced'
            return refreshed

    def _check_tokens(self, tokens):
        if not isinstance(tokens, Tokens) or tokens.issuer != self.company.identifier or tokens.client_id != self.client_id:
            raise OAuthError('token_identity_mismatch')

    async def revoke(self, tokens):
        self._check_tokens(tokens)
        async with tokens._refresh_lock:
            if tokens.refresh_status in ('replaced', 'revoked'):
                raise OAuthError('refresh_token_' + tokens.refresh_status)
            previous = tokens.refresh_status
            tokens.refresh_status = 'unknown'
            try:
                await self._post(self.metadata['revocation_endpoint'], {'token': tokens.refresh_token, 'token_type_hint': 'refresh_token'})
            except OAuthError as exc:
                if exc.code in {'retry_later', 'invalid_client', 'unauthorized_client'}:
                    tokens.refresh_status = previous
                raise
            tokens.refresh_status = 'revoked'
