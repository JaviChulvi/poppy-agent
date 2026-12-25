"""Shared low-level Poppy signing, JSON, URL, and protocol error primitives."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import secrets
import time
from collections.abc import Mapping
from typing import Any, TypeGuard
from urllib.parse import urlsplit, urlunsplit

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

from . import PoppyError

_ID = re.compile(r"^[A-Za-z0-9_-]{1,256}$")


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _json(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _is_p256_key(key: Any) -> TypeGuard[ec.EllipticCurvePrivateKey]:
    return isinstance(key, ec.EllipticCurvePrivateKey) and isinstance(key.curve, ec.SECP256R1)


def _p256_jwk(key: ec.EllipticCurvePrivateKey) -> dict[str, str]:
    public = key.public_key().public_numbers()
    return {"crv": "P-256", "kty": "EC", "x": _b64(public.x.to_bytes(32, "big")),
        "y": _b64(public.y.to_bytes(32, "big"))}


def _jwk_thumbprint(jwk: Mapping[str, str]) -> str:
    canonical = json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode("ascii")
    return _b64(hashlib.sha256(canonical).digest())


def _sign_p256(key: ec.EllipticCurvePrivateKey, data: bytes) -> bytes:
    r, s = decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA256())))
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def _jwt(header: Mapping[str, Any], claims: Mapping[str, Any], key: Any) -> str:
    data = (_b64(_json(header)) + "." + _b64(_json(claims))).encode()
    if _is_p256_key(key):
        signature = _sign_p256(key, data)
    elif isinstance(key, rsa.RSAPrivateKey):
        signature = key.sign(data, padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=48), hashes.SHA384())
    else:
        raise ValueError("Identity key must be P-256 or RSA")
    return data.decode() + "." + _b64(signature)


def _is_https_link(url: Any) -> bool:
    if not isinstance(url, str) or not 1 <= len(url) <= 2048 or any(ord(c) < 0x21 or ord(c) == 0x7f for c in url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
        httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        return False
    return (parsed.scheme.lower() == "https" and bool(parsed.hostname) and parsed.username is None
        and parsed.password is None and (port is None or 1 <= port <= 65535))


class Signer:
    """Create short-lived per-user delegated Session signatures from an identity key."""

    def __init__(self, key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey, key_id: str) -> None:
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("Identity key ID is required")
        self.key, self.key_id = key, key_id

    def delegate(self, client_id: str) -> _Delegation:
        return _Delegation(self.key, self.key_id, client_id)


class _Delegation:
    def __init__(self, key: Any, key_id: str, client_id: str) -> None:
        self.key = ec.generate_private_key(ec.SECP256R1())
        jwk = _p256_jwk(self.key)
        self.thumbprint = _jwk_thumbprint(jwk)
        now = int(time.time())
        self.expires = now + 3600
        self.token = _jwt(
            {"alg": "PS384" if isinstance(key, rsa.RSAPrivateKey) else "ES256",
             "typ": "poppy-delegation+jwt", "kid": key_id},
            {"iss": client_id, "cnf": {"jwk": jwk}, "iat": now,
             "exp": self.expires, "jti": secrets.token_urlsafe(24)},
            key,
        )

    def session(self, client_id: str, issuer: str, sid: str, user_id: str, method: str, url: str,
        access_token: str | None = None) -> str:
        if time.time() >= self.expires:
            raise ValueError("Session delegation expired")
        parts = urlsplit(str(httpx.URL(url)))
        target = urlunsplit((parts.scheme, parts.netloc, parts.path or "/", "", ""))
        claims: dict[str, Any] = {"iss": client_id, "aud": issuer, "sid": sid, "sub": user_id,
            "htm": method, "htu": target, "iat": int(time.time()), "jti": secrets.token_urlsafe(24)}
        if access_token is not None:
            claims["ath"] = _b64(hashlib.sha256(access_token.encode()).digest())
        return _jwt({"typ": "poppy-session+jwt", "alg": "ES256", "kid": self.thumbprint, "poppy_dlg": self.token},
            claims, self.key)


class ProtocolError(PoppyError):
    def __init__(self, message: str, *, status_code: int | None = None, code: str = "protocol_error",
        extension: str | None = None, required_scope: str | None = None, resource_metadata: str | None = None,
        protocol_version: str | None = None, conversation_id: str | None = None,
        task_coverage: dict[str, Any] | None = None, retry_after: int | float | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.extension = extension
        self.required_scope = required_scope
        self.resource_metadata = resource_metadata
        self.protocol_version = protocol_version
        self.conversation_id = conversation_id
        self.task_coverage = task_coverage
        self.retry_after = retry_after


class RetryLater(ProtocolError):
    """A company rate limit prevents requests until the indicated delay has elapsed."""

    def __init__(self, remaining: float) -> None:
        super().__init__("Company rate limit is active", code="retry_later",
            retry_after=math.ceil(remaining) if math.isfinite(remaining) else None)
