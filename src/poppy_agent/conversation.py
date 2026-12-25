"""Signed-out Poppy conversations with host-owned identity and key custody."""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import math
import re
import secrets
import time
import warnings
import zoneinfo
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict, TypeGuard, cast
from urllib.parse import urlsplit, urlunsplit

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

from . import (
    DiscoveryResult,
    OutcomeUnknownError,
    PoppyError,
    _authorize_cross_host,
    _is_https_url,
    _validate_discovery_result,
)

if TYPE_CHECKING:
    from .oauth import ScopeInput, Tokens

__all__ = [
    "CloseOutcomeUnknown",
    "ConversationCheckpoint",
    "ConversationEvent",
    "EventPage",
    "HandoffOutcomeUnknown",
    "OutcomeUnknown",
    "ProtocolError",
    "Response",
    "RetryLater",
    "RetryableMessagePreview",
    "SignedOutConversation",
    "Signer",
    "UnsupportedConversation",
]

_OperationKey: TypeAlias = tuple[str, str]
_SendKind: TypeAlias = tuple[str, str | None, str | None] | tuple[str, str | None, str | None, dict[str, Any]]


class ConversationCheckpoint(TypedDict):
    version: Literal[1, 2]
    domain: str
    client_id: str
    issuer: str
    endpoint: str
    user_id: str
    account_key: str | None
    conversation_id: str
    cursor: str | None
    protocol_version: str


class _RetryableMessagePreviewRequired(TypedDict):
    id: str
    text: str | None
    destination: str
    cursor: str | None
    wait: int | None


class RetryableMessagePreview(_RetryableMessagePreviewRequired, total=False):
    data: dict[str, Any]
    context: dict[str, Any]


class _ConversationEventRequired(TypedDict):
    id: str
    type: str
    created_at: str


class ConversationEvent(_ConversationEventRequired, total=False):
    message: dict[str, Any]
    handoff: Literal["none", "pending"]
    responder: Literal["agent", "human"]
    closed: bool
    error: str
    scope: str
    reason: str
    conversation_id: str

_MAX_OPERATION_REVISIONS = 1024

_ID = re.compile(r"^[A-Za-z0-9_-]{1,256}$")
_POST_REJECTIONS = {
    (400, "invalid_session"), (400, "session_ended"),
    (400, "version_unsupported"), (400, "invalid_request"), (400, "coverage_required"),
    (403, "extension_required"), (404, "conversation_not_found"),
    (409, "conversation_closed"), (409, "direct_conversation_open"),
    (409, "request_id_conflict"), (409, "version_mismatch"),
    (400, "account_preflight_failed"), (400, "account_required"),
    (401, "invalid_token"), (401, "insufficient_scope"), (403, "insufficient_scope"),
}


def _b64(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def _is_p256_key(key: Any) -> TypeGuard[ec.EllipticCurvePrivateKey]:
    return isinstance(key, ec.EllipticCurvePrivateKey) and isinstance(key.curve, ec.SECP256R1)


def _p256_jwk(key: ec.EllipticCurvePrivateKey) -> dict[str, str]:
    public = key.public_key().public_numbers()
    return {
        "crv": "P-256",
        "kty": "EC",
        "x": _b64(public.x.to_bytes(32, "big")),
        "y": _b64(public.y.to_bytes(32, "big")),
    }


def _sign_p256(key: ec.EllipticCurvePrivateKey, data: bytes) -> bytes:
    r, s = decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA256())))
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def _jwt(header, claims, key):
    data = (_b64(_json(header)) + "." + _b64(_json(claims))).encode()
    if _is_p256_key(key):
        signature = _sign_p256(key, data)
    elif isinstance(key, rsa.RSAPrivateKey):
        signature = key.sign(data, padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=48), hashes.SHA384())
    else:
        raise ValueError("Identity key must be P-256 or RSA")
    return data.decode() + "." + _b64(signature)


class UnsupportedConversation(PoppyError, ValueError):
    """The company does not advertise a supported signed-out conversation."""


class Signer:
    """Create short-lived per-user delegated Session signatures from an identity key."""
    def __init__(self, key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey, key_id: str) -> None:
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("Identity key ID is required")
        self.key, self.key_id = key, key_id

    def delegate(self, client_id: str) -> _Delegation:
        return _Delegation(self.key, self.key_id, client_id)


class _Delegation:
    def __init__(self, key, key_id, client_id):
        self.key = ec.generate_private_key(ec.SECP256R1())
        jwk = _p256_jwk(self.key)
        self.thumbprint = _b64(hashlib.sha256(_json(jwk)).digest())
        now = int(time.time())
        self.expires = now + 3600
        self.token = _jwt({"alg": "PS384" if isinstance(key, rsa.RSAPrivateKey) else "ES256",
                           "typ": "poppy-delegation+jwt", "kid": key_id},
                          {"iss": client_id, "cnf": {"jwk": jwk}, "iat": now,
                           "exp": self.expires, "jti": secrets.token_urlsafe(24)}, key)

    def session(self, client_id, issuer, sid, user_id, method, url, access_token=None):
        if time.time() >= self.expires:
            raise ValueError("Session delegation expired")
        parts = urlsplit(str(httpx.URL(url)))
        target = urlunsplit((parts.scheme, parts.netloc, parts.path or "/", "", ""))
        claims = {"iss": client_id, "aud": issuer, "sid": sid, "sub": user_id,
                  "htm": method, "htu": target, "iat": int(time.time()), "jti": secrets.token_urlsafe(24)}
        if access_token is not None:
            claims['ath'] = _b64(hashlib.sha256(access_token.encode()).digest())
        return _jwt({"typ": "poppy-session+jwt", "alg": "ES256", "kid": self.thumbprint,
                     "poppy_dlg": self.token},
                    claims, self.key)


class _ApprovalExpired(ValueError):
    pass


class OutcomeUnknown(OutcomeUnknownError):
    """A send may have reached the company; retry only with this same message ID."""
    def __init__(self, message_id: str) -> None:
        super().__init__("The message outcome is unknown; retry with the same message_id")
        self.message_id = message_id


class CloseOutcomeUnknown(OutcomeUnknownError):
    """A close may have reached the company; retry with the same request ID."""
    def __init__(self, request_id: str) -> None:
        super().__init__("The close outcome is unknown; retry with the same request_id")
        self.request_id = request_id


class HandoffOutcomeUnknown(OutcomeUnknownError):
    """A handoff request may have reached the company; retry the same action and ID."""
    def __init__(self, action: str, request_id: str) -> None:
        super().__init__("The handoff outcome is unknown; retry the same action and request_id")
        self.action, self.request_id = action, request_id


class ProtocolError(PoppyError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "protocol_error",
        extension: str | None = None,
        required_scope: str | None = None,
        resource_metadata: str | None = None,
        protocol_version: str | None = None,
        conversation_id: str | None = None,
        task_coverage: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.extension = extension
        self.required_scope = required_scope
        self.resource_metadata = resource_metadata
        self.protocol_version = protocol_version
        self.conversation_id = conversation_id
        self.task_coverage = task_coverage


class RetryLater(ProtocolError):
    """A company rate limit prevents requests until the indicated delay has elapsed."""
    def __init__(self, remaining: float) -> None:
        super().__init__("Company rate limit is active", code="retry_later")
        self.retry_after = math.ceil(remaining) if math.isfinite(remaining) else None


class Response:
    conversation_id: str

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        for key in ("conversation_id", "cursor", "events", "working", "has_more", "closed", "handoff", "responder"):
            if key in data:
                setattr(self, key, data[key])

    def model_dump(self, **_kwargs: Any) -> dict[str, Any]:
        return dict(self._data)


class EventPage(Response):
    cursor: str | None
    events: list[ConversationEvent]
    working: bool
    has_more: bool
    closed: bool
    handoff: Literal["none", "pending"]
    responder: Literal["agent", "human"]


def _validate_message_data(data):
    if not isinstance(data, dict):
        raise ValueError("Message data must be a JSON object")
    try:
        encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Message data must be valid JSON") from exc
    if len(encoded) > 65536:
        raise ValueError("Message data is too large")
    return json.loads(encoded)


_BCP47_LANGTAG_RE = re.compile(
    r"^(?:[a-z]{2,3}(?:-[a-z]{3}){0,3}|[a-z]{4,8})"
    r"(?:-[a-z]{4})?"
    r"(?:-(?:[a-z]{2}|[0-9]{3}))?"
    r"(?P<variants>(?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*)"
    r"(?P<extensions>(?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*)"
    r"(?:-x(?:-[a-z0-9]{1,8})+)?$"
)
_BCP47_PRIVATEUSE_RE = re.compile(r"^x(?:-[a-z0-9]{1,8})+$")
_BCP47_GRANDFATHERED = frozenset({
    "en-gb-oed", "i-ami", "i-bnn", "i-default", "i-enochian", "i-hak", "i-klingon",
    "i-lux", "i-mingo", "i-navajo", "i-pwn", "i-tao", "i-tay", "i-tsu", "sgn-be-fr",
    "sgn-be-nl", "sgn-ch-de", "art-lojban", "cel-gaulish", "no-bok", "no-nyn",
    "zh-guoyu", "zh-hakka", "zh-min", "zh-min-nan", "zh-xiang",
})
_IANA_TZ_CHARS_RE = re.compile(r"^[A-Za-z0-9_+/.-]+$")


def _is_valid_bcp47(value: Any) -> bool:
    if not isinstance(value, str) or not value.isascii() or not 2 <= len(value) <= 64:
        return False
    lowered = value.lower()
    if lowered in _BCP47_GRANDFATHERED or _BCP47_PRIVATEUSE_RE.fullmatch(lowered):
        return True
    match = _BCP47_LANGTAG_RE.fullmatch(lowered)
    if match is None:
        return False
    raw_variants = match.group("variants")
    if raw_variants:
        variants = [v for v in raw_variants.split("-") if v]
        if len(variants) != len(set(variants)):
            return False
    raw_extensions = match.group("extensions")
    if raw_extensions:
        seen_singletons: set[str] = set()
        for part in raw_extensions.split("-"):
            if len(part) == 1:
                if part in seen_singletons:
                    return False
                seen_singletons.add(part)
    return True


def _is_valid_iana_timezone(value: Any) -> bool:
    if (not isinstance(value, str) or not 1 <= len(value) <= 128
            or not _IANA_TZ_CHARS_RE.fullmatch(value)
            or value.startswith("/") or value.endswith("/")
            or "//" in value or ".." in value
            or any(part in (".", "..") for part in value.split("/"))):
        return False
    if value == "UTC":
        return True
    try:
        zoneinfo.ZoneInfo(value)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        return False
    return True


def _validate_message_context(context):
    if not isinstance(context, dict):
        raise ValueError("Message context must be a JSON object")
    if "locale" in context and context["locale"] is not None:
        if not _is_valid_bcp47(context["locale"]):
            raise ValueError("Invalid context locale")
    if "time_zone" in context and context["time_zone"] is not None:
        if not _is_valid_iana_timezone(context["time_zone"]):
            raise ValueError("Invalid context time_zone")
    if "user_available" in context and context["user_available"] is not None:
        if not isinstance(context["user_available"], bool):
            raise ValueError("Invalid context user_available")
    try:
        encoded = json.dumps(context, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Message context must be valid JSON") from exc
    if len(encoded) > 16384:
        raise ValueError("Message context is too large")
    return json.loads(encoded)


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _is_https_link(url):
    if not isinstance(url, str) or not 1 <= len(url) <= 2048 or any(ord(c) < 0x21 or ord(c) == 0x7f for c in url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
        httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        return False
    return (parsed.scheme.lower() == "https" and bool(parsed.hostname)
            and parsed.username is None and parsed.password is None
            and (port is None or 1 <= port <= 65535))


class SignedOutConversation:
    """One in-memory Session. The host supplies a published identity and pairwise ID."""
    def __init__(
        self,
        domain: str,
        *,
        client_id: str,
        pairwise_user_id: str | Callable[[str], Awaitable[str]],
        signer: Signer,
        company: DiscoveryResult | None = None,
        tenant_id: str | None = None,
        authorize_destination: Callable[[str], bool] | None = None,
        allow_signed_in_only: bool = False,
        enable_operations: bool = False,
        protocol_index: int = 0,
        enable_links: bool = False,
        enable_disclosures: bool = False,
        operator_signer: Callable[[str, str, dict[str, str], bytes], Mapping[str, str]] | None = None,
    ) -> None:
        if not _is_https_url(client_id):
            raise ValueError("client_id must be an HTTPS URL")
        if isinstance(protocol_index, bool) or not isinstance(protocol_index, int) or protocol_index < 0:
            raise ValueError("protocol_index must be a non-negative integer")
        if operator_signer is not None and not callable(operator_signer):
            raise ValueError("operator_signer must be callable")
        if tenant_id is not None:
            warnings.warn(
                "tenant_id is unused and deprecated; it will be removed in a future release",
                DeprecationWarning,
                stacklevel=2,
            )
        self._initial_company: DiscoveryResult | None = (
            _validate_discovery_result(company, domain) if company is not None else None
        )
        self.allow_signed_in_only = allow_signed_in_only is True
        self._enable_operations = enable_operations is True
        self._enable_links = enable_links is True
        self._enable_disclosures = enable_disclosures is True
        self._operator_signer = operator_signer
        self.protocol_index = protocol_index
        self._account_tokens: Tokens | None = None
        self._account_key: str | None = None
        self._authorize_account: Callable[[str, str, dict[str, Any] | None], bool] | None = None
        self._account_scopes: frozenset[str] = frozenset()
        self.domain, self.client_id = domain, client_id
        self.pairwise_user_id, self.signer = pairwise_user_id, signer
        self.authorize_destination = authorize_destination
        self._lock = asyncio.Lock()
        self.conversation_id: str | None = None
        self.cursor: str | None = None
        self.uncertain_message_id: str | None = None
        self.uncertain_close_id: str | None = None
        self.uncertain_handoff: tuple[str, str] | None = None
        self.uncertain_send_kind: _SendKind | None = None
        self._close_accepted = False
        self.uncertain_text: str | None = None
        self.uncertain_cursor: str | None = None
        self._uncertain_drop_query_cursor = False
        self.uncertain_wait: int | None = None
        self._uncertain_data_json: str | None = None
        self._uncertain_context_json: str | None = None
        self.uncertain_endpoint: str | None = None
        self._uncertain_path: str | None = None
        self._uncertain_identity: tuple[Any, ...] | None = None
        self._seen_events: set[str] = set()
        self._pending_events: tuple[str | None, set[str]] | None = None
        self._checkpoint_complete = False
        self._checkpoint_delivery_gap = False
        self._checkpoint_delivered_cursor: str | None = None
        self._resume_endpoint: str | None = None
        self._resume_owner: tuple[str, str | None, str, str] | None = None
        self._resume_version: tuple[int, ...] | None = None
        self._resume_attempted = False
        self._direct_parent: str | None = None
        self._checkpoint_account_required = False
        self._read_only = False
        self._active = False
        self._sid_used = False
        self._sid_extensions: str | None = None
        self._coverage_sid: str | None = None
        self._coverage_approved_sid: str | None = None
        self._coverage_unavailable_sid: str | None = None
        self._coverage_approved_task: str | None = None
        self._coverage_approved_data: str | None = None
        self._coverage_data: dict[str, Any] | None = None
        from .session import _OperationState
        self._ops = _OperationState()
        self._task_context: Any = None
        self._approval_context: Any = None
        self._approval_expiry: datetime | None = None
        self._direct_mode = False
        self._operation_page_ready = False
        self._operation_authorization_pending = False
        self._operation_delivered = False
        self._operation_before_page: tuple[tuple[Any, ...], bool] | None = None

    @property
    def _operation_revisions(self) -> dict[_OperationKey, tuple[bytes, bytes]]:
        return self._ops.revisions

    @property
    def _completed_operations(self) -> set[_OperationKey]:
        return self._ops.completed

    @property
    def _uncertain_operations(self) -> set[_OperationKey]:
        return self._ops.uncertain

    async def __aenter__(self) -> SignedOutConversation:
        # Discovery and transport are shared with the public discovery entry point.
        from . import _safe_client, discover_async
        company = (
            copy.deepcopy(self._initial_company)
            if self._initial_company is not None
            else await discover_async(self.domain)
        )
        self.http = _safe_client()
        try:
            await self._select_company(company)
            self.company = company
            self._coverage_sid = self._coverage_approved_sid = self._coverage_unavailable_sid = None
            self._coverage_approved_task = self._coverage_approved_data = None
            self._coverage_data = None
            if not isinstance(company.identifier, str) or not company.identifier:
                raise ValueError("Company identifier is required")
            self.issuer = company.identifier
            self.version = "1.0"
            self.selected_version = company.protocol_version
            self.user_id = await self.pairwise_user_id(self.issuer) if callable(self.pairwise_user_id) else self.pairwise_user_id
            if not isinstance(self.user_id, str) or not self.user_id:
                raise ValueError("Pairwise user ID is required")
            self.sid = secrets.token_urlsafe(24)
            self._sid_used = False
            self._sid_extensions = None
            self.delegation = self.signer.delegate(self.client_id)
            self._active = True
            return self
        except BaseException:
            await self.http.aclose()
            raise

    async def _select_company(self, company, *, expected_endpoint=None):
        document = company.document
        company_host = document["organization"]["domain"].lower().rstrip(".")
        await _authorize_cross_host(
            lambda: company.source_url,
            self.domain,
            self.authorize_destination,
            ValueError("Company discovery redirected to a different domain"),
            target_host=company_host,
            strip_trailing_dot=True,
        )
        protocols = [p for p in document.get("agent", {}).get("protocols", []) if isinstance(p, dict) and p.get("type") == "poppy"]
        if expected_endpoint is not None:
            protocol = None
            for candidate in protocols:
                try:
                    if isinstance(candidate.get("endpoint"), str) and str(httpx.URL(candidate["endpoint"])) == expected_endpoint:
                        protocol = candidate
                        break
                except (httpx.InvalidURL, ValueError):
                    continue
            if protocol is None:
                raise ValueError("Cannot retry on a different conversation endpoint")
        else:
            protocol = protocols[self.protocol_index] if self.protocol_index < len(protocols) else None
        if not protocol or (protocol.get("access") == "signed_in" and not self.allow_signed_in_only):
            raise UnsupportedConversation("Company does not advertise a supported Poppy conversation")
        endpoint = str(httpx.URL(protocol["endpoint"]))
        target = urlsplit(endpoint)
        if target.scheme != "https" or not target.hostname or target.port not in (None, 443) or target.username or target.password or target.query or target.fragment:
            raise ValueError("Conversation endpoint is not on the company domain")
        await _authorize_cross_host(
            endpoint,
            company_host,
            self.authorize_destination,
            ValueError("Conversation endpoint is not on the company domain"),
            target_host=target.hostname,
        )
        if not company.protocol_version.startswith("1."):
            raise UnsupportedConversation("Signed-out conversations require Poppy 1.x")
        if self._resume_version is not None:
            from . import _version
            if _version(company.protocol_version) < self._resume_version:
                raise ValueError("Conversation protocol version cannot be downgraded")
        if expected_endpoint is not None and endpoint != expected_endpoint:
            raise ValueError("Cannot retry on a different conversation endpoint")
        self._signed_in_only = protocol.get("access") == "signed_in"
        self.endpoint = endpoint
        self.company_host = company_host

    async def __aexit__(self, *_: Any) -> None:
        self._active = False
        self._account_tokens = None
        await self.http.aclose()

    async def attach_account(
        self,
        tokens: Tokens,
        *,
        account_key: str,
        required_scopes: ScopeInput,
        authorize_account: Callable[[str, str, dict[str, Any] | None], bool],
    ) -> None:
        """Attach host-verified account credentials; starts a new Session if declared extensions change."""
        from .oauth import _valid_session_tokens
        async with self._lock:
            if self._read_only and self._account_key is None:
                raise ValueError("Checkpoint permits reads only")
            if self._direct_parent is not None and self._account_key is None:
                raise ValueError("Direct conversation is bound to a signed-out parent")
            if not _valid_session_tokens(tokens, issuer=self.issuer, client_id=self.client_id, user_id=self.user_id):
                raise ValueError("Credentials do not match this user and company")
            if (not isinstance(account_key, str) or not account_key or not callable(authorize_account)
                    or not isinstance(required_scopes, (set, frozenset, list, tuple))
                    or any(not isinstance(scope, str) or not scope for scope in required_scopes)
                    or not set(required_scopes) <= tokens.scopes):
                raise ValueError("Account authorization or scopes are invalid")
            if self._account_key is not None and self._account_key != account_key:
                raise ValueError("Use a new Session for a different account")
            self._account_key, self._account_tokens = account_key, tokens
            self._account_scopes, self._authorize_account = frozenset(required_scopes), authorize_account
            self._sync_session_extensions()

    async def detach_account(self) -> None:
        """Stop sending the access token; this does not revoke any refresh token."""
        async with self._lock:
            if self._read_only:
                raise ValueError("Checkpoint permits reads only")
            self._account_tokens = self._authorize_account = None
            self._account_scopes = frozenset()

    def acknowledge_events(self) -> None:
        """Record that the host delivered the latest event page to its intended recipient."""
        if not self._active or self._lock.locked():
            raise ValueError("Conversation request is in progress")
        if self._pending_events is not None and self._pending_events[0] != self.cursor:
            raise ValueError("Event page cursor was changed before delivery")
        self._commit_events(acknowledged=True)

    def export_checkpoint(self) -> ConversationCheckpoint:
        """Export private owner-bound state only after the host has delivered the page."""
        return self._export_checkpoint(allow_accepted_close=False)

    def export_read_checkpoint(self) -> ConversationCheckpoint:
        """Export a delivered cursor after close for strict read-only resumption."""
        if not self._close_accepted:
            raise ValueError("Close has not been accepted")
        return self._export_checkpoint(allow_accepted_close=True)

    def _export_checkpoint(self, *, allow_accepted_close: bool) -> ConversationCheckpoint:
        if (self._lock.locked() or not self._active or not getattr(self, 'sid', None) or not isinstance(self.conversation_id, str)
                or not _ID.fullmatch(self.conversation_id) or not self._checkpoint_complete
                or self._pending_events is not None
                or self._checkpoint_delivery_gap or self._checkpoint_delivered_cursor != self.cursor
                or self.uncertain_message_id or self.uncertain_handoff or self.uncertain_close_id
                or (self._close_accepted and not allow_accepted_close)):
            raise ValueError("Conversation is not ready for a checkpoint")
        self._check_resume_owner()
        if ((self.cursor is not None and (not isinstance(self.cursor, str) or not _ID.fullmatch(self.cursor)))
                or (self._account_key is not None and (not isinstance(self._account_key, str) or not self._account_key or len(self._account_key) > 1024))
                or any(not isinstance(value, str) or not value or len(value) > 2048
                       for value in (self.domain, self.client_id, self.issuer, self.endpoint, self.user_id, self.selected_version))):
            raise ValueError("Conversation is not ready for a checkpoint")
        data: ConversationCheckpoint = {
            'version': 2 if allow_accepted_close else 1,
            'domain': self.domain,
            'client_id': self.client_id,
            'issuer': self.issuer,
            'endpoint': self.endpoint,
            'user_id': self.user_id,
            'account_key': self._account_key,
            'conversation_id': self.conversation_id,
            'cursor': self.cursor,
            'protocol_version': self.selected_version,
        }
        if len(json.dumps(data, ensure_ascii=True)) > 8192:
            raise ValueError("Checkpoint is too large")
        return data

    def resume_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore a trusted host checkpoint in this freshly entered Session without sending requests."""
        keys = {'version', 'domain', 'client_id', 'issuer', 'endpoint', 'user_id', 'account_key', 'conversation_id', 'cursor', 'protocol_version'}
        if (self._lock.locked() or not self._active or not getattr(self, 'sid', None) or self._resume_attempted or self.conversation_id is not None
                or self._account_key is not None or self._account_tokens is not None or self.uncertain_message_id
                or self.uncertain_handoff or self.uncertain_close_id or self._pending_events is not None
                or self._coverage_sid is not None or self._sid_used):
            raise ValueError("Resume requires a fresh signed-out session")
        self._resume_attempted = True
        if (not isinstance(checkpoint, dict) or set(checkpoint) != keys or type(checkpoint['version']) is not int
                or checkpoint['version'] not in (1, 2) or len(json.dumps(checkpoint, ensure_ascii=True)) > 8192):
            raise ValueError("Invalid conversation checkpoint")
        for key in ('domain', 'client_id', 'issuer', 'endpoint', 'user_id'):
            if not isinstance(checkpoint[key], str) or not checkpoint[key] or len(checkpoint[key]) > 2048:
                raise ValueError("Invalid conversation checkpoint")
        if (checkpoint['domain'] != self.domain or checkpoint['client_id'] != self.client_id
                or checkpoint['issuer'] != self.issuer or checkpoint['endpoint'] != self.endpoint
                or checkpoint['user_id'] != self.user_id):
            raise ValueError("Conversation checkpoint owner does not match")
        from . import _version
        try:
            original_version = _version(checkpoint['protocol_version'])
            if original_version[0] != 1 or _version(self.selected_version) < original_version:
                raise ValueError
        except Exception as exc:
            raise ValueError("Conversation checkpoint version is incompatible") from exc
        account, cid, cursor = checkpoint['account_key'], checkpoint['conversation_id'], checkpoint['cursor']
        if ((account is not None and (not isinstance(account, str) or not account or len(account) > 1024))
                or not isinstance(cid, str) or not _ID.fullmatch(cid)
                or (cursor is not None and (not isinstance(cursor, str) or not _ID.fullmatch(cursor)))):
            raise ValueError("Invalid conversation checkpoint")
        self._account_key, self.conversation_id, self.cursor = account, cid, cursor
        self._checkpoint_account_required = account is not None
        self._resume_endpoint = self.endpoint
        self._resume_owner = (self.client_id, self.issuer, self.user_id, self.endpoint)
        self._resume_version = original_version
        self._checkpoint_complete = True
        self._checkpoint_delivered_cursor = cursor
        if checkpoint['version'] == 2:
            self._read_only = self._close_accepted = True

    def bind_direct_parent(self, checkpoint: Mapping[str, Any]) -> str:
        """Bind a fresh child to a trusted parent checkpoint without sending a request."""
        if not isinstance(checkpoint, dict) or checkpoint.get('version') != 1:
            raise ValueError("Direct conversation requires an active parent checkpoint")
        self.resume_checkpoint(checkpoint)
        parent = self.conversation_id
        if parent is None:
            raise ValueError("Direct conversation requires an active parent checkpoint")
        self.conversation_id = self.cursor = None
        self._checkpoint_complete = False
        self._checkpoint_delivered_cursor = None
        self._direct_parent = parent
        return parent

    async def account_resource(self) -> str | None:
        """Resolve and verify the conversation service's OAuth resource for a host-owned token."""
        from .oauth import _resource_for_server
        async with self._lock:
            if not self._active:
                raise ValueError("Conversation session is not active")
            self._check_resume_owner()
            return await _resource_for_server(self.endpoint, self.company_host, self.issuer)

    def _check_resume_owner(self):
        if self._resume_owner is not None and self._resume_owner != (self.client_id, self.issuer, self.user_id, self.endpoint):
            raise ProtocolError("Conversation owner or endpoint changed", code="resume_identity_changed")

    def _require_bound_account(self):
        if self._checkpoint_account_required and self._account_tokens is None:
            raise ProtocolError("Account credentials required", status_code=400, code="account_required")

    @property
    def coverage(self) -> dict[str, Any] | None:
        return self._coverage_data if self._coverage_sid == self.sid else None

    async def task_coverage(self) -> dict[str, Any] | None:
        """Fetch task coverage for this conversation's current Session."""
        async with self._lock:
            return await self._load_coverage()

    async def _load_coverage(self):
        self._check_resume_owner()
        from . import _AddressLookupFailed
        from .session import _signed_request, _validate_task_coverage
        tasks = self.company.document.get('tasks')
        self._coverage_approved_sid = self._coverage_approved_task = self._coverage_approved_data = None
        self._coverage_unavailable_sid = None
        if tasks is None:
            self._coverage_sid, self._coverage_data = self.sid, None
            return None
        if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
            raise ProtocolError('Invalid task coverage')
        endpoint = str(httpx.URL(tasks['endpoint']))
        self._mark_sid_used()
        try:
            result = await _signed_request(self, 'GET', endpoint, lambda url: url == endpoint, False)
        except _AddressLookupFailed as exc:
            self._coverage_unavailable_sid = self.sid
            raise ProtocolError('Task coverage unavailable', code='coverage_unavailable') from exc
        except ProtocolError as exc:
            if exc.code == 'request_unavailable' or exc.status_code == 404 or (exc.status_code is not None and exc.status_code >= 500):
                self._coverage_unavailable_sid = self.sid
                raise ProtocolError('Task coverage unavailable', status_code=exc.status_code, code='coverage_unavailable') from exc
            if (exc.status_code, exc.code) not in ((400, 'session_ended'), (400, 'version_unsupported')):
                raise
            if exc.code == 'version_unsupported':
                from . import discover_async
                try:
                    company = await discover_async(self.domain)
                    if company.identifier != self.issuer or company.protocol_version == self.selected_version:
                        raise exc
                    await self._select_company(company, expected_endpoint=self.uncertain_endpoint if self.uncertain_message_id else (self._resume_endpoint or self.endpoint))
                except Exception as error:
                    if error is exc:
                        raise
                    raise exc from error
                self.company, self.selected_version = company, company.protocol_version
            self._rotate_sid()
            tasks = self.company.document.get('tasks')
            if tasks is None:
                self._coverage_sid, self._coverage_data = self.sid, None
                return None
            if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
                raise ProtocolError('Invalid task coverage') from None
            endpoint = str(httpx.URL(tasks['endpoint']))
            self._mark_sid_used()
            try:
                result = await _signed_request(self, 'GET', endpoint, lambda url: url == endpoint, False)
            except _AddressLookupFailed as retry_exc:
                self._coverage_unavailable_sid = self.sid
                raise ProtocolError('Task coverage unavailable', code='coverage_unavailable') from retry_exc
            except ProtocolError as retry_exc:
                if retry_exc.code == 'request_unavailable' or retry_exc.status_code == 404 or (retry_exc.status_code is not None and retry_exc.status_code >= 500):
                    self._coverage_unavailable_sid = self.sid
                    raise ProtocolError('Task coverage unavailable', status_code=retry_exc.status_code, code='coverage_unavailable') from retry_exc
                raise
        if result.status_code == 404 or result.status_code >= 500:
            self._coverage_unavailable_sid = self.sid
            raise ProtocolError('Task coverage unavailable', status_code=result.status_code, code='coverage_unavailable')
        if result.status_code != 200 or not isinstance(result.data, dict):
            raise ProtocolError('Task coverage request failed', status_code=result.status_code)
        self._coverage_data = _validate_task_coverage(result.data, self.company)
        self._coverage_sid = self.sid
        return self._coverage_data

    def continue_without_task_coverage(self) -> None:
        """Explicitly continue after no tasks response, for this Session only."""
        if (not self._active or self._lock.locked()
                or self._coverage_unavailable_sid != self.sid or self._coverage_sid == self.sid):
            raise ValueError('Task coverage was not unavailable for this session')
        self._coverage_sid = self.sid
        self._coverage_data = None
        self._coverage_unavailable_sid = None

    def approve_task_coverage(
        self,
        authorize: Callable[[dict[str, Any] | None], bool],
        *,
        task: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Record a trusted host decision about this Session's exclusions."""
        data_json = _canonical_json(_validate_message_data(data)) if data is not None else None
        if self._coverage_sid != self.sid or not callable(authorize) or authorize(self._coverage_data) is not True:
            raise ValueError('Task coverage was not approved for this session')
        self._coverage_approved_sid = self.sid
        self._coverage_approved_task = task
        self._coverage_approved_data = data_json

    async def _ensure_coverage(self, task=None, *, data_json=None):
        if self._coverage_sid != self.sid:
            await self._load_coverage()
        if not (self._coverage_data and self._coverage_data.get('excluded_tasks')):
            return
        if self._coverage_approved_sid != self.sid:
            raise ProtocolError('Task coverage requires host review', status_code=400, code='coverage_required')
        if (task is not None or data_json is not None) and (
                task != self._coverage_approved_task or data_json != self._coverage_approved_data):
            raise ProtocolError('Task coverage requires host review', status_code=400, code='coverage_required')

    async def _request(self, method, path, *, params, body=None, pinned_endpoint=None, task=None, task_data_json=None, recover=True):
        self._check_resume_owner()
        self._require_bound_account()
        if pinned_endpoint is not None and self.endpoint != pinned_endpoint:
            raise ProtocolError("Cannot retry on a different conversation endpoint", status_code=400, code="version_unsupported")
        try:
            return await self._request_once(method, path, params=params, body=body)
        except ProtocolError as exc:
            if not recover:
                raise
            if (exc.status_code, exc.code) == (400, "version_unsupported"):
                from . import discover_async
                try:
                    company = await discover_async(self.domain)
                    if company.protocol_version != self.selected_version and company.identifier == self.issuer:
                        expected = pinned_endpoint or (self.uncertain_endpoint if self.uncertain_message_id else (self._resume_endpoint or self.endpoint))
                        await self._select_company(company, expected_endpoint=expected)
                    else:
                        raise exc
                except Exception as error:
                    if error is exc:
                        raise
                    raise exc from error
                self.company = company
                self.selected_version = company.protocol_version
            elif (exc.status_code, exc.code) != (400, "session_ended"):
                raise
        self._rotate_sid()
        try:
            await self._ensure_coverage(task, data_json=task_data_json)
        except RetryLater:
            raise
        except Exception as exc:
            raise ProtocolError("Recheck task coverage for the new session", status_code=400, code="coverage_required") from exc
        if self._operations_supported() and method == "POST" and body and isinstance(body.get("message"), dict) and "operations" not in body["message"].get("extensions", {}):
            self._task_context = (self.sid, task, task_data_json, copy.deepcopy(self._coverage_data))
        return await self._request_once(method, path, params=params, body=body)

    async def _request_once(self, method, path, *, params, body=None):
        tokens = self._account_tokens
        if tokens is not None:
            async with tokens._refresh_lock:
                return await self._request_once_inner(method, path, params=params, body=body, tokens=tokens)
        return await self._request_once_inner(method, path, params=params, body=body, tokens=None)

    async def _request_once_inner(self, method, path, *, params, body, tokens):
        from . import _assert_safe_url, _parse_json_strict, _read_identity_body
        from .oauth import _DPOP_NONCE
        from .session import (
            _build_signed_headers,
            _check_rate_limit,
            _extract_auth_challenge,
            _raise_rate_limit,
        )
        if method == "GET" and path.endswith("/events"):
            self._operation_delivered = False
        url = str(httpx.URL(self.endpoint.rstrip("/") + path if path else self.endpoint))
        url_parts = urlsplit(url)
        origin = f"{url_parts.scheme}://{url_parts.netloc}"
        _check_rate_limit(origin)
        await _assert_safe_url(url)
        if time.time() >= self.delegation.expires - 30:
            self.delegation = self.signer.delegate(self.client_id)
        if tokens is None and self._signed_in_only:
            raise ProtocolError("Account credentials required", status_code=400, code="account_required")
        if tokens is not None:
            try:
                from .oauth import _resource_for_server
                authorize_account = self._authorize_account
                if (authorize_account is None or tokens.refresh_status != "ready"
                        or tokens.issuer != self.issuer or tokens.client_id != self.client_id
                        or tokens.user_id != self.user_id or not self._account_scopes <= tokens.scopes):
                    raise ValueError
                resource = await _resource_for_server(self.endpoint, self.company_host, self.issuer)
                if tokens.resource != resource:
                    raise ValueError
                target = str(httpx.URL(url, params=params))
                approved = await asyncio.to_thread(authorize_account, method, target,
                                                   json.loads(json.dumps(body)) if body is not None else None)
                if approved is not True:
                    raise ValueError
            except Exception as exc:
                from . import DiscoveryError
                if isinstance(exc, DiscoveryError) and exc.status_code == 429:
                    raise RetryLater(exc.retry_after if exc.retry_after is not None else 60) from None
                raise ProtocolError("Account request was not authorized", status_code=400, code="account_preflight_failed") from None
        body_bytes = _json(body) if body is not None else b""
        target_url = str(httpx.URL(url, params=params))

        def request_headers(nonce=None):
            return _build_signed_headers(self, method=method, url=url, issuer=self.issuer,
                poppy_version=self.version, body_bytes=body_bytes, has_body=body is not None,
                target_url=target_url, tokens=tokens, dpop_nonce=nonce, refresh_delegation=False)

        initial_nonce = tokens.dpop_nonce(origin) if tokens and tokens.token_type.lower() == "dpop" else None

        async def fetch(nonce=None):
            from .session import _is_dpop_nonce_challenge
            if (body and isinstance(body.get("message"), dict)
                    and "operations" in body["message"].get("extensions", {})
                    and not self.uncertain_message_id
                    and (self._approval_expiry is None or self._approval_expiry <= datetime.now(timezone.utc))):
                raise _ApprovalExpired("Approval expired; reconcile the outcome")
            self._mark_sid_used()
            async with self.http.stream(method, url, params=params, content=body_bytes if body is not None else None, headers=request_headers(nonce), follow_redirects=False, timeout=20) as response:
                status = response.status_code
                if tokens and tokens.token_type.lower() == "dpop":
                    resp_nonce = response.headers.get("dpop-nonce", "")
                    if _DPOP_NONCE.fullmatch(resp_nonce):
                        tokens.set_dpop_nonce(origin, resp_nonce)
                        if status == 401 and _is_dpop_nonce_challenge(response.headers):
                            return status, b"", dict(response.headers), resp_nonce
                if status == 429:
                    _raise_rate_limit(origin, response)
                content = await _read_identity_body(response, 1024 * 1024,
                    ProtocolError("Compressed conversation response is not supported", status_code=status if status >= 400 else None),
                    ProtocolError("Conversation response too large"))
                return status, content, dict(response.headers), None
        status, content, resp_headers, nonce = await asyncio.wait_for(fetch(initial_nonce), timeout=20)
        if nonce is not None:
            status, content, resp_headers, nonce = await asyncio.wait_for(fetch(nonce), timeout=20)
            if nonce is not None:
                raise ProtocolError("DPoP nonce rejected", status_code=401, code="use_dpop_nonce")
        from .session import _parse_auth_challenges
        preferred = tokens.token_type.lower() if tokens and isinstance(tokens.token_type, str) else None
        auth_error, required_scope, resource_metadata = _extract_auth_challenge(resp_headers, preferred_scheme=preferred)
        raw_challenge = resp_headers.get("www-authenticate", "")
        has_auth_scheme = isinstance(raw_challenge, str) and any(
            scheme in ("bearer", "dpop") for scheme, _ in _parse_auth_challenges(raw_challenge)
        )
        if (status == 401 and has_auth_scheme) or (status == 403 and auth_error == "insufficient_scope"):
            raise ProtocolError("Company requires account authorization", status_code=status,
                                code=auth_error or "insufficient_scope",
                                required_scope=required_scope, resource_metadata=resource_metadata)
        try:
            data = _parse_json_strict(content)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProtocolError("Invalid conversation response", status_code=status if status >= 400 else None) from exc
        if not 200 <= status < 300:
            code = data.get("error") if isinstance(data, dict) else None
            if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", code):
                code = "protocol_error"
            ext = data.get("extension") if isinstance(data, dict) and code == "extension_required" else None
            ext = ext if isinstance(ext, str) and 1 <= len(ext) <= 128 else None
            proto_ver = data.get("protocol_version") if isinstance(data, dict) and code == "version_mismatch" else None
            proto_ver = proto_ver if isinstance(proto_ver, str) and 1 <= len(proto_ver) <= 64 else None
            direct_cid = data.get("conversation_id") if isinstance(data, dict) and code == "direct_conversation_open" else None
            direct_cid = direct_cid if isinstance(direct_cid, str) and _ID.fullmatch(direct_cid) else None
            raise ProtocolError("Company rejected conversation request", status_code=status, code=code,
                                extension=ext, protocol_version=proto_ver, conversation_id=direct_cid)
        expected = 200 if method == "GET" else (202 if path else 201)
        if status != expected:
            raise ProtocolError("Unexpected conversation status")
        if not isinstance(data, dict) or not isinstance(data.get("conversation_id"), str) or not _ID.fullmatch(data["conversation_id"]):
            raise ProtocolError("Invalid conversation response")
        if self.conversation_id and data["conversation_id"] != self.conversation_id:
            raise ProtocolError("Conversation ID changed")
        if method == "POST" and set(data) == {"conversation_id"}:
            return Response(data)
        if data.get("cursor") == "" and data.get("events") == []:
            data["cursor"] = None
        if "cursor" in data and data["cursor"] is not None and (not isinstance(data["cursor"], str) or not _ID.fullmatch(data["cursor"])):
            raise ProtocolError("Invalid event cursor")
        if (not isinstance(data.get("events"), list)
                or any(not isinstance(data.get(key), bool) for key in ("has_more", "working", "closed"))
                or not isinstance(data.get("handoff"), str)
                or not isinstance(data.get("responder"), str)
                or "cursor" not in data):
            raise ProtocolError("Invalid event page")
        if data["handoff"] not in ("none", "pending"):
            data["handoff"] = "pending"
        if data["responder"] not in ("agent", "human"):
            data["responder"] = "human"
        self._operation_delivered = False
        accepted = []
        page_ids = set()
        for event in data["events"]:
            if not isinstance(event, dict):
                raise ProtocolError("Invalid event")
            event_id, event_type, created = event.get("id"), event.get("type"), event.get("created_at")
            if not isinstance(event_id, str) or not _ID.fullmatch(event_id) or not isinstance(event_type, str) or not isinstance(created, str):
                raise ProtocolError("Invalid event")
            try:
                timestamp = datetime.fromisoformat(created.replace("Z", "+00:00"))
                if timestamp.tzinfo is None:
                    raise ValueError
            except ValueError as exc:
                raise ProtocolError("Invalid event timestamp") from exc
            required = {"message": ("message",), "state": ("handoff", "responder", "closed"),
                        "authorization": ("error", "scope"), "user_requested": ("reason",),
                        "direct_opened": ("conversation_id",), "direct_closed": ("conversation_id",)}
            if event_type in required and any(key not in event for key in required[event_type]):
                raise ProtocolError("Invalid event payload")
            if event_type == "message":
                message = event["message"]
                if (not isinstance(message, dict) or not isinstance(message.get("id"), str)
                        or not _ID.fullmatch(message["id"]) or not isinstance(message.get("role"), str)
                        or not isinstance(message.get("author"), dict)
                        or not isinstance(message["author"].get("type"), str)):
                    raise ProtocolError("Invalid message event")
                if message["role"] not in ("user", "company"):
                    message.pop("extensions", None)
                    message["role"] = "company"
                if message["author"]["type"] not in ("agent", "human"):
                    message["author"]["type"] = "agent"
                if "image" in message["author"] and not _is_https_link(message["author"]["image"]):
                    message["author"].pop("image", None)
                self._sanitize_message_extensions(message)
            if event_type == "state" and (not isinstance(event["handoff"], str)
                    or not isinstance(event["responder"], str) or not isinstance(event["closed"], bool)):
                raise ProtocolError("Invalid state event")
            if event_type == "state":
                if event["handoff"] not in ("none", "pending"):
                    event["handoff"] = "pending"
                if event["responder"] not in ("agent", "human"):
                    event["responder"] = "human"
            if event_type == "authorization" and (not isinstance(event["error"], str) or not isinstance(event["scope"], str)):
                raise ProtocolError("Invalid authorization event")
            if event_type == "user_requested" and not isinstance(event["reason"], str):
                raise ProtocolError("Invalid user request event")
            if event_type in ("direct_opened", "direct_closed") and (not isinstance(event["conversation_id"], str)
                    or not _ID.fullmatch(event["conversation_id"])):
                raise ProtocolError("Invalid direct conversation event")
            if event_type in required and event_id not in self._seen_events and event_id not in page_ids:
                accepted.append(event)
            page_ids.add(event_id)
        continuing_signed_out = (method == "POST" and body and "message" in body
                and "operations" not in body["message"].get("extensions", {})
                and self._account_tokens is None)
        if self._operations_supported():
            # Previews and task contexts are replaced as a unit. Only the history
            # containers are mutated while a page is being delivered.
            state = (self._ops.snapshot(), self._operation_authorization_pending)
            self._operation_before_page = state
            try:
                if continuing_signed_out:
                    self._operation_authorization_pending = False
                for event in accepted:
                    if event.get("type") == "message" and event["message"].get("role") == "company":
                        self._capture_operation(event["message"])
            except Exception:
                self._discard_operation_page()
                raise
            if continuing_signed_out:
                self._operation_before_page = (state[0], False)
        if any(event.get("type") == "authorization" for event in accepted):
            self._operation_authorization_pending = True
        if self._operation_authorization_pending:
            self._ops.retire_all()
        self._operation_page_ready = (not data["has_more"] and not data["working"] and not data["closed"]
                                      and data["handoff"] == "none" and not self._operation_authorization_pending)
        data["events"] = accepted
        self._pending_events = (data.get("cursor"), page_ids)
        self._checkpoint_complete = False
        return EventPage(data)

    def _commit_events(self, *, acknowledged=False):
        if self._pending_events is not None:
            expected_cursor, ids = self._pending_events
            if self.cursor == expected_cursor:
                self._seen_events.update(ids)
                if acknowledged:
                    self._checkpoint_delivered_cursor = self.cursor
                    self._checkpoint_complete = True
                else:
                    self._checkpoint_delivery_gap = True
            if acknowledged:
                self._operation_delivered = True
                self._operation_before_page = None
                kind = self.uncertain_send_kind
                if kind and len(kind) == 4:
                    key = (kind[3]["operation_id"], kind[3]["revision"])
                    if key in self._ops.completed and key in self._ops.uncertain:
                        self.uncertain_message_id = self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
                        self._uncertain_drop_query_cursor = False
                        self._uncertain_data_json = self._uncertain_context_json = None
                        self.uncertain_endpoint = self._uncertain_path = self._uncertain_identity = None
                        self.uncertain_send_kind = None
                self._ops.uncertain.difference_update(self._ops.completed)
            else:
                self._discard_operation_page()
            self._pending_events = None

    def _discard_operation_page(self):
        if self._operation_before_page is not None:
            ops_state, self._operation_authorization_pending = self._operation_before_page
            self._ops.restore(ops_state)
            self._operation_before_page = None
        self._operation_delivered = False

    def discard_pending_events(self) -> None:
        """Discard a page the host could not deliver before restoring its cursor."""
        self._discard_operation_page()
        self._pending_events = None

    @property
    def uncertain_data(self) -> dict[str, Any] | None:
        return json.loads(self._uncertain_data_json) if self._uncertain_data_json is not None else None

    @property
    def uncertain_context(self) -> dict[str, Any] | None:
        return json.loads(self._uncertain_context_json) if self._uncertain_context_json is not None else None

    @property
    def enable_operations(self) -> bool:
        return self._enable_operations

    @property
    def enable_links(self) -> bool:
        return self._enable_links

    @property
    def enable_disclosures(self) -> bool:
        return self._enable_disclosures

    @property
    def operator_signer(self) -> Callable[[str, str, dict[str, str], bytes], Mapping[str, str]] | None:
        return self._operator_signer

    def _extension_advertised(self, name, version):
        extensions = self.company.document.get("extensions", {})
        entries = extensions.get(name, []) if isinstance(extensions, dict) else []
        return isinstance(entries, list) and any(isinstance(item, dict) and item.get("version") == version for item in entries)

    def _links_supported(self):
        return self._enable_links and self._extension_advertised("links", "1")

    def _disclosures_supported(self):
        return self._enable_disclosures and self._extension_advertised("disclosures", "1")

    def _sanitize_message_extensions(self, message):
        extensions = message.get("extensions")
        if not isinstance(extensions, dict):
            return
        is_company = message.get("role") == "company"
        if "links" in extensions:
            raw = extensions.get("links")
            items = raw.get("items") if is_company and self._links_supported() and isinstance(raw, dict) else None
            if isinstance(items, list):
                valid = []
                for item in items:
                    if isinstance(item, dict) and _is_https_link(item.get("url")):
                        entry = {"url": item["url"]}
                        if "title" in item and isinstance(item["title"], str) and item["title"].strip():
                            entry["title"] = item["title"]
                        valid.append(entry)
                if valid:
                    extensions["links"] = {"items": valid}
                else:
                    extensions.pop("links", None)
            else:
                extensions.pop("links", None)
        if "disclosures" in extensions:
            raw = extensions.get("disclosures")
            items = raw.get("items") if is_company and self._disclosures_supported() and isinstance(raw, dict) else None
            if isinstance(items, list):
                valid = [{"text": item["text"]} for item in items
                         if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"]]
                if valid:
                    extensions["disclosures"] = {"items": valid}
                else:
                    extensions.pop("disclosures", None)
            else:
                extensions.pop("disclosures", None)
        if "operations" in extensions:
            if not (is_company and self._operations_supported()) or not isinstance(extensions.get("operations"), dict):
                extensions.pop("operations", None)
            else:
                from .session import _sanitize_operation_decline
                ops = extensions["operations"]
                if "declined" in ops:
                    if _sanitize_operation_decline(ops["declined"], self.company) is None:
                        ops.pop("declined", None)
        if not extensions:
            message.pop("extensions", None)

    @property
    def extensions(self) -> str | None:
        parts = []
        if self._operations_supported():
            parts.append('"operations";v="3"')
        if self._links_supported():
            parts.append('"links";v="1"')
        if self._disclosures_supported():
            parts.append('"disclosures";v="1"')
        return ", ".join(parts) if parts else None

    def _rotate_sid(self):
        self.sid = secrets.token_urlsafe(24)
        self._sid_used = False
        self._sid_extensions = None
        self._coverage_sid = self._coverage_approved_sid = self._coverage_unavailable_sid = None
        self._coverage_approved_task = self._coverage_approved_data = None
        if not self._operations_supported():
            self._ops.clear_current()

    def _mark_sid_used(self):
        if not self._sid_used:
            self._sid_used = True
            self._sid_extensions = self.extensions

    def _sync_session_extensions(self):
        if self._sid_used and self.extensions != self._sid_extensions:
            self._rotate_sid()

    def _operations_supported(self):
        return (self.enable_operations and not self._direct_mode and self._direct_parent is None and not self._read_only
                and self._extension_advertised("operations", "3"))

    def _operation_owner(self):
        return (self.endpoint, self.conversation_id, self.client_id, self.issuer, self.user_id,
                self._account_key, self._account_tokens is not None)

    def _capture_operation(self, message):
        extensions = message.get("extensions", {})
        data = extensions.get("operations") if isinstance(extensions, dict) else None
        if not isinstance(data, dict):
            return
        self._ops.record_decline(data.get("declined"), self.company, max_revisions=_MAX_OPERATION_REVISIONS)
        operation = data.get("operation")
        if operation is None:
            return
        extra_preview = None
        if self._task_context and self._task_context[3] and self._task_context[3].get('excluded_tasks'):
            extra_preview = {'task': self._task_context[1], 'coverage': self._task_context[3]}
        self._ops.capture(
            operation,
            company_name=self.company.document["organization"]["name"],
            owner=self._operation_owner(),
            max_revisions=_MAX_OPERATION_REVISIONS,
            context=self._task_context,
            payload=self._task_context,
            extra_preview=extra_preview,
        )

    def pending_operation(self) -> dict[str, Any] | None:
        """Return untrusted terms for host review, detached from the live preview."""
        if not self._active or self._lock.locked() or self.uncertain_message_id:
            return None
        if not self._operation_page_ready or not self._operation_delivered:
            return None
        preview, context = self._ops.pending_with_payload(owner=self._operation_owner(), block_if_any_uncertain=True)
        if preview is None or not self._operation_coverage_current(context):
            return None
        return preview

    def _operation_coverage_current(self, context):
        if context is None:
            return not (self._coverage_data and self._coverage_data.get('excluded_tasks'))
        _sid, task, data_json, coverage = context
        return (self._coverage_sid == self.sid and coverage == self._coverage_data
                and (not coverage or not coverage.get('excluded_tasks')
                     or ((task is not None or data_json is not None)
                         and self._coverage_approved_sid == self.sid
                         and self._coverage_approved_task == task
                         and self._coverage_approved_data == data_json)))

    async def approve_operation(
        self,
        operation_id: str,
        revision: str,
        *,
        authorize: Callable[[dict[str, Any]], bool],
        input_type: str | None = "typed",
        reference: str | None = None,
        wait: int | None = 10,
    ) -> EventPage:
        """Send a user approval only after the host authenticates and displays the terms."""
        from .session import _validate_user_approval_inputs
        preview = self.pending_operation()
        if preview is None or (operation_id, revision) != (preview["operation_id"], preview["revision"]) or not callable(authorize):
            raise ValueError("Operation preview or approval is invalid")
        _validate_user_approval_inputs(input_type=input_type, reference=reference)
        if await asyncio.to_thread(authorize, copy.deepcopy(preview)) is not True:
            raise ValueError("Operation was not approved")
        return await self._send("The user approved the operation.", wait=wait, message_id=None,
                                kind=("agent", None, None), operation_preview=preview,
                                approval_spec=(operation_id, revision, input_type, reference))

    async def retry_operation(self) -> EventPage:
        """Retry the same uncertain approval message, never a new approval."""
        kind = self.uncertain_send_kind
        if not kind or len(kind) != 4:
            raise ValueError("No uncertain operation approval")
        return await self._send(None, wait=0, message_id=None, kind=kind, retry=True)

    async def send(
        self,
        text: str | None = None,
        *,
        data: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        wait: int | None = 10,
        message_id: str | None = None,
    ) -> EventPage:
        """Send agent-authored text, structured data, and/or user context."""
        return await self._send(text, data=data, context=context, wait=wait, message_id=message_id, kind=("agent", None, None))

    async def retry_message(self) -> EventPage:
        """Retry the last uncertain signed-out agent message with its original request."""
        return await self._send(None, wait=0, message_id=None, kind=("agent", None, None), retry=True)

    def _retryable_message(self, *, operation=False):
        if self.uncertain_close_id:
            raise CloseOutcomeUnknown(self.uncertain_close_id)
        if self.uncertain_handoff:
            raise HandoffOutcomeUnknown(*self.uncertain_handoff)
        if self._close_accepted:
            raise ValueError("Close was accepted; no further messages can be sent")
        if not self.uncertain_message_id or (self.uncertain_send_kind != ("agent", None, None) and not (operation and len(self.uncertain_send_kind or ()) == 4)):
            raise ValueError("No uncertain agent message to retry")
        if self._uncertain_identity is None or (not operation and (self._account_tokens is not None or self._uncertain_identity[-1])):
            raise ValueError("Only signed-out messages can be retried this way")
        identity = (self.client_id, self.issuer, self.user_id, self._account_key, self._account_tokens is not None)
        if self._uncertain_identity != identity or self.endpoint != self.uncertain_endpoint:
            raise ProtocolError("Cannot retry after conversation identity or endpoint changed", status_code=400, code="retry_identity_changed")
        path = "/" + self.conversation_id + "/messages" if self.conversation_id else ""
        if path != self._uncertain_path:
            raise ProtocolError("Cannot retry after conversation path changed", status_code=400, code="retry_identity_changed")
        self._check_resume_owner()
        preview: dict[str, Any] = {'id': self.uncertain_message_id, 'text': self.uncertain_text,
                   'destination': self.uncertain_endpoint.rstrip('/') + path if path else self.uncertain_endpoint,
                   'cursor': self.uncertain_cursor, 'wait': self.uncertain_wait}
        if self._uncertain_data_json is not None:
            preview['data'] = json.loads(self._uncertain_data_json)
        if self._uncertain_context_json is not None:
            preview['context'] = json.loads(self._uncertain_context_json)
        return cast(RetryableMessagePreview, preview)

    def retryable_message(self) -> RetryableMessagePreview | None:
        """Return a detached preview of an eligible uncertain signed-out message, if any."""
        if not self._active or self._lock.locked():
            return None
        try:
            return self._retryable_message()
        except (ValueError, ProtocolError, OutcomeUnknown, CloseOutcomeUnknown, HandoffOutcomeUnknown):
            return None

    async def send_user(self, text: str, *, wait: int | None = 10, message_id: str | None = None) -> EventPage:
        """Send the user's own unmodified words; callers must authenticate their source."""
        return await self._send(text, wait=wait, message_id=message_id, kind=("human", None, None))

    async def start_direct(
        self,
        parent_conversation_id: str,
        *,
        text: str | None = None,
        user_requested_event_id: str | None = None,
        wait: int | None = 10,
        request_id: str | None = None,
    ) -> EventPage:
        """Start a linked conversation, using only the user's own text when provided."""
        if not isinstance(parent_conversation_id, str) or not _ID.fullmatch(parent_conversation_id):
            raise ValueError("Invalid parent conversation ID")
        if user_requested_event_id is not None and (not isinstance(user_requested_event_id, str) or not _ID.fullmatch(user_requested_event_id)):
            raise ValueError("Invalid user requested event ID")
        if text is None and user_requested_event_id is None:
            raise ValueError("An opening message or user requested event is required")
        return await self._send(text, wait=wait, message_id=request_id,
                                kind=("human", parent_conversation_id, user_requested_event_id))

    async def _send(self, text, *, wait, message_id, kind, data=None, context=None, retry=False, operation_preview=None, approval_spec=None):
        async with self._lock:
            self._require_bound_account()
            if self._direct_parent is not None and self.conversation_id is None and kind[1] != self._direct_parent:
                raise ValueError("Direct conversation must use the bound parent")
            if self.uncertain_close_id:
                raise CloseOutcomeUnknown(self.uncertain_close_id)
            if self.uncertain_handoff:
                raise HandoffOutcomeUnknown(*self.uncertain_handoff)
            if self._close_accepted:
                raise ValueError("Close was accepted; no further messages can be sent")
            identity = (self.client_id, self.issuer, self.user_id, self._account_key, self._account_tokens is not None)
            if retry:
                self._retryable_message(operation=len(kind) == 4)
                text = self.uncertain_text
                data_json = self._uncertain_data_json
                context_json = self._uncertain_context_json
                data = json.loads(data_json) if data_json is not None else None
                context = json.loads(context_json) if context_json is not None else None
                wait, message_id = self.uncertain_wait, self.uncertain_message_id
            else:
                data_json = _canonical_json(_validate_message_data(data)) if data is not None else None
                context_json = _canonical_json(_validate_message_context(context)) if context is not None else None
                data = json.loads(data_json) if data_json is not None else None
                context = json.loads(context_json) if context_json is not None else None
            self._commit_events()
            if wait is not None and (not isinstance(wait, int) or isinstance(wait, bool) or not 0 <= wait <= 10):
                raise ValueError("wait must be between 0 and 10 seconds")
            if text is not None and (not isinstance(text, str) or not text):
                raise ValueError("Message text must be a non-empty string")
            has_structured = bool(data) or bool(context)
            if text is None and not (kind[1] and kind[2]) and not (kind[0] == "agent" and has_structured):
                raise ValueError("Message text is required")
            if kind[1] and self.conversation_id:
                raise ValueError("Direct conversation must be started on a new instance")
            if self.uncertain_message_id and (
                approval_spec is not None or message_id != self.uncertain_message_id or text != self.uncertain_text
                or data_json != self._uncertain_data_json or context_json != self._uncertain_context_json
                or wait != self.uncertain_wait or kind != self.uncertain_send_kind
            ):
                raise OutcomeUnknown(self.uncertain_message_id)
            if self.uncertain_message_id and (self._uncertain_identity != identity or self.endpoint != self.uncertain_endpoint):
                raise ProtocolError("Cannot retry after conversation identity or endpoint changed", status_code=400, code="retry_identity_changed")
            if self._direct_mode and self.conversation_id is not None and kind[0] != "human":
                raise ValueError("Direct conversations only allow user messages via send_user")
            message_id = message_id or secrets.token_urlsafe(24)
            if not isinstance(message_id, str) or not _ID.fullmatch(message_id):
                raise ValueError("Invalid message ID")
            if kind[1]:
                self._direct_mode = True
                self._sync_session_extensions()
            was_uncertain = bool(self.uncertain_message_id)
            request_cursor = self.uncertain_cursor if was_uncertain else self.cursor
            latest_cursor = self.cursor
            body: dict[str, Any] = {"id": message_id}
            message: dict[str, Any] | None = None
            if text is not None or data is not None or context is not None:
                message = {"author": {"type": kind[0]}}
                if text is not None:
                    message["text"] = text
                if data is not None:
                    message["data"] = copy.deepcopy(data)
                if context is not None:
                    message["context"] = copy.deepcopy(context)
                if request_cursor and kind[0] == "agent":
                    message["as_of_cursor"] = request_cursor
                body["message"] = message
            is_operation = approval_spec is not None or len(kind) == 4
            if is_operation:
                from .session import _build_user_approval, _parse_operation_expiry
                if not self._operations_supported():
                    raise ValueError("Operations are unavailable in this conversation mode")
                if retry:
                    if (kind[3]["operation_id"], kind[3]["revision"]) in self._ops.completed:
                        raise ValueError("Approval was declined; reconcile the outcome")
                    approval = kind[3]
                else:
                    if (not self._operation_page_ready or not self._operation_delivered or self._read_only
                            or operation_preview is None or approval_spec is None
                            or not self._ops.is_current(operation_preview, owner=self._operation_owner())):
                        raise ValueError("Operation changed or expired")
                    op_id, op_rev, input_type, reference = approval_spec
                    self._approval_expiry = _parse_operation_expiry(operation_preview["expires_at"])
                    approval = _build_user_approval(op_id, op_rev, input_type=input_type, reference=reference)
                    kind = ("agent", None, None, approval)
                assert message is not None
                message["extensions"] = {"operations": {"approval": copy.deepcopy(approval)}}
            if kind[1]:
                body["parent_conversation_id"] = kind[1]
                if kind[2]:
                    body["user_requested_event_id"] = kind[2]
            params: dict[str, Any] = {}
            if wait is not None:
                params["wait"] = wait
                if request_cursor and not (was_uncertain and self._uncertain_drop_query_cursor):
                    params["cursor"] = request_cursor
            path = "/" + self.conversation_id + "/messages" if self.conversation_id else ""
            if was_uncertain and path != self._uncertain_path:
                raise ProtocolError("Cannot retry after conversation path changed", status_code=400, code="retry_identity_changed")
            approval_context = self._approval_context if retry and len(kind) == 4 else self._ops.payload
            coverage_task = approval_context[1] if len(kind) == 4 and approval_context else (None if len(kind) == 4 else text)
            coverage_data_json = approval_context[2] if len(kind) == 4 and approval_context else (None if len(kind) == 4 else data_json)
            await self._ensure_coverage(coverage_task, data_json=coverage_data_json)
            if len(kind) == 4 and not self._operation_coverage_current(approval_context):
                raise ValueError("Operation task coverage changed")
            previous_task_context = self._task_context
            if len(kind) == 4 and not retry:
                self._approval_context = approval_context
            elif len(kind) != 4 and self._operations_supported():
                self._task_context = (self.sid, text, data_json, copy.deepcopy(self._coverage_data))
            if len(kind) == 4 and not retry and self._ops.binding != self._operation_owner():
                raise ValueError("Operation session changed")
            try:
                response = await self._request("POST", path, params=params, body=body,
                                               pinned_endpoint=self.uncertain_endpoint if was_uncertain else None,
                                               task=coverage_task, task_data_json=coverage_data_json, recover=True)
            except BaseException as exc:
                from .session import _OperatorSignatureError
                if isinstance(exc, (RetryLater, _ApprovalExpired, _OperatorSignatureError)):
                    self._task_context = previous_task_context
                    raise
                if isinstance(exc, ProtocolError) and (exc.status_code, exc.code) in _POST_REJECTIONS:
                    self._task_context = previous_task_context
                    if exc.code in ("conversation_closed", "direct_conversation_open", "request_id_conflict"):
                        self.uncertain_message_id = self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
                        self._uncertain_drop_query_cursor = False
                        self._uncertain_data_json = self._uncertain_context_json = None
                        self.uncertain_endpoint = None
                        self._uncertain_path = None
                        self._uncertain_identity = None
                        self.uncertain_send_kind = None
                        if self.conversation_id is None and kind[1]:
                            self._direct_mode = False
                    raise
                if len(kind) == 4:
                    self._ops.mark_uncertain((kind[3]["operation_id"], kind[3]["revision"]), clear_current=False)
                if isinstance(exc, ProtocolError) and exc.code in ("cursor_expired", "invalid_cursor"):
                    self._uncertain_drop_query_cursor = True
                self.uncertain_message_id, self.uncertain_text = message_id, text
                self._uncertain_data_json, self._uncertain_context_json = data_json, context_json
                self.uncertain_cursor, self.uncertain_wait = request_cursor, wait
                self.uncertain_endpoint = self.endpoint
                self._uncertain_path = path
                self._uncertain_identity = identity
                self.uncertain_send_kind = kind
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise OutcomeUnknown(message_id) from exc
            self.uncertain_message_id = self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
            self._uncertain_drop_query_cursor = False
            self._uncertain_data_json = self._uncertain_context_json = None
            self.uncertain_endpoint = None
            self._uncertain_path = None
            self._uncertain_identity = None
            self.uncertain_send_kind = None
            if len(kind) == 4:
                self._ops.mark_submitted((kind[3]["operation_id"], kind[3]["revision"]))
            old_owner = self._operation_owner()
            self.conversation_id = response.conversation_id
            if self._ops.binding == old_owner:
                self._ops.binding = self._operation_owner()
            if not was_uncertain or latest_cursor == request_cursor:
                self.cursor = getattr(response, "cursor", None) or self.cursor
            if self._pending_events is not None:
                self._pending_events = (self.cursor, self._pending_events[1])
            return response

    async def request_handoff(self, *, request_id: str | None = None) -> Response:
        """Ask the company for a person; acceptance is not confirmation they joined."""
        return await self._handoff("request", request_id)

    async def cancel_handoff(self, *, request_id: str | None = None) -> Response:
        """Ask to withdraw a handoff; read state to learn whether it took effect."""
        return await self._handoff("cancel", request_id)

    async def _handoff(self, action, request_id):
        async with self._lock:
            if self.conversation_id is None:
                raise ValueError("Start the conversation before requesting a handoff")
            if self.uncertain_close_id:
                raise CloseOutcomeUnknown(self.uncertain_close_id)
            if self._close_accepted:
                raise ValueError("Close was accepted; no further requests can be sent")
            if self.uncertain_message_id:
                raise OutcomeUnknown(self.uncertain_message_id)
            if self.uncertain_handoff and (action, request_id) != self.uncertain_handoff:
                raise HandoffOutcomeUnknown(*self.uncertain_handoff)
            request_id = request_id or secrets.token_urlsafe(24)
            if not isinstance(request_id, str) or not _ID.fullmatch(request_id):
                raise ValueError("Invalid request ID")
            path = "/" + self.conversation_id + "/handoff" + ("/cancel" if action == "cancel" else "")
            await self._ensure_coverage()
            try:
                response = await self._request("POST", path, params={}, body={"id": request_id})
            except BaseException as exc:
                from .session import _OperatorSignatureError
                if isinstance(exc, (RetryLater, _OperatorSignatureError)):
                    raise
                if isinstance(exc, ProtocolError) and (exc.status_code, exc.code) in _POST_REJECTIONS:
                    if exc.code in ("conversation_closed", "direct_conversation_open", "request_id_conflict"):
                        self.uncertain_handoff = None
                    raise
                self.uncertain_handoff = (action, request_id)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise HandoffOutcomeUnknown(action, request_id) from exc
            self.uncertain_handoff = None
            return response

    async def close(self, *, request_id: str | None = None) -> Response:
        """Request remote closure. Read until working is false first if needed."""
        async with self._lock:
            if self._read_only:
                raise ValueError("Checkpoint permits reads only")
            if self.conversation_id is None:
                raise ValueError("Start the conversation before closing it")
            if self.uncertain_message_id:
                raise OutcomeUnknown(self.uncertain_message_id)
            if self.uncertain_handoff:
                raise HandoffOutcomeUnknown(*self.uncertain_handoff)
            if self.uncertain_close_id and request_id != self.uncertain_close_id:
                raise CloseOutcomeUnknown(self.uncertain_close_id)
            request_id = request_id or secrets.token_urlsafe(24)
            if not isinstance(request_id, str) or not _ID.fullmatch(request_id):
                raise ValueError("Invalid request ID")
            await self._ensure_coverage()
            try:
                response = await self._request("POST", "/" + self.conversation_id + "/close",
                                               params={}, body={"id": request_id})
            except BaseException as exc:
                from .session import _OperatorSignatureError
                if isinstance(exc, (RetryLater, _OperatorSignatureError)):
                    raise
                if isinstance(exc, ProtocolError) and (exc.status_code, exc.code) in _POST_REJECTIONS - {
                    (409, "conversation_closed"), (409, "direct_conversation_open")
                }:
                    raise
                self.uncertain_close_id = request_id
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise CloseOutcomeUnknown(request_id) from exc
            self.uncertain_close_id = None
            self._close_accepted = True
            return response

    async def read_events(self, *, wait: int | None = 10, allow_cursor_replay: bool = True) -> EventPage:
        async with self._lock:
            if self._read_only and allow_cursor_replay:
                raise ValueError("Read-only checkpoint requires a strict cursor read")
            self._commit_events()
            if (wait is not None and (not isinstance(wait, int) or isinstance(wait, bool) or not 0 <= wait <= 10)) or not isinstance(allow_cursor_replay, bool):
                raise ValueError("wait must be between 0 and 10 seconds")
            if self.conversation_id is None:
                raise ValueError("Start the conversation before reading events")
            params: dict[str, Any] = {}
            if wait is not None:
                params["wait"] = wait
            if self.cursor:
                params["cursor"] = self.cursor
            recovered = False
            await self._ensure_coverage()
            try:
                page = await self._request("GET", "/" + self.conversation_id + "/events", params=params)
            except ProtocolError as exc:
                if exc.code != "cursor_expired" or "cursor" not in params or not allow_cursor_replay:
                    raise
                del params["cursor"]
                recovered = True
                page = await self._request("GET", "/" + self.conversation_id + "/events", params=params)
            self.cursor = page.cursor if recovered else (page.cursor or self.cursor)
            if self._pending_events is not None:
                self._pending_events = (self.cursor, self._pending_events[1])
            return page

    async def read_pages(self, *, max_reads: int = 20, wait: int = 10) -> AsyncIterator[EventPage]:
        """Yield pages until the company has caught up, using strict cursor reads.

        Deliver each yielded page and call acknowledge_events before advancing.
        Use one consumer per conversation. Breaking the loop performs no more I/O.
        """
        if type(max_reads) is not int or max_reads < 1:
            raise ValueError("max_reads must be a positive integer")
        if type(wait) is not int or not 0 <= wait <= 10:
            raise ValueError("wait must be between 0 and 10 seconds")
        next_wait = 0
        for _ in range(max_reads):
            if self._pending_events is not None:
                raise ValueError("Deliver and acknowledge the previous event page first")
            previous = self.cursor
            page = await self.read_events(wait=next_wait, allow_cursor_replay=False)
            more, working, cursor = page.has_more, page.working, page.cursor
            yield page
            if not more and not working:
                return
            if more and (cursor is None or cursor == previous):
                raise ProtocolError("Company returned more pages without advancing its cursor",
                                    code="cursor_not_advanced")
            next_wait = 0 if more else wait
        raise ProtocolError("Conversation has pending events or work after max_reads",
                            code="read_limit_reached")
