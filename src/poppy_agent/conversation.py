"""Signed-out Poppy conversations with host-owned identity and key custody."""

import asyncio
import base64
import copy
import hashlib
import json
import math
import re
import secrets
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

import httpx

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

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


def _jwt(header, claims, key):
    data = (_b64(_json(header)) + "." + _b64(_json(claims))).encode()
    if isinstance(key, ec.EllipticCurvePrivateKey) and isinstance(key.curve, ec.SECP256R1):
        r, s = decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA256())))
        signature = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    elif isinstance(key, rsa.RSAPrivateKey):
        signature = key.sign(data, padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=48), hashes.SHA384())
    else:
        raise ValueError("Identity key must be P-256 or RSA")
    return data.decode() + "." + _b64(signature)


class UnsupportedConversation(ValueError):
    """The company does not advertise a supported signed-out conversation."""


class Signer:
    """Create short-lived per-user delegated Session signatures from an identity key."""
    def __init__(self, key, key_id):
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("Identity key ID is required")
        self.key, self.key_id = key, key_id

    def delegate(self, client_id):
        return _Delegation(self.key, self.key_id, client_id)


class _Delegation:
    def __init__(self, key, key_id, client_id):
        self.key = ec.generate_private_key(ec.SECP256R1())
        public = self.key.public_key().public_numbers()
        jwk = {"crv": "P-256", "kty": "EC", "x": _b64(public.x.to_bytes(32, "big")),
               "y": _b64(public.y.to_bytes(32, "big"))}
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


class OutcomeUnknown(Exception):
    """A send may have reached the company; retry only with this same message ID."""
    def __init__(self, message_id):
        super().__init__("The message outcome is unknown; retry with the same message_id")
        self.message_id = message_id


class CloseOutcomeUnknown(Exception):
    """A close may have reached the company; retry with the same request ID."""
    def __init__(self, request_id):
        super().__init__("The close outcome is unknown; retry with the same request_id")
        self.request_id = request_id


class HandoffOutcomeUnknown(Exception):
    """A handoff request may have reached the company; retry the same action and ID."""
    def __init__(self, action, request_id):
        super().__init__("The handoff outcome is unknown; retry the same action and request_id")
        self.action, self.request_id = action, request_id


class ProtocolError(Exception):
    def __init__(self, message, *, status_code=None, code="protocol_error", extension=None, required_scope=None, resource_metadata=None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.extension = extension
        self.required_scope = required_scope
        self.resource_metadata = resource_metadata


class RetryLater(ProtocolError):
    """A company rate limit prevents requests until the indicated delay has elapsed."""
    def __init__(self, remaining):
        super().__init__("Company rate limit is active", code="retry_later")
        self.retry_after = math.ceil(remaining) if math.isfinite(remaining) else None


class Response:
    def __init__(self, data):
        self._data = data
        for key in ("conversation_id", "cursor", "events", "working", "has_more", "closed", "handoff", "responder"):
            if key in data:
                setattr(self, key, data[key])

    def model_dump(self, **_kwargs):
        return dict(self._data)


class SignedOutConversation:
    """One in-memory Session. The host supplies a published identity and pairwise ID."""
    def __init__(self, domain, *, client_id, pairwise_user_id, signer, tenant_id="poppy-agent", authorize_destination=None, allow_signed_in_only=False, enable_operations=False):
        self.allow_signed_in_only = allow_signed_in_only is True
        self._enable_operations = enable_operations is True
        self._account_tokens = self._account_key = self._authorize_account = None
        self._account_scopes = frozenset()
        self.domain, self.client_id = domain, client_id
        self.pairwise_user_id, self.signer = pairwise_user_id, signer
        self.authorize_destination = authorize_destination
        self._lock = asyncio.Lock()
        self.conversation_id = self.cursor = self.uncertain_message_id = None
        self.uncertain_close_id = None
        self.uncertain_handoff = None
        self.uncertain_send_kind = None
        self._close_accepted = False
        self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
        self.uncertain_endpoint = None
        self._uncertain_path = None
        self._uncertain_identity = None
        self._seen_events = set()
        self._pending_events = None
        self._checkpoint_complete = False
        self._checkpoint_delivery_gap = False
        self._checkpoint_delivered_cursor = None
        self._resume_endpoint = None
        self._resume_owner = None
        self._resume_version = None
        self._resume_attempted = False
        self._direct_parent = None
        self._checkpoint_account_required = False
        self._read_only = False
        self._active = False
        self._sid_used = False
        self._sid_extensions = None
        self._retry_after = 0.0
        self._operation = None
        self._operation_binding = None
        self._task_context = self._operation_context = self._approval_context = None
        self._operation_revisions = {}
        self._completed_operations = set()
        self._retired_operations = set()
        self._submitted_operations = set()
        self._uncertain_operations = set()
        self._operation_latest = {}
        self._approval_expiry = None
        self._direct_mode = False
        self._operation_page_ready = False
        self._operation_authorization_pending = False
        self._operation_delivered = False
        self._operation_before_page = None

    async def __aenter__(self):
        # Discovery and transport are shared with the public discovery entry point.
        from . import discover_async, _safe_client
        company = await discover_async(self.domain)
        self.http = _safe_client()
        try:
            await self._select_company(company)
            self.company = company
            self._coverage_sid = self._coverage_approved_sid = self._coverage_unavailable_sid = None
            self._coverage_data = None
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
        from . import _authorize_url
        document = company.document
        company_host = document["organization"]["domain"].lower().rstrip(".")
        if company_host != self.domain.lower().rstrip("."):
            if self.authorize_destination is None:
                raise ValueError("Company discovery redirected to a different domain")
            await _authorize_url(company.source_url, self.authorize_destination)
        protocol = next((p for p in document.get("agent", {}).get("protocols", []) if p.get("type") == "poppy"), None)
        if not protocol or (protocol.get("access") == "signed_in" and not self.allow_signed_in_only):
            raise UnsupportedConversation("Company does not advertise a supported Poppy conversation")
        endpoint = str(httpx.URL(protocol["endpoint"]))
        target = urlsplit(endpoint)
        if target.scheme != "https" or not target.hostname or target.port not in (None, 443) or target.username or target.password or target.query or target.fragment:
            raise ValueError("Conversation endpoint is not on the company domain")
        if target.hostname != company_host:
            if self.authorize_destination is None:
                raise ValueError("Conversation endpoint is not on the company domain")
            await _authorize_url(endpoint, self.authorize_destination)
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

    async def __aexit__(self, *_):
        self._active = False
        self._account_tokens = None
        await self.http.aclose()

    async def attach_account(self, tokens, *, account_key, required_scopes, authorize_account):
        """Attach host-verified account credentials; starts a new Session if declared extensions change."""
        from .oauth import Tokens
        async with self._lock:
            if self._read_only and self._account_key is None:
                raise ValueError("Checkpoint permits reads only")
            if self._direct_parent is not None and self._account_key is None:
                raise ValueError("Direct conversation is bound to a signed-out parent")
            if (not isinstance(tokens, Tokens) or tokens.issuer != self.issuer or tokens.client_id != self.client_id
                    or not tokens.user_id or tokens.user_id != self.user_id or tokens.refresh_status != "ready"
                    or not isinstance(tokens.access_token, str) or not tokens.access_token
                    or not isinstance(tokens.token_type, str) or tokens.token_type.lower() not in ("bearer", "dpop")
                    or (tokens.token_type.lower() == "dpop" and tokens.dpop_key is None)):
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

    async def detach_account(self):
        """Stop sending the access token; this does not revoke any refresh token."""
        async with self._lock:
            if self._read_only:
                raise ValueError("Checkpoint permits reads only")
            self._account_tokens = self._authorize_account = None
            self._account_scopes = frozenset()

    def acknowledge_events(self):
        """Record that the host delivered the latest event page to its intended recipient."""
        if not self._active or self._lock.locked() or getattr(self, 'output_pending', False):
            raise ValueError("Conversation request is in progress")
        if self._pending_events is not None and self._pending_events[0] != self.cursor:
            raise ValueError("Event page cursor was changed before delivery")
        self._commit_events(acknowledged=True)

    def export_checkpoint(self):
        """Export private owner-bound state only after the host has delivered the page."""
        return self._export_checkpoint(allow_accepted_close=False)

    def export_read_checkpoint(self):
        """Export a delivered cursor after close for strict read-only resumption."""
        if not self._close_accepted:
            raise ValueError("Close has not been accepted")
        return self._export_checkpoint(allow_accepted_close=True)

    def _export_checkpoint(self, *, allow_accepted_close):
        if (self._lock.locked() or not self._active or not getattr(self, 'sid', None) or not isinstance(self.conversation_id, str)
                or not _ID.fullmatch(self.conversation_id) or not self._checkpoint_complete
                or self._pending_events is not None or getattr(self, 'output_pending', False)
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
        data = {'version': 1, 'domain': self.domain, 'client_id': self.client_id, 'issuer': self.issuer,
                'endpoint': self.endpoint, 'user_id': self.user_id, 'account_key': self._account_key,
                'conversation_id': self.conversation_id, 'cursor': self.cursor, 'protocol_version': self.selected_version}
        if allow_accepted_close:
            data['version'] = 2
        if len(json.dumps(data, ensure_ascii=True)) > 8192:
            raise ValueError("Checkpoint is too large")
        return data

    def resume_checkpoint(self, checkpoint):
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

    def bind_direct_parent(self, checkpoint):
        """Bind a fresh child to a trusted parent checkpoint without sending a request."""
        if not isinstance(checkpoint, dict) or checkpoint.get('version') != 1:
            raise ValueError("Direct conversation requires an active parent checkpoint")
        self.resume_checkpoint(checkpoint)
        parent = self.conversation_id
        self.conversation_id = self.cursor = None
        self._checkpoint_complete = False
        self._checkpoint_delivered_cursor = None
        self._direct_parent = parent
        return parent

    async def account_resource(self):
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
    def coverage(self):
        return self._coverage_data if self._coverage_sid == self.sid else None

    async def task_coverage(self):
        """Fetch task coverage for this conversation's current Session."""
        async with self._lock:
            return await self._load_coverage()

    async def _load_coverage(self):
        self._check_resume_owner()
        from .session import SignedOutSession, _validate_task_coverage
        tasks = self.company.document.get('tasks')
        self._coverage_approved_sid = None
        if tasks is None:
            self._coverage_sid, self._coverage_data = self.sid, None
            return None
        if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
            raise ProtocolError('Invalid task coverage')
        endpoint = str(httpx.URL(tasks['endpoint']))
        self._mark_sid_used()
        try:
            result = await SignedOutSession._request_locked(self, 'GET', endpoint, lambda url: url == endpoint, False)
        except ProtocolError as exc:
            if (exc.status_code, exc.code) not in ((400, 'session_ended'), (400, 'version_unsupported')):
                raise
            if exc.code == 'version_unsupported':
                from . import discover_async
                company = await discover_async(self.domain)
                if company.identifier != self.issuer or company.protocol_version == self.selected_version:
                    raise
                await self._select_company(company, expected_endpoint=self.uncertain_endpoint if self.uncertain_message_id else self._resume_endpoint)
                self.company, self.selected_version = company, company.protocol_version
            self._rotate_sid()
            tasks = self.company.document.get('tasks')
            if tasks is None:
                self._coverage_sid, self._coverage_data = self.sid, None
                return None
            if not isinstance(tasks, dict) or not isinstance(tasks.get('endpoint'), str):
                raise ProtocolError('Invalid task coverage')
            endpoint = str(httpx.URL(tasks['endpoint']))
            self._mark_sid_used()
            result = await SignedOutSession._request_locked(self, 'GET', endpoint, lambda url: url == endpoint, False)
        if result.status_code != 200 or not isinstance(result.data, dict):
            raise ProtocolError('Task coverage request failed', status_code=result.status_code)
        self._coverage_data = _validate_task_coverage(result.data, self.company)
        self._coverage_sid = self.sid
        return self._coverage_data

    def approve_task_coverage(self, authorize, *, task=None):
        """Record a trusted host decision about this Session's exclusions."""
        if self._coverage_sid != self.sid or not callable(authorize) or authorize(self._coverage_data) is not True:
            raise ValueError('Task coverage was not approved for this session')
        self._coverage_approved_sid = self.sid
        self._coverage_approved_task = task

    async def _ensure_coverage(self, task=None):
        if self._coverage_sid != self.sid:
            await self._load_coverage()
        if (self._coverage_data and self._coverage_data.get('excluded_tasks')
                and (self._coverage_approved_sid != self.sid or (task is not None and task != self._coverage_approved_task))):
            raise ProtocolError('Task coverage requires host review', status_code=400, code='coverage_required')

    async def _request(self, method, path, *, params, body=None, pinned_endpoint=None, task=None, recover=True):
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
                        expected = pinned_endpoint or (self.uncertain_endpoint if self.uncertain_message_id else self._resume_endpoint)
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
            await self._ensure_coverage(task)
        except RetryLater:
            raise
        except Exception as exc:
            raise ProtocolError("Recheck task coverage for the new session", status_code=400, code="coverage_required") from exc
        if self._operations_supported() and method == "POST" and body and isinstance(body.get("message"), dict) and "operations" not in body["message"].get("extensions", {}):
            self._task_context = (self.sid, task, copy.deepcopy(self._coverage_data))
        return await self._request_once(method, path, params=params, body=body)

    async def _request_once(self, method, path, *, params, body=None):
        tokens = self._account_tokens
        if tokens is not None:
            async with tokens._refresh_lock:
                return await self._request_once_inner(method, path, params=params, body=body, tokens=tokens)
        return await self._request_once_inner(method, path, params=params, body=body, tokens=None)

    async def _request_once_inner(self, method, path, *, params, body, tokens):
        from . import _assert_safe_url, _retry_delay
        if method == "GET" and path.endswith("/events"):
            self._operation_delivered = False
        delay = self._retry_after - time.monotonic()
        if delay > 0:
            raise RetryLater(delay)
        url = str(httpx.URL(self.endpoint.rstrip("/") + path if path else self.endpoint))
        await _assert_safe_url(url)
        if time.time() >= self.delegation.expires - 30:
            self.delegation = self.signer.delegate(self.client_id)
        if tokens is None and self._signed_in_only:
            raise ProtocolError("Account credentials required", status_code=400, code="account_required")
        if tokens is not None:
            try:
                from .oauth import _resource_for_server
                if (tokens.refresh_status != "ready" or tokens.issuer != self.issuer or tokens.client_id != self.client_id
                        or tokens.user_id != self.user_id or not self._account_scopes <= tokens.scopes):
                    raise ValueError
                resource = await _resource_for_server(self.endpoint, self.company_host, self.issuer)
                if tokens.resource != resource:
                    raise ValueError
                target = str(httpx.URL(url, params=params))
                approved = await asyncio.to_thread(self._authorize_account, method, target,
                                                   json.loads(json.dumps(body)) if body is not None else None)
                if approved is not True:
                    raise ValueError
            except Exception as exc:
                from . import DiscoveryError
                if isinstance(exc, DiscoveryError) and exc.status_code == 429:
                    raise RetryLater(exc.retry_after if exc.retry_after is not None else math.inf) from None
                raise ProtocolError("Account request was not authorized", status_code=400, code="account_preflight_failed") from None
        def request_headers(nonce=None):
            result = {"Accept-Encoding": "identity", "Poppy-Version": self.version,
                      "Poppy-Session": self.delegation.session(self.client_id, self.issuer, self.sid, self.user_id,
                                                               method, url, tokens.access_token if tokens else None)}
            if self.extensions:
                result["Poppy-Extensions"] = self.extensions
            if tokens:
                result["Authorization"] = tokens.token_type + " " + tokens.access_token
                if tokens.token_type.lower() == "dpop":
                    result["DPoP"] = tokens.dpop(method, url, nonce)
            return result

        async def fetch(nonce=None):
            if (body and isinstance(body.get("message"), dict)
                    and "operations" in body["message"].get("extensions", {})
                    and not self.uncertain_message_id and self._approval_expiry <= datetime.now(timezone.utc)):
                raise _ApprovalExpired("Approval expired; reconcile the outcome")
            self._mark_sid_used()
            async with self.http.stream(method, url, params=params, json=body, headers=request_headers(nonce), follow_redirects=False, timeout=20) as response:
                status = response.status_code
                challenge = response.headers.get("www-authenticate", "")[:2048]
                if tokens and tokens.token_type.lower() == "dpop" and status == 401 and "use_dpop_nonce" in challenge.lower():
                    requested_nonce = response.headers.get("dpop-nonce", "")
                    if requested_nonce and len(requested_nonce) <= 1024:
                        return status, b"", challenge, requested_nonce
                if status == 429:
                    delay = _retry_delay(response.headers.get("retry-after", ""))
                    handoff = method == "POST" and path.endswith(("/handoff", "/handoff/cancel"))
                    if handoff and delay is None:
                        delay = 60
                    if delay is not None:
                        self._retry_after = max(self._retry_after, time.monotonic() + delay)
                    if handoff:
                        raise RetryLater(delay)
                if response.headers.get("content-encoding", "identity").lower().strip() != "identity":
                    raise ProtocolError("Compressed conversation response is not supported", status_code=status if status >= 400 else None)
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content.extend(chunk)
                    if len(content) > 1024 * 1024:
                        raise ProtocolError("Conversation response too large")
                return status, content, challenge, None
        status, content, challenge, nonce = await asyncio.wait_for(fetch(), timeout=20)
        if nonce is not None:
            status, content, challenge, nonce = await asyncio.wait_for(fetch(nonce), timeout=20)
            if nonce is not None:
                raise ProtocolError("DPoP nonce rejected", status_code=401, code="invalid_token")
        match = re.search(r'\berror\s*=\s*"(invalid_token|insufficient_scope)"', challenge)
        if (status == 401 and re.search(r'\b(?:Bearer|DPoP)\b', challenge, re.IGNORECASE)) or (status == 403 and match and match.group(1) == "insufficient_scope"):
            code = match.group(1) if match else "insufficient_scope"
            auth_exc = ProtocolError("Company requires account authorization", status_code=status, code=code)
            scopes = re.search(r'\bscope\s*=\s*"([\x21\x23-\x5b\x5d-\x7e ]{1,512})"', challenge)
            auth_exc.required_scope = scopes.group(1) if scopes else None
            auth_exc.resource_metadata = None
            metadata = re.search(r'\bresource_metadata\s*=\s*"([^"\s]{1,1024})"', challenge)
            if metadata:
                from . import _is_https_url
                if _is_https_url(metadata.group(1)):
                    auth_exc.resource_metadata = metadata.group(1)
            raise auth_exc
        try:
            data = json.loads(content)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProtocolError("Invalid conversation response", status_code=status if status >= 400 else None) from exc
        if not 200 <= status < 300:
            code = data.get("error") if isinstance(data, dict) else None
            if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", code):
                code = "protocol_error"
            raise ProtocolError("Company rejected conversation request", status_code=status, code=code)
        expected = 200 if method == "GET" else (202 if path else 201)
        if status != expected:
            raise ProtocolError("Unexpected conversation status")
        if not isinstance(data, dict) or not isinstance(data.get("conversation_id"), str) or not _ID.fullmatch(data["conversation_id"]):
            raise ProtocolError("Invalid conversation response")
        if self.conversation_id and data["conversation_id"] != self.conversation_id:
            raise ProtocolError("Conversation ID changed")
        if method == "POST" and "wait" not in params:
            return Response(data)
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
            state = (self._operation, self._operation_binding, self._operation_revisions.copy(),
                     self._operation_latest.copy(), self._completed_operations.copy(), self._operation_authorization_pending,
                     self._operation_context, self._retired_operations.copy())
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
                self._operation_before_page = (*state[:5], False, *state[6:])
        if any(event.get("type") == "authorization" for event in accepted):
            self._operation_authorization_pending = True
        if self._operation_authorization_pending:
            self._retired_operations.update(self._operation_revisions)
            self._operation = self._operation_binding = None
        self._operation_page_ready = (not data["has_more"] and not data["working"] and not data["closed"]
                                      and data["handoff"] == "none" and not self._operation_authorization_pending)
        data["events"] = accepted
        self._pending_events = (data.get("cursor"), page_ids)
        self._checkpoint_complete = False
        return Response(data)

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
                    if key in self._completed_operations and key in self._uncertain_operations:
                        self.uncertain_message_id = self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
                        self.uncertain_endpoint = self._uncertain_path = self._uncertain_identity = None
                        self.uncertain_send_kind = None
                self._uncertain_operations.difference_update(self._completed_operations)
            else:
                self._discard_operation_page()
            self._pending_events = None

    def _discard_operation_page(self):
        if self._operation_before_page is not None:
            (self._operation, self._operation_binding, self._operation_revisions,
             self._operation_latest, self._completed_operations, self._operation_authorization_pending,
             self._operation_context, self._retired_operations) = self._operation_before_page
            self._operation_before_page = None
        self._operation_delivered = False

    def discard_pending_events(self):
        """Discard a page the host could not deliver before restoring its cursor."""
        self._discard_operation_page()
        self._pending_events = None

    @property
    def enable_operations(self):
        return self._enable_operations

    @property
    def extensions(self):
        return '"operations";v="3"' if self._operations_supported() else None

    def _rotate_sid(self):
        self.sid = secrets.token_urlsafe(24)
        self._sid_used = False
        self._sid_extensions = None
        self._coverage_sid = self._coverage_approved_sid = None
        self._operation = self._operation_binding = None

    def _mark_sid_used(self):
        if not self._sid_used:
            self._sid_used = True
            self._sid_extensions = self.extensions

    def _sync_session_extensions(self):
        if self._sid_used and self.extensions != self._sid_extensions:
            self._rotate_sid()

    def _operations_supported(self):
        extensions = self.company.document.get("extensions", {})
        entries = extensions.get("operations", []) if isinstance(extensions, dict) else []
        return (self.enable_operations and not self._direct_mode and self._direct_parent is None and not self._read_only
                and self._account_key is None and self._account_tokens is None
                and isinstance(entries, list) and any(isinstance(item, dict) and item.get("version") == "3" for item in entries))

    def _operation_owner(self):
        return (self.endpoint, self.conversation_id, self.client_id, self.issuer, self.user_id,
                self._account_key, self._account_tokens is not None, self.sid)

    def _check_operation_capacity(self, key):
        if (key not in self._operation_revisions and key not in self._completed_operations
                and len(self._operation_revisions.keys() | self._completed_operations) >= _MAX_OPERATION_REVISIONS):
            raise ProtocolError("Operation revision limit reached")

    def _capture_operation(self, message):
        extensions = message.get("extensions", {})
        data = extensions.get("operations") if isinstance(extensions, dict) else None
        if not isinstance(data, dict):
            return
        decline = data.get("declined")
        if isinstance(decline, dict) and all(isinstance(decline.get(k), str) and _ID.fullmatch(decline[k]) for k in ("operation_id", "revision")):
            key = (decline["operation_id"], decline["revision"])
            self._check_operation_capacity(key)
            self._completed_operations.add(key)
            if self._operation and (decline["operation_id"], decline["revision"]) == (self._operation["operation_id"], self._operation["revision"]):
                self._operation = self._operation_binding = None
        operation = data.get("operation")
        if operation is None:
            return
        if (not isinstance(operation, dict) or any(not isinstance(operation.get(k), str) or not _ID.fullmatch(operation[k]) for k in ("operation_id", "revision"))
                or not isinstance(operation.get("terms"), dict) or not isinstance(operation.get("expires_at"), str)
                or ("summary" in operation and not isinstance(operation["summary"], str))):
            raise ProtocolError("Invalid operation")
        try:
            expiry = datetime.fromisoformat(operation["expires_at"].replace("Z", "+00:00"))
            if expiry.tzinfo is None:
                raise ValueError
        except ValueError as exc:
            raise ProtocolError("Invalid operation expiry") from exc
        key = (operation["operation_id"], operation["revision"])
        if key in self._completed_operations or key in self._retired_operations or key in self._submitted_operations:
            return
        self._check_operation_capacity(key)
        terms = hashlib.sha256(json.dumps([operation["terms"], operation["expires_at"]], sort_keys=True, allow_nan=False).encode()).digest()
        previous = self._operation_revisions.get(key)
        context_digest = hashlib.sha256(json.dumps(self._task_context, sort_keys=True, allow_nan=False).encode()).digest()
        if previous is not None:
            previous_terms, previous_context = previous
            if previous_terms != terms:
                raise ProtocolError("Operation revision changed terms")
            if self._operation_latest.get(operation["operation_id"]) != operation["revision"] or previous_context != context_digest:
                return
        self._operation_revisions[key] = (terms, context_digest)
        self._operation_latest[operation["operation_id"]] = operation["revision"]
        self._operation = {k: copy.deepcopy(operation[k]) for k in ("operation_id", "revision", "summary", "terms", "expires_at") if k in operation}
        self._operation["company"] = self.company.document["organization"]["name"]
        self._operation_binding = self._operation_owner()
        self._operation_context = self._task_context
        if self._operation_context and self._operation_context[2] and self._operation_context[2].get('excluded_tasks'):
            self._operation['task'] = self._operation_context[1]
            self._operation['coverage'] = copy.deepcopy(self._operation_context[2])

    def pending_operation(self):
        """Return untrusted terms for host review, detached from the live preview."""
        if not self._active or self._lock.locked() or self.uncertain_message_id or self._operation_binding != self._operation_owner():
            return None
        if self._uncertain_operations or not self._operation_page_ready or not self._operation_delivered:
            return None
        if (self._operation is None
                or (self._operation["operation_id"], self._operation["revision"]) in self._submitted_operations
                or datetime.fromisoformat(self._operation["expires_at"].replace("Z", "+00:00")) <= datetime.now(timezone.utc)):
            return None
        if not self._operation_coverage_current(self._operation_context):
            return None
        return copy.deepcopy(self._operation)

    def _operation_coverage_current(self, context):
        if context is None:
            return not (self._coverage_data and self._coverage_data.get('excluded_tasks'))
        sid, task, coverage = context
        return (sid == self.sid and self._coverage_sid == self.sid and coverage == self._coverage_data
                and (not coverage or not coverage.get('excluded_tasks')
                     or (task is not None and self._coverage_approved_sid == self.sid and self._coverage_approved_task == task)))

    async def approve_operation(self, operation_id, revision, *, authorize, input_type="typed", wait=10):
        """Send a user approval only after the host authenticates and displays the terms."""
        preview = self.pending_operation()
        if (preview is None or (operation_id, revision) != (preview["operation_id"], preview["revision"])
                or not callable(authorize) or input_type not in ("typed", "tap", "voice")):
            raise ValueError("Operation preview or approval is invalid")
        if await asyncio.to_thread(authorize, copy.deepcopy(preview)) is not True:
            raise ValueError("Operation was not approved")
        approval = {"operation_id": operation_id, "revision": revision, "approver": "user",
                    "approved_at": int(time.time()), "input_type": input_type}
        return await self._send("The user approved the operation.", wait=wait, message_id=None,
                                kind=("agent", None, None, approval), operation_preview=preview)

    async def retry_operation(self):
        """Retry the same uncertain signed-out approval message, never a new approval."""
        kind = self.uncertain_send_kind
        if not kind or len(kind) != 4:
            raise ValueError("No uncertain operation approval")
        return await self._send(None, wait=0, message_id=None, kind=kind, retry=True)

    async def send(self, text, *, wait=10, message_id=None):
        """Send agent-authored text."""
        return await self._send(text, wait=wait, message_id=message_id, kind=("agent", None, None))

    async def retry_message(self):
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
        if self._uncertain_identity is None or self._account_tokens is not None or self._uncertain_identity[-1]:
            raise ValueError("Only signed-out messages can be retried this way")
        identity = (self.client_id, self.issuer, self.user_id, self._account_key, self._account_tokens is not None)
        if self._uncertain_identity != identity or self.endpoint != self.uncertain_endpoint:
            raise ProtocolError("Cannot retry after conversation identity or endpoint changed", status_code=400, code="retry_identity_changed")
        path = "/" + self.conversation_id + "/messages" if self.conversation_id else ""
        if path != self._uncertain_path:
            raise ProtocolError("Cannot retry after conversation path changed", status_code=400, code="retry_identity_changed")
        self._check_resume_owner()
        return {'id': self.uncertain_message_id, 'text': self.uncertain_text,
                'destination': self.uncertain_endpoint.rstrip('/') + path if path else self.uncertain_endpoint,
                'cursor': self.uncertain_cursor, 'wait': self.uncertain_wait}

    def retryable_message(self):
        """Return a detached preview of an eligible uncertain signed-out message, if any."""
        if not self._active or self._lock.locked():
            return None
        try:
            return self._retryable_message()
        except (ValueError, ProtocolError, OutcomeUnknown, CloseOutcomeUnknown, HandoffOutcomeUnknown):
            return None

    async def send_user(self, text, *, wait=10, message_id=None):
        """Send the user's own unmodified words; callers must authenticate their source."""
        return await self._send(text, wait=wait, message_id=message_id, kind=("human", None, None))

    async def start_direct(self, parent_conversation_id, *, text=None, user_requested_event_id=None, wait=10, request_id=None):
        """Start a linked conversation, using only the user's own text when provided."""
        if not isinstance(parent_conversation_id, str) or not _ID.fullmatch(parent_conversation_id):
            raise ValueError("Invalid parent conversation ID")
        if user_requested_event_id is not None and (not isinstance(user_requested_event_id, str) or not _ID.fullmatch(user_requested_event_id)):
            raise ValueError("Invalid user requested event ID")
        if text is None and user_requested_event_id is None:
            raise ValueError("An opening message or user requested event is required")
        return await self._send(text, wait=wait, message_id=request_id,
                                kind=("human", parent_conversation_id, user_requested_event_id))

    async def _send(self, text, *, wait, message_id, kind, retry=False, operation_preview=None):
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
                text, wait, message_id = self.uncertain_text, self.uncertain_wait, self.uncertain_message_id
            self._commit_events()
            if not isinstance(wait, int) or isinstance(wait, bool) or not 0 <= wait <= 10:
                raise ValueError("wait must be between 0 and 10 seconds")
            if not (text is None and kind[1] and kind[2]) and (not isinstance(text, str) or not text):
                raise ValueError("Message text is required")
            if kind[1] and self.conversation_id:
                raise ValueError("Direct conversation must be started on a new instance")
            if self.uncertain_message_id and (message_id != self.uncertain_message_id or text != self.uncertain_text or wait != self.uncertain_wait or kind != self.uncertain_send_kind):
                raise OutcomeUnknown(self.uncertain_message_id)
            if self.uncertain_message_id and (self._uncertain_identity != identity or self.endpoint != self.uncertain_endpoint):
                raise ProtocolError("Cannot retry after conversation identity or endpoint changed", status_code=400, code="retry_identity_changed")
            message_id = message_id or secrets.token_urlsafe(24)
            if not isinstance(message_id, str) or not _ID.fullmatch(message_id):
                raise ValueError("Invalid message ID")
            if kind[1]:
                self._direct_mode = True
                self._sync_session_extensions()
            was_uncertain = bool(self.uncertain_message_id)
            request_cursor = self.uncertain_cursor if was_uncertain else self.cursor
            latest_cursor = self.cursor
            body = {"id": message_id}
            if text is not None:
                message = {"author": {"type": kind[0]}, "text": text}
                if request_cursor and kind[0] == "agent":
                    message["as_of_cursor"] = request_cursor
                body["message"] = message
            if len(kind) == 4:
                if not self._operations_supported():
                    raise ValueError("Operations are unavailable in this conversation mode")
                if retry and (kind[3]["operation_id"], kind[3]["revision"]) in self._completed_operations:
                    raise ValueError("Approval was declined; reconcile the outcome")
                if not retry:
                    if ((kind[3]["operation_id"], kind[3]["revision"]) in self._submitted_operations
                            or not self._operation_page_ready or not self._operation_delivered or self._read_only or operation_preview != self._operation or self._operation_binding != self._operation_owner()
                            or datetime.fromisoformat(operation_preview["expires_at"].replace("Z", "+00:00")) <= datetime.now(timezone.utc)):
                        raise ValueError("Operation changed or expired")
                    self._approval_expiry = datetime.fromisoformat(operation_preview["expires_at"].replace("Z", "+00:00"))
                message["extensions"] = {"operations": {"approval": copy.deepcopy(kind[3])}}
            if kind[1]:
                body["parent_conversation_id"] = kind[1]
                if kind[2]:
                    body["user_requested_event_id"] = kind[2]
            params = {"wait": wait}
            if request_cursor:
                params["cursor"] = request_cursor
            path = "/" + self.conversation_id + "/messages" if self.conversation_id else ""
            if was_uncertain and path != self._uncertain_path:
                raise ProtocolError("Cannot retry after conversation path changed", status_code=400, code="retry_identity_changed")
            approval_context = self._approval_context if retry and len(kind) == 4 else self._operation_context
            await self._ensure_coverage(approval_context[1] if len(kind) == 4 and approval_context else (None if len(kind) == 4 else text))
            if len(kind) == 4 and not self._operation_coverage_current(approval_context):
                raise ValueError("Operation task coverage changed")
            previous_task_context = self._task_context
            if len(kind) == 4 and not retry:
                self._approval_context = approval_context
            elif len(kind) != 4 and self._operations_supported():
                self._task_context = (self.sid, text, copy.deepcopy(self._coverage_data))
            if len(kind) == 4 and not retry and self._operation_binding != self._operation_owner():
                raise ValueError("Operation session changed")
            try:
                response = await self._request("POST", path, params=params, body=body,
                                               pinned_endpoint=self.uncertain_endpoint if was_uncertain else None, task=text, recover=len(kind) != 4)
            except BaseException as exc:
                if isinstance(exc, (RetryLater, _ApprovalExpired)):
                    self._task_context = previous_task_context
                    raise
                if isinstance(exc, ProtocolError) and (exc.status_code, exc.code) in _POST_REJECTIONS:
                    self._task_context = previous_task_context
                    if exc.code in ("conversation_closed", "direct_conversation_open", "request_id_conflict"):
                        self.uncertain_message_id = self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
                        self.uncertain_endpoint = None
                        self._uncertain_path = None
                        self._uncertain_identity = None
                        self.uncertain_send_kind = None
                    raise
                if len(kind) == 4:
                    self._uncertain_operations.add((kind[3]["operation_id"], kind[3]["revision"]))
                self.uncertain_message_id, self.uncertain_text = message_id, text
                self.uncertain_cursor, self.uncertain_wait = request_cursor, wait
                self.uncertain_endpoint = self.endpoint
                self._uncertain_path = path
                self._uncertain_identity = identity
                self.uncertain_send_kind = kind
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise OutcomeUnknown(message_id) from exc
            self.uncertain_message_id = self.uncertain_text = self.uncertain_cursor = self.uncertain_wait = None
            self.uncertain_endpoint = None
            self._uncertain_path = None
            self._uncertain_identity = None
            self.uncertain_send_kind = None
            if len(kind) == 4:
                self._submitted_operations.add((kind[3]["operation_id"], kind[3]["revision"]))
            if (len(kind) == 4 and self._operation and
                    (self._operation["operation_id"], self._operation["revision"]) ==
                    (kind[3]["operation_id"], kind[3]["revision"])):
                self._operation = self._operation_binding = None
            old_owner = self._operation_owner()
            self.conversation_id = response.conversation_id
            if self._operation_binding == old_owner:
                self._operation_binding = self._operation_owner()
            if not was_uncertain or latest_cursor == request_cursor:
                self.cursor = getattr(response, "cursor", None) or self.cursor
            if self._pending_events is not None:
                self._pending_events = (self.cursor, self._pending_events[1])
            return response

    async def request_handoff(self, *, request_id=None):
        """Ask the company for a person; acceptance is not confirmation they joined."""
        return await self._handoff("request", request_id)

    async def cancel_handoff(self, *, request_id=None):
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
                if isinstance(exc, RetryLater):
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

    async def close(self, *, request_id=None):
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
                if isinstance(exc, RetryLater):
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

    async def read_events(self, *, wait=10, allow_cursor_replay=True):
        async with self._lock:
            if self._read_only and allow_cursor_replay:
                raise ValueError("Read-only checkpoint requires a strict cursor read")
            self._commit_events()
            if not isinstance(wait, int) or isinstance(wait, bool) or not 0 <= wait <= 10 or not isinstance(allow_cursor_replay, bool):
                raise ValueError("wait must be between 0 and 10 seconds")
            if self.conversation_id is None:
                raise ValueError("Start the conversation before reading events")
            params = {"wait": wait}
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

    async def read_pages(self, *, max_reads=20, wait=10):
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
