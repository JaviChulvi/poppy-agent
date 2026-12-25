"""Single-user Hermes host for signed-out Poppy conversations."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
import re
import secrets
import shlex
import stat
import sys
import tempfile
import threading
import time
import unicodedata
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_private_key,
)

from poppy_agent import DiscoveryError, validate_domain
from poppy_agent.catalog import search_catalog
from poppy_agent.conversation import (
    CloseOutcomeUnknown,
    HandoffOutcomeUnknown,
    OutcomeUnknown,
    ProtocolError,
    RetryLater,
    SignedOutConversation,
    Signer,
    UnsupportedConversation,
)
from poppy_agent.identity import PairwiseUserStore, read_private_key_bytes
from poppy_agent.oauth import (
    is_valid_scope,
    normalize_scope_hints,
    sign_in_capabilities,
)

__all__ = [
    "Host",
    "HostClosedError",
    "ask",
    "catalog",
    "close_host",
    "converse",
    "identity_configured",
    "identity_error",
    "local_operation_review",
    "local_review",
    "operation_review_json",
]


class HostClosedError(RuntimeError):
    """Raised when a _LoopHost has been closed."""


_ERROR_CODE_RE = re.compile(r"[a-z0-9_]{1,64}")
_IDENTITY_VARIABLES = ("POPPY_CLIENT_ID", "POPPY_KEY_PATH", "POPPY_KEY_ID", "POPPY_USER_ID")
_CONFIG_VARS = ("POPPY_SINGLE_USER", "POPPY_STATE_DIR", "POPPY_CLIENT_ID", "POPPY_KEY_PATH",
    "POPPY_KEY_ID", "POPPY_USER_ID", "POPPY_SEARCH_URL", "POPPY_UCP_PROFILE_URL",
    "POPPY_UCP_ASK_PROFILE_URL", "POPPY_HANDOFF_DOMAINS", "POPPY_CONVERSATION_DESTINATIONS",
    "POPPY_API_DESTINATIONS", "POPPY_AUTH_DESTINATIONS", "POPPY_ASK_DESTINATIONS",
    "POPPY_CATALOG_DESTINATIONS", "POPPY_FEEDBACK_DESTINATIONS", "POPPY_LOCAL_COVERAGE_REVIEW",
    "POPPY_TRUSTED_OPERATOR_TERMINAL", "POPPY_READ_ONLY_PAGES", "POPPY_MCP_READ_ONLY")
_CONFIG_SNAPSHOT: ContextVar[dict[str, str | None] | None] = ContextVar("_poppy_config_snapshot", default=None)
_MULTIPLEX_SNAPSHOT: ContextVar[bool | None] = ContextVar("_poppy_multiplex_snapshot", default=None)
_SCOPE_SNAPSHOT: ContextVar[tuple[Any, ...] | None] = ContextVar("_poppy_scope_snapshot", default=None)
_SCOPE_ACTIVE: ContextVar[bool] = ContextVar("_poppy_scope_active", default=False)
_RETIRING_LOCK = threading.Lock()
_RETIRING_HOSTS: set[Any] = set()


def _display_text(value: Any, *, limit: int = 300) -> str:
    """Escape control and line-separator characters for safe terminal display."""
    text = str(value)
    rendered = "".join(f"\\u{ord(ch):04x}"
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp") else ch
        for ch in text[:limit])
    return rendered + ("..." if len(text) > limit else "")


def _sanitize_error_code(code: Any, *, default: str) -> str:
    return code if isinstance(code, str) and _ERROR_CODE_RE.fullmatch(code) else default


def _valid_api_index(api_index: Any) -> bool:
    return not isinstance(api_index, bool) and isinstance(api_index, int) and 0 <= api_index < 20


def _mcp_endpoint(company: Any, api_index: int) -> str:
    apis = [a for a in company.document.get("apis", []) if isinstance(a, dict) and a.get("type") == "mcp"]
    if api_index >= len(apis) or not isinstance(apis[api_index].get("url"), str):
        raise ValueError("MCP API not advertised")
    return apis[api_index]["url"]


async def _fetch_task_coverage(session: Any) -> tuple[Any, str]:
    try:
        coverage = await session.task_coverage()
        return coverage, ("available" if coverage is not None else "not_advertised")
    except ProtocolError as exc:
        if exc.code != "coverage_unavailable":
            raise
        return None, "unavailable"


def _rollback_cursor(conversation: Any, previous_cursor: Any) -> None:
    conversation.cursor = previous_cursor
    if hasattr(conversation, "discard_pending_events"):
        conversation.discard_pending_events()


def _hermes_runtime_present() -> bool:
    """True when running inside a Hermes installation (never fall back to ambient os.environ on broken secret_scope)."""
    if "hermes_cli" in sys.modules or "agent" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("hermes_cli") is not None
    except (ImportError, ValueError):
        return False


def _get_config(name: str, default: str | None = None) -> str | None:
    snap = _CONFIG_SNAPSHOT.get()
    if snap is not None:
        val = snap.get(name)
        return val if val is not None else default
    try:
        from agent import secret_scope
        get_secret = secret_scope.get_secret
    except ModuleNotFoundError as exc:
        if exc.name in ("agent", "agent.secret_scope") and not _hermes_runtime_present():
            val = os.environ.get(name)
            return val if val is not None else default
        return default
    except (ImportError, AttributeError):
        return default
    unscoped = getattr(secret_scope, "UnscopedSecretError", None)
    try:
        val = get_secret(name)
    except Exception as exc:
        if isinstance(unscoped, type) and issubclass(unscoped, BaseException) and isinstance(exc, unscoped):
            return default
        raise
    return val if val is not None else default


def _is_multiplexed() -> bool:
    """True when Hermes is serving a routed/multiplexed profile or multiplex status cannot be established."""
    snap = _MULTIPLEX_SNAPSHOT.get()
    if snap is not None:
        return snap
    try:
        from agent import secret_scope
    except ModuleNotFoundError as exc:
        if exc.name in ("agent", "agent.secret_scope") and not _hermes_runtime_present():
            return False
        return True
    except Exception:
        return True
    checked = False
    for attr in ("serves_routed_profile", "is_multiplex_active"):
        fn = getattr(secret_scope, attr, None)
        if callable(fn):
            checked = True
            try:
                res = fn()
            except Exception:
                return True
            if not isinstance(res, bool) or res:
                return True
    return not checked


def _hermes_home() -> str | None:
    try:
        import hermes_constants
        get_home = getattr(hermes_constants, "get_hermes_home", None)
        if callable(get_home):
            home = get_home()
            return str(home) if home is not None else None
    except Exception:
        return None
    return None


def _build_scope_key(snapshot: dict[str, str | None], multiplexed: bool, hermes_home: str | None,
    profile_name: str | None = None) -> tuple[Any, ...] | None:
    """Construct a consistent ownership key from a single captured config/multiplex/profile snapshot.

    Returns None when multiplexed mode cannot establish any profile identity (fail-closed for held sessions).
    """
    profile = profile_name if isinstance(profile_name, str) and profile_name else None
    state_dir = snapshot.get("POPPY_STATE_DIR")
    if multiplexed and hermes_home is None and profile is None and not state_dir:
        return None
    return (hermes_home, profile, multiplexed, state_dir, snapshot.get("POPPY_CLIENT_ID"),
        snapshot.get("POPPY_KEY_ID"), snapshot.get("POPPY_USER_ID"))


def _current_scope_key(*, profile_name: str | None = None) -> tuple[Any, ...] | None:
    """Return the active snapshot's scope key, or compute one consistently for direct callers."""
    if _SCOPE_ACTIVE.get():
        return _SCOPE_SNAPSHOT.get()
    snapshot = {name: _get_config(name) for name in ("POPPY_STATE_DIR", "POPPY_CLIENT_ID", "POPPY_KEY_ID", "POPPY_USER_ID")}
    return _build_scope_key(snapshot, _is_multiplexed(), _hermes_home(), profile_name)


def _scope_matches(owner: Any, current: Any) -> bool:
    return owner is not None and current is not None and owner == current


def _remote_policy_key(destinations_env: str) -> tuple[str | None, str | None]:
    """Capture signing key path and destination allowlist for remote-action validation."""
    return (_get_config("POPPY_KEY_PATH"), _get_config(destinations_env))


def _state_dir_path() -> Path:
    configured = _get_config("POPPY_STATE_DIR")
    if configured:
        return Path(configured)
    if _is_multiplexed():
        raise ValueError("POPPY_STATE_DIR is required in multi-profile mode")
    return Path.home() / ".local/state/poppy-agent"


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _domain_policy_lookup(bindings, domain):
    if not isinstance(bindings, dict) or not isinstance(domain, str):
        return None
    target = domain.lower().rstrip(".")
    if not target:
        return None
    matched = False
    found = None
    for key, value in bindings.items():
        if not isinstance(key, str):
            return None
        if key.lower().rstrip(".") == target:
            if matched:
                return None
            matched = True
            found = value
    return found


def _load_domain_policy(env_name: str, domain: str, *,
    validate_map: Callable[[dict[str, Any]], bool] | None = None) -> Any:
    try:
        bindings = json.loads(_get_config(env_name, "{}") or "{}", object_pairs_hook=_no_duplicate_keys)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(bindings, dict):
        return None
    if validate_map is not None and not validate_map(bindings):
        return None
    return _domain_policy_lookup(bindings, domain)


def _destination_authorizer(domain: str, destinations_env: str) -> Callable[[str], bool] | None:
    allowed_hosts: set[str] = set()
    target_domain = domain.lower().rstrip(".")
    for entry in (_get_config(destinations_env) or "").split(","):
        company, separator, destination = entry.strip().lower().partition("=")
        if separator and company.rstrip(".") == target_domain and destination:
            allowed_hosts.add(destination.rstrip("."))
    if not allowed_hosts:
        return None

    def authorize_destination(url: str) -> bool:
        return (urlsplit(url).hostname or "").lower().rstrip(".") in allowed_hosts

    return authorize_destination


def _normalize_scope_hints(raw: Any, *, limit: int = 20, max_scope_length: int | None = 200) -> tuple[dict[str, dict[str, Any]] | None, bool]:
    if not isinstance(raw, dict):
        return None, False
    hints, incomplete = normalize_scope_hints(raw, max_scopes=limit, max_scope_length=max_scope_length)
    return ({k: dict(v) for k, v in hints.items()} if hints is not None else None), incomplete


def _scope_metadata_for(company: Any, scopes: Iterable[str]) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    doc = getattr(company, "document", None)
    auth = doc.get("auth", {}) if isinstance(doc, dict) else {}
    raw_descriptions = auth.get("scopes", {}) if isinstance(auth, dict) else {}
    raw_hints = auth.get("scope_hints", {}) if isinstance(auth, dict) else {}
    descriptions_map = raw_descriptions if isinstance(raw_descriptions, dict) else {}
    hints_map = raw_hints if isinstance(raw_hints, dict) else {}
    scope_list = list(scopes)
    descriptions = {part: descriptions_map[part] for part in scope_list
        if isinstance(descriptions_map.get(part), str)}
    selected_hints = {part: hints_map[part] for part in scope_list if part in hints_map}
    normalized_hints, _ = _normalize_scope_hints(selected_hints, limit=len(selected_hints) or 1, max_scope_length=None)
    return descriptions, normalized_hints or {}


def _sign_in_capabilities(result: Any) -> dict[str, Any]:
    """Report public grants without returning issuer metadata or account state."""
    caps = sign_in_capabilities(result)
    return {"scope_descriptions": caps["scope_descriptions"],
        "scope_descriptions_incomplete": caps["scope_descriptions_incomplete"], "scope_hints": caps["scope_hints"],
        "scope_hints_incomplete": caps["scope_hints_incomplete"],
        "issuer_scopes_supported": caps["issuer_scopes_supported"],
        "issuer_scopes_incomplete": caps["issuer_scopes_incomplete"],
        "resource_scopes_supported": caps["resource_scopes_supported"],
        "resource_scopes_incomplete": caps["resource_scopes_incomplete"],
        "sign_in_disabled": caps["sign_in_disabled"], "issuer_metadata_verified": caps["issuer_metadata_verified"],
        "direct": {**caps["direct"], "hermes_operator_flow_implemented": True},
        "device": {**caps["device"], "hermes_operator_flow_implemented": True}, "poppy_1x": caps["poppy_1x"],
        "account_authorization": "not_checked"}


def _hosted_identity():
    from poppy_agent.identity import HostedIdentityClient
    root = _state_dir_path()
    return HostedIdentityClient(None, root / "hosted-identity.json")


def _hosted_active_status() -> dict[str, Any] | None:
    from poppy_agent.identity import IdentityError
    try:
        status = _hosted_identity().status()
        if status.get("status") == "active" and not status.get("pending"):
            return dict(status)
    except (OSError, ValueError, IdentityError):
        return None
    return None


def _identity_ids():
    if any(_get_config(name) for name in _IDENTITY_VARIABLES):
        user, client = _get_config("POPPY_USER_ID"), _get_config("POPPY_CLIENT_ID")
    else:
        from poppy_agent.identity import IdentityError
        try:
            status = _hosted_identity().status()
        except (IdentityError, OSError) as exc:
            raise ValueError("Identity not configured") from exc
        user, client = status.get("user_id"), status.get("client_id")
    if not all(isinstance(value, str) and value for value in (user, client)):
        raise ValueError("Identity not configured")
    return user, client


def identity_configured() -> bool:
    if _get_config("POPPY_SINGLE_USER") != "1":
        return False
    if _is_multiplexed() and not _get_config("POPPY_STATE_DIR"):
        return False
    if any(_get_config(name) for name in _IDENTITY_VARIABLES):
        return all(_get_config(name) for name in _IDENTITY_VARIABLES)
    return _hosted_active_status() is not None


def _ask_profile():
    profile = _get_config("POPPY_UCP_ASK_PROFILE_URL") or _get_config("POPPY_UCP_PROFILE_URL")
    if profile or any(_get_config(name) for name in _IDENTITY_VARIABLES):
        return profile
    if _get_config("POPPY_SINGLE_USER") != "1" or (_is_multiplexed() and not _get_config("POPPY_STATE_DIR")):
        return None
    status = _hosted_active_status()
    return status.get("ask_url") if status is not None else None


def identity_error(*, catalog: bool = False) -> dict[str, Any]:
    missing = [] if identity_configured() else [name for name in _IDENTITY_VARIABLES if not _get_config(name)]
    if _get_config("POPPY_SINGLE_USER") != "1":
        missing.insert(0, "POPPY_SINGLE_USER=1")
    if _is_multiplexed() and not _get_config("POPPY_STATE_DIR"):
        missing.append("POPPY_STATE_DIR")
    if catalog and not _get_config("POPPY_UCP_PROFILE_URL"):
        missing.append("POPPY_UCP_PROFILE_URL")
    return {"success": False, "error": "identity_not_configured", "missing_configuration": missing,
            "message": "Ask the operator to configure the identity in the Hermes process running the Poppy tools only if it serves one user. A hosted identity or all listed bring-your-own values can be used. Do not enable single-user mode on a multi-user gateway. A chat client's shell environment may not reach the gateway. Do not provide invitations or private keys in chat."}


def _handoff_authorized(conversation) -> bool:
    host = getattr(conversation, "company_host", None)
    if not isinstance(host, str):
        return False
    try:
        target = validate_domain(host)
        allowed = [validate_domain(value.strip()) for value in (_get_config("POPPY_HANDOFF_DOMAINS") or "").split(",")]
    except ValueError:
        return False
    return target in allowed


def _review_details(conversation, pending):
    action, task = pending[:2]
    endpoint = getattr(conversation, "endpoint", None)
    company = getattr(getattr(conversation, "company", None), "organization", None)
    if not isinstance(endpoint, str) or not endpoint or not isinstance(company, dict):
        return None
    conversation_id = getattr(conversation, "conversation_id", None)
    if conversation_id is not None and not isinstance(conversation_id, str):
        return None
    destination = endpoint.rstrip("/") + "/" + conversation_id + "/messages" if conversation_id else endpoint
    details = {"company": copy.deepcopy(company), "operation": action, "task": task,
               "destination": destination, "conversation_id": conversation_id,
               "cursor": getattr(conversation, "cursor", None), "coverage": copy.deepcopy(pending[3])}
    if action == "retry_message":
        preview_method = getattr(conversation, "retryable_message", None)
        if not callable(preview_method):
            return None
        try:
            preview = preview_method()
        except Exception:
            return None
        if (not isinstance(preview, dict) or set(preview) != {"id", "text", "destination", "cursor", "wait"}
                or preview["destination"] != destination or not isinstance(preview["id"], str) or not preview["id"]
                or not isinstance(preview["text"], str) or not preview["text"]
                or type(preview["wait"]) is not int or not 0 <= preview["wait"] <= 10
                or (preview["cursor"] is not None and not isinstance(preview["cursor"], str))):
            return None
        details.update(task=preview["text"], message_id=preview["id"], request_cursor=preview["cursor"], wait=preview["wait"],
                       warning="The original delivery outcome is unknown. A retry may duplicate the request if the company does not deduplicate it.")
    return details


def _pairwise_user_id(path, user_id, issuer):
    """Keep a stable, random identifier for each local user and company."""
    return PairwiseUserStore(path).get_or_create(user_id, issuer)


def _private_state_dir():
    root = _state_dir_path()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("State directory is not private")
    return root


def _is_private_regular(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not (info.st_mode & 0o077)


def _ensure_private_file(path: Path, *, error_message: str, nonblock: bool = False) -> None:
    flags = os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | (getattr(os, "O_NONBLOCK", 0) if nonblock else 0)
    fd = os.open(path, flags, 0o600)
    try:
        if not _is_private_regular(os.fstat(fd)):
            raise ValueError(error_message)
    finally:
        os.close(fd)


def _fsync_dir(root: Path) -> None:
    directory = os.open(root, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _atomic_write_json(root: Path, path: Path, data: Any, *, prefix: str = ".tmp-") -> None:
    fd, temporary = tempfile.mkstemp(prefix=prefix, dir=root)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(data, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        _fsync_dir(root)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextlib.contextmanager
def _private_lock_fd(path: Path, *, error_message: str) -> Iterator[int]:
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if not _is_private_regular(os.fstat(fd)):
            raise ValueError(error_message)
        yield fd
    finally:
        os.close(fd)


def _identity(domain, *, destinations_env="POPPY_CONVERSATION_DESTINATIONS"):
    if not identity_configured():
        raise ValueError("Identity not configured")
    if any(_get_config(name) for name in _IDENTITY_VARIABLES):
        user_id, client_id = _identity_ids()
        key_path = _get_config("POPPY_KEY_PATH")
        key_id = _get_config("POPPY_KEY_ID")
        if not key_path or not key_id:
            raise ValueError("Identity not configured")
        loaded_key = load_pem_private_key(read_private_key_bytes(key_path), password=None)
        if not (isinstance(loaded_key, rsa.RSAPrivateKey)
            or (isinstance(loaded_key, ec.EllipticCurvePrivateKey) and isinstance(loaded_key.curve, ec.SECP256R1))):
            raise ValueError("Identity key must be P-256 or RSA")
        signer = Signer(loaded_key, key_id)
    else:
        hosted = _hosted_identity()
        user_id, client_id = _identity_ids()
        signer = hosted.signer()
    root = _private_state_dir()
    db = root / "pairwise.sqlite3"
    _ensure_private_file(db, error_message="State database is not private", nonblock=True)

    async def pairwise(issuer):
        return await asyncio.to_thread(_pairwise_user_id, db, user_id, issuer)

    return client_id, signer, pairwise, _destination_authorizer(domain, destinations_env)


def operation_review_json(payload: dict[str, Any]) -> str:
    """Keep untrusted review text inert in the local command's Markdown renderer."""
    if not isinstance(payload.get("review"), dict):
        return json.dumps(payload, ensure_ascii=True)
    encoded = json.dumps(payload["review"], ensure_ascii=False)

    def escape_string(match):
        chars = []
        token = match.group()
        for index, char in enumerate(token):
            if char == "_" and token[index - 1].isalnum() and token[index + 1].isalnum():
                chars.append(char)
            elif not char.isprintable():
                chars.append(json.dumps(char, ensure_ascii=True)[1:-1])
            elif char in "[]<>`*_!#~|&":
                chars.append(f"\\u{ord(char):04x}")
            else:
                chars.append(char)
        escaped = "".join(chars).replace("://", r"\u003a//")
        return re.sub(r"(?i)www\.", lambda found: found[0][:-1] + r"\u002e", escaped)

    encoded = re.sub(r'"(?:\\.|[^"\\])*"', escape_string, encoded)
    fields = [json.dumps(k) + ": " + json.dumps(v, ensure_ascii=True) for k, v in payload.items() if k != "review"]
    fields.append('"review": ' + encoded)
    return "{" + ", ".join(fields) + "}"


@dataclass
class _ConversationState:
    """Hermes-owned session metadata kept separate from SignedOutConversation."""
    conversation: Any
    scope_owner: Any = None
    remote_policy: Any = None
    session_owner: Any = None
    local_origin: Any = None
    operation_origin: Any = None
    coverage_task: Any = None
    direct_invitation: Any = None
    direct_parent_checkpoint: Any = None
    direct_reference: Any = None
    direct_settlement: Any = None
    direct_sync_required: bool = False
    local_coverage_review: Any = None
    local_review_consumed: bool = False
    needs_read: bool = True
    observed_direct_child: Any = None
    operation_review: Any = None
    output_pending: bool = False
    parent_closed: Any = None
    parent_has_more: bool = True
    parent_working: bool = True
    pending_authorization: Any = None
    pending_authorization_anchor: Any = None
    pending_coverage: Any = None


def _operation_ready(state):
    conversation = state.conversation
    return (state.parent_closed is False
            and state.parent_has_more is False
            and state.parent_working is False
            and state.needs_read is False
            and not any((
                state.direct_reference, state.direct_sync_required, state.observed_direct_child,
                state.output_pending, state.pending_coverage, state.pending_authorization,
                getattr(conversation, "uncertain_message_id", None),
                getattr(conversation, "uncertain_handoff", None),
                getattr(conversation, "uncertain_close_id", None),
            )))


def _fit_optional(payload, key, value, *, limit=16000):
    payload[key] = value
    if len(json.dumps(payload, ensure_ascii=True)) > limit:
        del payload[key]
        return False
    return True


def _valid_review_code(code, review):
    return (isinstance(code, str) and code.isascii() and isinstance(review.get("code"), str)
            and time.monotonic() < review.get("expires", 0)
            and secrets.compare_digest(code, review["code"]))


def _is_non_default_profile(profile_name: str | None) -> bool:
    return isinstance(profile_name, str) and bool(profile_name) and profile_name != "default"


class _LoopHost:
    """Own one background asyncio event loop with clean idempotent shutdown."""
    def __init__(self, *, profile_name: str | None = None, config_reader: Any = None,
        multi_profile_check: Any = None):
        self.profile_name = profile_name if isinstance(profile_name, str) and profile_name else None
        self._config_reader = config_reader
        self._multi_profile_check = multi_profile_check
        self.sessions: dict[str, Any] = {}
        self.loop = asyncio.new_event_loop()
        self._close_lock = threading.Lock()
        self._closing = False
        self._served_done = False
        self._futures: set[Any] = set()
        started = threading.Event()
        self.loop.call_soon(started.set)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        started.wait()

    _call: Callable[..., Any]

    def call(self, action: str, **params: Any) -> dict[str, Any]:
        return self._run(self._call(action, **params))

    def _scope_key(self) -> tuple[Any, ...] | None:
        return _current_scope_key(profile_name=getattr(self, "profile_name", None))

    def _serve(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            with self._close_lock:
                self._closing = True
                unresolved = [future for future in self._futures if not future.done()]
            for future in unresolved:
                future.cancel()
            pending = [task for task in asyncio.all_tasks(self.loop) if not task.done()]
            for task in pending:
                task.cancel()
            if pending or unresolved:
                try:
                    self.loop.run_until_complete(asyncio.wait(pending, timeout=0.05) if pending else asyncio.sleep(0))
                except Exception:
                    pass
            try:
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                self.loop.run_until_complete(self.loop.shutdown_default_executor())
            except Exception:
                pass
            asyncio.set_event_loop(None)
            with self._close_lock:
                self.loop.close()
            with _RETIRING_LOCK:
                self._served_done = True
                _RETIRING_HOSTS.discard(self)

    async def _close_session_entry(self, entry):
        if hasattr(entry, "__aexit__"):
            await entry.__aexit__(None, None, None)

    async def _close_sessions(self):
        sessions = getattr(self, "sessions", None)
        if not sessions:
            return
        entries = list(sessions.values())
        sessions.clear()
        for entry in entries:
            try:
                await self._close_session_entry(entry)
            except Exception:
                pass

    def _run(self, coro):
        try:
            reader = self._config_reader if callable(self._config_reader) else _get_config
            snapshot = {name: reader(name) for name in _CONFIG_VARS}
            multiplexed = (_is_multiplexed() or _is_non_default_profile(self.profile_name)
                or (bool(self._multi_profile_check()) if callable(self._multi_profile_check) else False))
            hermes_home = _hermes_home()
            scope_key = _build_scope_key(snapshot, multiplexed, hermes_home, self.profile_name)
        except BaseException:
            coro.close()
            raise

        async def _with_config():
            tok_cfg = _CONFIG_SNAPSHOT.set(snapshot)
            tok_mux = _MULTIPLEX_SNAPSHOT.set(multiplexed)
            tok_scope = _SCOPE_SNAPSHOT.set(scope_key)
            tok_active = _SCOPE_ACTIVE.set(True)
            try:
                return await coro
            finally:
                _SCOPE_ACTIVE.reset(tok_active)
                _SCOPE_SNAPSHOT.reset(tok_scope)
                _MULTIPLEX_SNAPSHOT.reset(tok_mux)
                _CONFIG_SNAPSHOT.reset(tok_cfg)

        wrapped = _with_config()
        with self._close_lock:
            if self._closing or self.loop.is_closed():
                wrapped.close()
                coro.close()
                raise HostClosedError("Host is closed")
            try:
                future = asyncio.run_coroutine_threadsafe(wrapped, self.loop)
            except Exception:
                wrapped.close()
                coro.close()
                raise
            self._futures.add(future)
        try:
            return future.result()
        finally:
            with self._close_lock:
                self._futures.discard(future)

    def close(self, *, timeout=5.0) -> bool:
        with self._close_lock:
            if self.loop.is_closed():
                self._closing = True
                return True
            already_closing = self._closing
            self._closing = True
            if not already_closing and self.loop.is_running():
                def start_shutdown():
                    async def drain():
                        deadline = (time.monotonic() + timeout) if timeout is not None else None
                        current = asyncio.current_task()
                        tasks = [task for task in asyncio.all_tasks(self.loop) if task is not current]
                        for task in tasks:
                            task.cancel()
                        if tasks:
                            remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
                            _, pending = await asyncio.wait(tasks, timeout=remaining)
                            for task in pending:
                                task.cancel()
                            if pending:
                                await asyncio.wait(pending, timeout=0.05)
                        close_task = self.loop.create_task(self._close_sessions())
                        remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
                        _, pending_close = await asyncio.wait({close_task}, timeout=remaining)
                        for task in pending_close:
                            task.cancel()
                        if pending_close:
                            await asyncio.wait(pending_close, timeout=0.05)
                        await asyncio.sleep(0)
                        self.loop.stop()
                    self.loop.create_task(drain())
                try:
                    self.loop.call_soon_threadsafe(start_shutdown)
                except RuntimeError:
                    pass
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=timeout)
        if self.thread is not threading.current_thread() and not already_closing:
            with self._close_lock:
                if not self.loop.is_closed():
                    for future in list(self._futures):
                        if not future.done():
                            future.cancel()
        still_alive = False
        if self.thread is not threading.current_thread():
            with _RETIRING_LOCK:
                still_alive = not self._served_done
                if still_alive:
                    _RETIRING_HOSTS.add(self)
        return not still_alive


class Host(_LoopHost):
    """Own live sessions on one loop; opaque handles expire when Hermes restarts."""
    def __init__(self, *, authorize_coverage=None, profile_name: str | None = None, config_reader: Any = None,
        multi_profile_check: Any = None):
        super().__init__(profile_name=profile_name, config_reader=config_reader,
            multi_profile_check=multi_profile_check)
        self.authorize_coverage = authorize_coverage
        self.session_locks: dict[str, asyncio.Lock] = {}
        self.starting: set[Any] = set()
        self.catalog_tasks: set[Any] = set()
        self.ask_sessions: dict[Any, Any] = {}
        self.ask_tasks: set[Any] = set()
        self.ask_busy: set[Any] = set()

    async def _close_session_entry(self, entry):
        target = entry.conversation if isinstance(entry, _ConversationState) else entry
        await super()._close_session_entry(target)

    async def _close_sessions(self):
        self.session_locks.clear()
        self.ask_sessions.clear()
        await super()._close_sessions()

    @contextlib.asynccontextmanager
    async def _session_lock(self, session: str) -> AsyncIterator[None]:
        lock = self.session_locks.setdefault(session, asyncio.Lock())
        try:
            async with lock:
                yield
        finally:
            if session not in self.sessions and self.session_locks.get(session) is lock:
                del self.session_locks[session]

    @staticmethod
    def _issue_review_challenge(review: dict[str, Any], *, review_body: dict[str, Any], message: str,
        command_prefix: str, session: str, too_large_error: str,
        reset_armed: bool = False) -> tuple[dict[str, Any], bool]:
        challenge = secrets.token_urlsafe(12)
        payload: dict[str, Any] = {"success": True, "review": review_body, "confirmation_code": challenge,
            "message": message, "confirm_command": f"{command_prefix} {session} {challenge}"}
        if len(operation_review_json(payload).encode("utf-8")) > 16000:
            return {"success": False, "error": too_large_error}, False
        review.update(code=challenge, expires=time.monotonic() + 300)
        if reset_armed:
            review["armed"] = False
        return payload, True

    def catalog(self, domain, query):
        return self._run(self._catalog(domain, query))

    def ask(self, domain, question, *, followup, origin):
        return self._run(self._ask(domain, question, followup=followup, origin=origin))

    def review(self, session, code, *, origin):
        return self._run(self._review(session, code, origin))

    async def _review(self, session, code, origin):
        if (_get_config("POPPY_LOCAL_COVERAGE_REVIEW") != "1" or not identity_configured()
                or origin is None or not isinstance(session, str)):
            return {"success": False, "error": "local_review_unavailable"}
        async with self._session_lock(session):
            state = self.sessions.get(session)
            if state is None or not _scope_matches(state.scope_owner, self._scope_key()):
                return {"success": False, "error": "local_review_unavailable"}
            conversation = state.conversation
            review = state.local_coverage_review
            pending = state.pending_coverage
            if not isinstance(review, dict) or review.get("origin") != origin:
                return {"success": False, "error": "local_review_unavailable"}
            if state.remote_policy != _remote_policy_key("POPPY_CONVERSATION_DESTINATIONS"):
                state.local_coverage_review = None
                return {"success": False, "error": "session_policy_changed",
                        "message": "Conversation configuration changed; discard this session and start a new one."}
            if (pending is not review.get("pending") or not pending or conversation.sid != pending[2]
                    or conversation.coverage != pending[3] or getattr(conversation, "uncertain_handoff", None)
                    or (pending[0] != "retry_message" and getattr(conversation, "uncertain_message_id", None))
                    or _review_details(conversation, pending) != review.get("details")):
                state.local_coverage_review = None
                return {"success": False, "error": "coverage_review_stale"}
            if code is None:
                payload, ok = self._issue_review_challenge(review, review_body=review["details"],
                    message="If an exclusion applies, stop and use its alternative. Confirmation does not send the request.",
                    command_prefix="/poppy-review", session=session, too_large_error="coverage_review_too_large",
                    reset_armed=True)
                if not ok:
                    state.local_coverage_review = None
                return payload
            valid = _valid_review_code(code, review)
            review.pop("code", None)
            if not valid:
                review["armed"] = False
                return {"success": False, "error": "invalid_or_expired_review_code"}
            review["armed"] = True
            return {"success": True, "message": "Review confirmed for one execute in this local session; no request was sent."}

    def operation_review(self, session, code, *, origin):
        return self._run(self._operation_review(session, code, origin))

    async def _operation_review(self, session, code, origin):
        if not identity_configured() or origin is None or not isinstance(session, str):
            return {"success": False, "error": "local_review_unavailable"}
        async with self._session_lock(session):
            state = self.sessions.get(session)
            if state is None or not _scope_matches(state.scope_owner, self._scope_key()):
                return {"success": False, "error": "local_review_unavailable"}
            conversation = state.conversation
            review = state.operation_review
            if not isinstance(review, dict) or review["origin"] != origin:
                return {"success": False, "error": "local_review_unavailable"}
            if state.remote_policy != _remote_policy_key("POPPY_CONVERSATION_DESTINATIONS"):
                state.operation_review = None
                return {"success": False, "error": "session_policy_changed",
                        "message": "Conversation configuration changed; discard this session and start a new one."}
            snapshot = review["snapshot"]
            if (state.operation_origin != origin
                    or conversation.sid != review["sid"]
                    or conversation.cursor != review["cursor"]
                    or conversation.conversation_id != review["conversation_id"]
                    or conversation.company_host != review["company_domain"]
                    or not _operation_ready(state)
                    or conversation.pending_operation() != snapshot):
                state.operation_review = None
                return {"success": False, "error": "operation_review_stale"}
            if code is None:
                message = "Review the exact company and terms. Confirm only if you approve this operation; confirmation sends your approval."
                if "coverage" in snapshot:
                    message += " Compare the proposed terms with the original task and listed exclusions. Confirm only if the operation is covered."
                payload, ok = self._issue_review_challenge(review,
                    review_body={"company_domain": review["company_domain"], "proposal": snapshot},
                    message=message, command_prefix="/poppy-operation", session=session,
                    too_large_error="operation_review_too_large")
                if not ok:
                    state.operation_review = None
                return payload
            valid = _valid_review_code(code, review)
            state.operation_review = None
            if not valid:
                return {"success": False, "error": "invalid_or_expired_review_code"}
            if "coverage" in snapshot:
                if self.authorize_coverage is None:
                    covered = (_get_config("POPPY_LOCAL_COVERAGE_REVIEW") == "1"
                               and state.local_origin == origin)
                else:
                    # Evaluate the actual proposal, which can differ from the requested task.
                    proposal = json.dumps({k: v for k, v in snapshot.items() if k != "coverage"}, ensure_ascii=False)
                    try:
                        covered = await asyncio.to_thread(self.authorize_coverage, proposal, copy.deepcopy(snapshot["coverage"]))
                    except Exception:
                        covered = False
                if covered is not True:
                    return {"success": False, "error": "coverage_not_authorized"}
            cursor = conversation.cursor
            try:
                await conversation.approve_operation(snapshot["operation_id"], snapshot["revision"],
                    authorize=lambda actual: actual == snapshot, input_type="typed")
            except OutcomeUnknown:
                return {"success": False, "error": "operation_outcome_unknown",
                        "message": "The approval outcome is unknown. Do not retry automatically."}
            except Exception:
                return {"success": False, "error": "operation_approval_failed",
                        "message": "The approval was not confirmed. Read the conversation before taking further action."}
            # Replay response events through the normal conversation read path.
            _rollback_cursor(conversation, cursor)
            state.needs_read = True
            return {"success": True, "message": "Approval sent. Read the conversation for the company outcome; this does not prove the action was performed."}

    async def _ask(self, domain, question, *, followup, origin):
        from .continuation import _TTL
        profile_url = _ask_profile()
        if not identity_configured() or not profile_url:
            error = identity_error()
            if not profile_url:
                error["missing_configuration"].append("POPPY_UCP_ASK_PROFILE_URL or POPPY_UCP_PROFILE_URL")
            return error
        if followup and origin is None:
            return {"success": False, "error": "followup_unavailable", "message": "Follow-ups require a trusted local chat context; start a new question instead."}
        if len(self.ask_tasks) >= 4:
            return {"success": False, "error": "ask_busy"}
        task = asyncio.current_task()
        self.ask_tasks.add(task)
        key = None
        try:
            now = time.monotonic()
            self.ask_sessions = {k: value for k, value in self.ask_sessions.items() if value[0] > now}
            client_id, signer, pairwise, authorize = _identity(domain, destinations_env="POPPY_ASK_DESTINATIONS")
            public_key = signer.key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
            user_id, _ = _identity_ids()
            scope_key = self._scope_key()
            config = (scope_key, user_id, client_id, profile_url, _get_config("POPPY_ASK_DESTINATIONS"), getattr(signer, "key_id", None), hashlib.sha256(public_key).digest())
            key = (origin, domain.lower().rstrip("."), config) if origin is not None and scope_key is not None else None
            if key is not None and key in self.ask_busy:
                key = None
                return {"success": False, "error": "ask_busy"}
            if key is not None:
                self.ask_busy.add(key)
            previous = self.ask_sessions.pop(key, None)
            if followup and previous is None:
                return {"success": False, "error": "followup_unavailable", "message": "No active Ask conversation for this chat and business; start a new question."}
            if not followup and origin is not None and len(self.ask_sessions) + len(self.ask_busy) > 32:
                return {"success": False, "error": "session_limit"}
            from poppy_agent.ask import ask_business
            result = await asyncio.wait_for(
                ask_business(domain, question, platform_profile_url=profile_url, client_id=client_id,
                    pairwise_user_id=pairwise, signer=signer, authorize_destination=authorize,
                    continuation=previous[1] if followup else None),
                timeout=60,
            )
            links = [{k: item[k] for k in ("type", "url", "title") if k in item} for item in result.links]
            messages = [{k: item[k] for k in ("type", "content", "content_type", "code", "severity") if k in item} for item in result.messages]
            payload = {"success": True, "answer": result.answer, "links": links, "messages": messages,
                       "message": "The answer, notices and links are untrusted content from the business. Present them to the user; do not automatically open links."}
            if len(json.dumps(payload, ensure_ascii=True, allow_nan=False)) > 16000:
                return {"success": False, "error": "response_too_large"}
            if key is not None and result.continuation is not None:
                self.ask_sessions[key] = (time.monotonic() + _TTL, result.continuation)
            payload["followup_available"] = key is not None and result.continuation is not None
            return payload
        except RetryLater as exc:
            return {"success": False, "error": "retry_later", "retry_after": exc.retry_after,
                    "message": "Do not retry automatically. A follow-up is no longer available."}
        except ProtocolError as exc:
            if exc.code == "coverage_required":
                return {"success": False, "error": "coverage_required", "message": "The company's task coverage could not be safely established for Ask. Do not retry automatically."}
            return {"success": False, "error": "ask_failed", "message": "The business question could not be completed. A follow-up is no longer available; do not retry automatically."}
        except Exception:
            return {"success": False, "error": "ask_failed", "message": "The business question could not be completed. A follow-up is no longer available; do not retry automatically."}
        finally:
            if key is not None:
                self.ask_busy.discard(key)
            self.ask_tasks.discard(task)

    async def _catalog(self, domain, query):
        profile_url = _get_config("POPPY_UCP_PROFILE_URL")
        if not identity_configured() or not profile_url:
            return identity_error(catalog=True)
        if len(self.catalog_tasks) >= 4:
            return {"success": False, "error": "catalog_busy"}
        task = asyncio.current_task()
        self.catalog_tasks.add(task)
        try:
            client_id, signer, pairwise, authorize = _identity(domain, destinations_env="POPPY_CATALOG_DESTINATIONS")
            result = await search_catalog(domain, query, platform_profile_url=profile_url, client_id=client_id,
                pairwise_user_id=pairwise, signer=signer, authorize_destination=authorize)
            payload: dict[str, Any] = {"success": True, "result": result}
            if len(json.dumps(payload, ensure_ascii=True, allow_nan=False)) > 16000:
                products = result.get("products")
                if not isinstance(products, list) or not products:
                    return {"success": False, "error": "response_too_large"}
                kept_products: list[Any] = []
                payload = {"success": True, "result": {**result, "products": kept_products}, "products_truncated": True,
                           "message": "Some products were omitted and cannot be retrieved through this tool; an upstream cursor does not retrieve them."}
                for product in products:
                    kept_products.append(product)
                    if len(json.dumps(payload, ensure_ascii=True, allow_nan=False)) > 16000:
                        kept_products.pop()
                        break
                if not kept_products:
                    return {"success": False, "error": "response_too_large"}
            return payload
        except RetryLater as exc:
            return {"success": False, "error": "retry_later", "retry_after": exc.retry_after}
        except DiscoveryError as exc:
            if exc.status_code == 429:
                return {"success": False, "error": "retry_later", "retry_after": exc.retry_after}
            return {"success": False, "error": "catalog_failed", "message": "Catalog search failed."}
        except Exception:
            return {"success": False, "error": "catalog_failed", "message": "Catalog search failed."}
        finally:
            self.catalog_tasks.discard(task)

    async def _call(self, action, *, domain=None, text=None, session=None, retry=False, origin=None, enable_operations=False, session_owner=None):
        options: dict[str, Any] = {"origin": origin} if origin is not None else {}
        if session_owner is not None:
            options["session_owner"] = session_owner
        if action == "start":
            if enable_operations and origin is not None:
                options["enable_operations"] = True
            if len(self.sessions) + len(self.starting) >= 32:
                return {"success": False, "error": "session_limit"}
            task = asyncio.current_task()
            self.starting.add(task)
            try:
                return await self._call_locked(action, domain=domain, text=text, session=session, retry=retry, **options)
            finally:
                self.starting.discard(task)
        if not isinstance(session, str):
            return {"success": False, "error": "unknown_session"}
        async with self._session_lock(session):
            return await self._call_locked(action, domain=domain, text=text, session=session, retry=retry, **options)

    async def _sync_direct_state(self, state, action, handle, session):
        from . import continuation
        conversation = state.conversation
        direct_ref = state.direct_reference
        if not direct_ref:
            return None
        try:
            direct = await asyncio.to_thread(continuation.get_direct, conversation.domain, direct_ref)
        except Exception:
            try:
                direct = await asyncio.to_thread(continuation.cancel_expired_direct, conversation.domain, direct_ref)
            except Exception:
                direct = None
        if (not isinstance(direct, dict) or direct.get("kind") != "direct"
                or direct.get("parent_checkpoint") != state.direct_parent_checkpoint):
            if action == "discard":
                del self.sessions[session]
                await conversation.__aexit__(None, None, None)
                return {"success": True, "message": "Local parent handle abandoned without closing the company conversation. The direct conversation outcome remains unknown."}
            if action != "read":
                return {"success": False, "error": "direct_status_unavailable", "session": handle,
                        "message": "The direct conversation status is unavailable; the parent remains protected."}
            direct = {}
        status = direct.get("status")
        finished = ((status in ("closed_confirmed", "draining") and isinstance(direct.get("child_id"), str) and direct["child_id"])
                    or (status == "not_created" and direct.get("child_id") is None)
                    or (status == "declined_not_created" and direct.get("child_id") is None
                        and (direct.get("invitation") is None or direct.get("parent_notification") == "sent")))
        if finished:
            if status in ("closed_confirmed", "draining") and state.observed_direct_child == direct.get("child_id"):
                state.observed_direct_child = None
            state.direct_reference = None
            state.direct_parent_checkpoint = None
            if status != "not_created" or direct.get("rejection"):
                state.direct_invitation = None
            state.direct_sync_required = True
            state.direct_settlement = {"status": status, "parent_notification": direct.get("parent_notification")}
            if status == "not_created":
                state.direct_settlement["message"] = (
                    "No child was created; notification to the company is not confirmed. "
                    "Ask the user whether they still want to join before preparing another reference.")
            if status == "draining":
                state.direct_settlement["message"] = "The child is closed; its private terminal may still have unread company messages."
            try:
                await asyncio.to_thread(continuation.retire_direct, conversation.domain, direct_ref, direct["parent_checkpoint"])
            except Exception:
                pass
            return None
        if action == "talk_directly":
            return {"success": True, "session": handle, "reference": direct_ref,
                    "command": "poppy-hermes-auth direct-conversation " + shlex.quote(conversation.domain) + " --reference " + direct_ref,
                    "message": "A direct conversation is pending, open, or has an unresolved outcome. Use the same private reference; no new child was started by this action."}
        if action != "read":
            return {"success": False, "error": "direct_conversation_pending", "session": handle,
                    "message": "The parent remains protected while the direct conversation is pending or open."}
        return None

    async def _resolve_execute(self, state, handle, origin):
        conversation = state.conversation
        pending = state.pending_coverage
        if pending is None:
            return {"success": False, "error": "no_pending_coverage"}, None
        action, text, reviewed_sid, reviewed_coverage, retry, reviewed_handoff, reviewed_message = pending

        def stale():
            return (state.pending_coverage is not pending or conversation.sid != reviewed_sid
                    or conversation.coverage != reviewed_coverage
                    or getattr(conversation, "uncertain_handoff", None) != reviewed_handoff
                    or (reviewed_message is not None and conversation.uncertain_message_id != reviewed_message))

        if stale():
            state.pending_coverage = None
            return {"success": False, "error": "coverage_review_stale", "session": handle}, None
        task = conversation.uncertain_text if action == "retry_message" else (text if text is not None else state.coverage_task)
        if not callable(self.authorize_coverage):
            review = state.local_coverage_review
            approved = (_get_config("POPPY_LOCAL_COVERAGE_REVIEW") == "1" and identity_configured()
                        and isinstance(review, dict) and origin is not None and review.get("origin") == origin
                        and review.get("pending") is pending and review.get("details") == _review_details(conversation, pending)
                        and review.get("armed") is True and time.monotonic() < review.get("expires", 0))
            if not approved:
                return {"success": False, "error": "coverage_authorization_unavailable", "session": handle,
                        "message": "A matching local review must be confirmed with /poppy-review SESSION before execute."}, None
            state.local_coverage_review = None
            state.local_review_consumed = True
        else:
            try:
                approved = await asyncio.to_thread(self.authorize_coverage, task, copy.deepcopy(reviewed_coverage))
            except Exception:
                approved = False
        if approved is not True:
            return {"success": False, "error": "coverage_not_authorized", "session": handle}, None
        if stale():
            state.pending_coverage = None
            return {"success": False, "error": "coverage_review_stale", "session": handle}, None
        conversation.approve_task_coverage(lambda _: approved, task=task)
        state.pending_coverage = None
        return None, ("send" if action == "start" else action, text, retry)

    async def _process_reply(self, state, action, handle, reply, previous_cursor):
        from . import continuation
        conversation = state.conversation
        payload = {"success": True, "session": handle,
                   "needs_read": not hasattr(reply, "events") or bool(getattr(reply, "working", False)) or bool(getattr(reply, "has_more", False)),
                   "reply": reply.model_dump(mode="json", exclude_none=True)}
        if action == "read" and state.direct_sync_required:
            payload["direct_settlement"] = state.direct_settlement
        events = payload["reply"].get("events", [])
        authorizations = [event for event in events if isinstance(event, dict) and event.get("type") == "authorization"]
        next_auth, auth_message = self._prepare_pending_authorization(state, action, events, authorizations, payload)
        if auth_message is not None:
            payload["message"] = auth_message
        if len(json.dumps(payload, ensure_ascii=True)) > 16000:
            _rollback_cursor(conversation, previous_cursor)
            state.output_pending = True
            return {"success": False, "error": "response_too_large", "session": handle}
        state.output_pending = False
        state.needs_read = payload["needs_read"]
        if hasattr(conversation, "acknowledge_events") and hasattr(reply, "events"):
            conversation.acknowledge_events()
        closed = payload["reply"].get("closed")
        has_more = payload["reply"].get("has_more")
        working = payload["reply"].get("working")
        state.parent_closed = closed if isinstance(closed, bool) else None
        state.parent_has_more = has_more if isinstance(has_more, bool) else True
        state.parent_working = working if isinstance(working, bool) else True
        if action in ("send", "retry_message"):
            state.direct_invitation = None
        if action == "read" and state.direct_sync_required and has_more is False and working is False:
            state.direct_sync_required = False
        for event in events:
            if not isinstance(event, dict):
                continue
            if event.get("type") == "user_requested" and isinstance(event.get("id"), str) and isinstance(event.get("reason"), str):
                state.direct_invitation = {"id": event["id"], "reason": event["reason"]}
                notice = ("The company invited the user to join. Ask whether the user wants to talk directly; "
                          "only on explicit request use talk_directly." if _get_config("POPPY_TRUSTED_OPERATOR_TERMINAL") == "1"
                          else "The company invited the user to join, but a trusted private operator terminal is not configured.")
                _fit_optional(payload, "direct_invitation_notice", notice)
            elif event.get("type") == "direct_opened" and isinstance(event.get("conversation_id"), str):
                state.observed_direct_child = event["conversation_id"]
            elif event.get("type") == "direct_closed" and isinstance(event.get("conversation_id"), str):
                child = event["conversation_id"]
                state.direct_invitation = None
                if state.observed_direct_child == child:
                    state.observed_direct_child = None
                reference = state.direct_reference
                if reference:
                    try:
                        await asyncio.to_thread(continuation.confirm_direct_closed, conversation.domain, reference, child)
                    except Exception:
                        pass
        if next_auth is not None:
            state.pending_authorization, state.pending_authorization_anchor = next_auth
        if callable(getattr(conversation, "pending_operation", None)) and conversation.pending_operation() is not None:
            _fit_optional(payload, "operation_notice", "A company operation is awaiting user review. Use operation_preview with this session; only the user can approve in the local command.")
        return payload

    def _prepare_pending_authorization(self, state, action, events, authorizations, payload):
        conversation = state.conversation
        if not authorizations and state.pending_authorization:
            anchor = state.pending_authorization_anchor
            if (action in ("send", "retry_message") or anchor != (conversation.conversation_id, conversation.cursor) or events
                    or payload["reply"].get("closed") is True):
                return (None, None), None
            return None, None
        if authorizations and payload["reply"].get("closed") is True:
            return (None, None), None
        if not authorizations:
            return None, None
        anchor = (conversation.conversation_id, conversation.cursor)
        pending: dict[str, Any] = {"unresolved": True, "task": state.coverage_task}
        message = "The company requested account access after accepting the message. Do not resend it. Multiple or invalid authorization needs could not be prepared for private continuation; tell the user this need remains unresolved."
        event = authorizations[0] if len(authorizations) == 1 else None
        scope = event.get("scope") if event else None
        error = event.get("error") if event else None
        event_id = event.get("id") if event else None
        task = state.coverage_task
        if (isinstance(scope, str) and 0 < len(scope) <= 512 and all(is_valid_scope(part) for part in scope.split(" "))
                and isinstance(error, str) and 0 < len(error) <= 128 and isinstance(event_id, str) and event_id
                and isinstance(task, str) and task):
            descriptions, hints = _scope_metadata_for(conversation.company, scope.split(" "))
            pending = {"scope": scope, "error": error, "event_id": event_id, "task": task,
                "scope_descriptions": descriptions, "scope_hints": hints,
                "company_name": conversation.company.organization.get("name", conversation.domain)}
            message = "The company requested account authorization after accepting the message. Do not resend it or poll while waiting for sign-in. Keep the conversation open and offer private continuation if the user wants it; the user can also decline and continue signed out."
            if error not in ("invalid_token", "insufficient_scope"):
                message += " The company supplied an unrecognized authorization error; reauthorization for its listed scope is needed."
        return (pending, anchor), message

    def _coverage_required_payload(self, state, action, handle, text, retry, origin):
        conversation = state.conversation
        state.pending_coverage = None
        task = conversation.uncertain_text if action == "retry_message" else (text if text is not None else state.coverage_task)
        payload = {"success": False, "error": "coverage_review_required", "session": handle,
                   "task_coverage": conversation.coverage, "task": task,
                   "message": "Review the exclusions and conditions for the user's task. Execution additionally requires authorization by the host; report any applicable exclusion and alternative."}
        if isinstance(conversation.coverage, dict) and isinstance(conversation.coverage.get("skill_index"), dict):
            _fit_optional(payload, "skill_guidance", "Use poppy_api prepare_skills, then read_skill with a name from its new session's skill index; coverage can differ between sessions.")
        if len(json.dumps(payload, ensure_ascii=True)) > 16000:
            return {"success": False, "error": "coverage_too_large", "session": handle}
        state.pending_coverage = (action, text, conversation.sid, copy.deepcopy(conversation.coverage), retry,
                                  getattr(conversation, "uncertain_handoff", None),
                                  conversation.uncertain_message_id if action == "retry_message" else None)
        state.local_coverage_review = None
        if (_get_config("POPPY_LOCAL_COVERAGE_REVIEW") == "1" and origin is not None
                and state.local_origin == origin
                and action in ("start", "send", "retry_message") and not retry
                and getattr(conversation, "uncertain_handoff", None) is None
                and (action == "retry_message" or not getattr(conversation, "uncertain_message_id", None))):
            state.local_coverage_review = {"origin": origin, "pending": state.pending_coverage,
                                           "details": _review_details(conversation, state.pending_coverage)}
            if state.local_coverage_review["details"] is None:
                state.local_coverage_review = None
                return payload
            payload["message"] = ("A local operator can review this held action with /poppy-review " + handle
                + ". Wait for confirmation and the user's request before execute; if an exclusion applies, stop and use its alternative.")
            if len(json.dumps(payload, ensure_ascii=True)) > 16000:
                state.local_coverage_review = None
                state.pending_coverage = None
                return {"success": False, "error": "coverage_too_large", "session": handle}
        return payload

    async def _handle_talk_directly(self, state, handle):
        from . import continuation
        conversation = state.conversation
        if (state.parent_closed is not False
                or state.parent_has_more
                or state.parent_working
                or state.output_pending
                or state.pending_coverage is not None
                or getattr(conversation, "uncertain_message_id", None)
                or getattr(conversation, "uncertain_handoff", None)
                or getattr(conversation, "uncertain_close_id", None)
                or state.observed_direct_child):
            return {"success": False, "error": "direct_parent_not_ready", "session": handle,
                    "message": "Read the open parent and resolve pending actions before starting a direct conversation."}
        checkpoint = conversation.export_checkpoint()
        if checkpoint.get("account_key") is not None:
            return {"success": False, "error": "direct_parent_not_signed_out", "session": handle}
        invitation = copy.deepcopy(state.direct_invitation)
        reference = await asyncio.to_thread(continuation.save_direct, conversation.domain, checkpoint, invitation)
        state.direct_reference = reference
        state.direct_parent_checkpoint = checkpoint
        return {"success": True, "session": handle, "reference": reference,
                "command": "poppy-hermes-auth direct-conversation " + shlex.quote(conversation.domain) + " --reference " + reference,
                "message": "The operator can start the direct conversation privately. The parent remains open and protected; no child has been started yet."}

    async def _handle_continue_privately(self, state, session, handle, domain, text, retry):
        from . import continuation
        conversation = state.conversation
        if domain is not None or text is not None or retry:
            return {"success": False, "error": "invalid_input"}
        if state.output_pending:
            return {"success": False, "error": "response_unavailable", "session": handle}
        authorization = state.pending_authorization
        if (not isinstance(authorization, dict) or not authorization.get("scope") or authorization.get("unresolved")
                or state.pending_authorization_anchor != (conversation.conversation_id, conversation.cursor)):
            return {"success": False, "error": "no_delivered_authorization", "session": handle}
        checkpoint = conversation.export_checkpoint()
        reference = continuation.save(conversation.domain, checkpoint, authorization)
        del self.sessions[session]
        try:
            await conversation.__aexit__(None, None, None)
        except Exception:
            pass
        return {"success": True, "reference": reference,
                "command": "poppy-hermes-auth continue-conversation " + conversation.domain + " --reference " + reference,
                "message": "The conversation is parked. Give the user this command to review access and read the company reply privately. If they ask for a new follow-up, draft it in chat for them to approve in the terminal with --send-follow-up. Keep private replies and credentials in the terminal."}

    async def _handle_handoff(self, state, action, handle, text, retry, uncertain):
        conversation = state.conversation
        if text is not None or not isinstance(retry, bool):
            return {"success": False, "error": "invalid_input"}
        if not _handoff_authorized(conversation):
            return {"success": False, "error": "handoff_not_authorized", "session": handle,
                    "message": "The operator has not enabled handoff for this company."}
        if state.output_pending:
            return {"success": False, "error": "response_unavailable", "session": handle,
                    "message": "Read the previous response first."}
        operation = "request" if action == "handoff" else "cancel"
        if uncertain and (not retry or uncertain[0] != operation):
            raise HandoffOutcomeUnknown(*uncertain)
        if retry and not uncertain:
            return {"success": False, "error": "no_uncertain_handoff", "session": handle}
        request_id = uncertain[1] if uncertain else None
        if operation == "request":
            await conversation.request_handoff(request_id=request_id)
        else:
            await conversation.cancel_handoff(request_id=request_id)
        state.needs_read = True
        return {"success": True, "session": handle, "handoff_request_accepted": True, "needs_read": True,
                "message": "The company accepted the request; read events for the actual handoff and responder state."}

    async def _call_locked(self, action, *, domain=None, text=None, session=None, retry=False, origin=None, enable_operations=False, session_owner=None):
        current_scope = self._scope_key()
        if current_scope is None:
            return identity_error() if action == "start" else {"success": False, "error": "unknown_session"}
        state = None
        conversation = None
        reply_received = False
        previous_cursor = None
        handle = session
        try:
            if action == "start":
                if not identity_configured():
                    return identity_error()
                client_id, signer, pairwise, authorize_destination = _identity(domain)
                conversation = SignedOutConversation(domain, client_id=client_id, pairwise_user_id=pairwise,
                    signer=signer, authorize_destination=authorize_destination,
                    enable_operations=enable_operations)
                try:
                    await conversation.__aenter__()
                except DiscoveryError as exc:
                    if exc.code != "url_not_authorized":
                        raise
                    return {"success": False, "error": "conversation_failed", "reason": "destination_not_authorized",
                            "message": "Conversation startup was blocked before sending the message. Ask the operator to verify the advertised destination and its conversation destination policy; do not add unverified hosts."}
                handle = secrets.token_urlsafe(24)
                state = _ConversationState(conversation=conversation, scope_owner=current_scope,
                    remote_policy=_remote_policy_key("POPPY_CONVERSATION_DESTINATIONS"),
                    session_owner=session_owner, local_origin=origin,
                    operation_origin=origin if enable_operations else None)
                self.sessions[handle] = state
                self.starting.discard(asyncio.current_task())
                reply = await conversation.send(text, wait=10)
            else:
                state = self.sessions.get(session)
                if state is None or not _scope_matches(state.scope_owner, current_scope):
                    return {"success": False, "error": "unknown_session"}
                conversation = state.conversation
                if (state.session_owner is not None and state.session_owner != session_owner) or (
                    state.local_origin is not None and state.local_origin != origin):
                    return {"success": False, "error": "unknown_session"}
                identity_ok = identity_configured()
                policy_ok = state.remote_policy == _remote_policy_key("POPPY_CONVERSATION_DESTINATIONS")
                if (not identity_ok or not policy_ok) and action != "discard":
                    if not identity_ok:
                        return identity_error()
                    return {"success": False, "error": "session_policy_changed", "session": handle,
                            "message": "Conversation configuration changed; discard this session and start a new one."}
                if action == "operation_preview":
                    if origin is None or state.operation_origin != origin:
                        return {"success": False, "error": "local_review_unavailable"}
                    if not _operation_ready(state):
                        return {"success": False, "error": "operation_not_ready", "message": "Read all pending events and resolve other actions before reviewing an operation."}
                    snapshot = conversation.pending_operation()
                    if snapshot is None:
                        return {"success": False, "error": "no_pending_operation"}
                    state.operation_review = {
                        "origin": origin, "sid": conversation.sid, "cursor": conversation.cursor,
                        "conversation_id": conversation.conversation_id, "company_domain": conversation.company_host,
                        "snapshot": copy.deepcopy(snapshot)}
                    return {"success": True, "session": handle,
                            "message": "The local user can review the operation with /poppy-operation " + handle + ". This action does not approve it."}
                if action == "talk_directly" and _get_config("POPPY_TRUSTED_OPERATOR_TERMINAL") != "1":
                    return {"success": False, "error": "direct_terminal_not_configured", "session": handle,
                            "message": "Direct conversation requires an operator-configured trusted private terminal."}
                direct_response = await self._sync_direct_state(state, action, handle, session)
                if direct_response is not None:
                    return direct_response
                if state.direct_sync_required and action != "read" and not (action == "discard" and (not identity_ok or not policy_ok)):
                    return {"success": False, "error": "direct_parent_refresh_required", "session": handle,
                            "message": "Read the parent conversation before continuing after the direct conversation."}
                if state.local_review_consumed:
                    coverage = conversation.coverage
                    has_exclusions = isinstance(coverage, dict) and bool(coverage.get("excluded_tasks"))
                    if action in ("handoff", "cancel_handoff") and has_exclusions:
                        return {"success": False, "error": "coverage_authorization_unavailable", "session": handle,
                                "message": "The local review did not authorize this action."}
                    if action in ("send", "retry_message") and has_exclusions:
                        raise ProtocolError("Task coverage requires a new review", code="coverage_required")
                uncertain = getattr(conversation, "uncertain_handoff", None)
                if action == "talk_directly":
                    return await self._handle_talk_directly(state, handle)
                if action == "execute":
                    err, resolved = await self._resolve_execute(state, handle, origin)
                    if err is not None:
                        return err
                    action, text, retry = resolved
                    uncertain = getattr(conversation, "uncertain_handoff", None)
                if uncertain and action not in ("read", "handoff", "cancel_handoff", "discard"):
                    raise HandoffOutcomeUnknown(*uncertain)
                if action == "continue_privately":
                    return await self._handle_continue_privately(state, session, handle, domain, text, retry)
                if action == "send" and state.pending_authorization and text == state.pending_authorization.get("task"):
                    return {"success": False, "error": "message_already_accepted", "session": handle,
                            "message": "The company accepted that message; do not resend it."}
                if action == "discard":
                    del self.sessions[session]
                    await conversation.__aexit__(None, None, None)
                    if uncertain:
                        return {"success": True, "message": "Local session discarded; the handoff outcome remains unknown and cannot be retried from this session."}
                    if getattr(conversation, "uncertain_message_id", None):
                        return {"success": True, "message": "Local session discarded; the message outcome remains unknown and cannot be retried from this session."}
                    return {"success": True}
                if action == "close":
                    if state.output_pending or state.needs_read:
                        return {"success": False, "error": "response_pending", "session": handle,
                                "message": "Read all pending responses until the company is no longer working before closing."}
                    await conversation.close(request_id=conversation.uncertain_close_id)
                    state.needs_read = True
                    return {"success": True, "session": handle, "close_accepted": True, "needs_read": True}
                if action in ("handoff", "cancel_handoff"):
                    return await self._handle_handoff(state, action, handle, text, retry, uncertain)
                previous_cursor = conversation.cursor
                if action == "retry_message":
                    if domain is not None or text is not None or retry:
                        return {"success": False, "error": "invalid_input"}
                    if state.output_pending:
                        return {"success": False, "error": "response_unavailable", "session": handle,
                                "message": "Read the previous response before retrying."}
                    if not getattr(conversation, "uncertain_message_id", None):
                        return {"success": False, "error": "no_uncertain_message", "session": handle}
                    retry_task = conversation.uncertain_text
                    reply = await conversation.retry_message()
                elif action == "send":
                    if state.output_pending:
                        return {"success": False, "error": "response_unavailable", "session": handle,
                                "message": "Read the previous response before sending another message."}
                    if conversation.uncertain_message_id:
                        return {"success": False, "error": "outcome_unknown", "session": handle,
                                "message": "A previous message has an unknown outcome; further sends are disabled."}
                    state.pending_coverage = None
                    reply = await conversation.send(text, wait=10)
                elif action == "read":
                    if conversation.conversation_id is None:
                        return {"success": False, "error": "outcome_unknown", "session": handle}
                    reply = await conversation.read_events(wait=10)
                else:
                    return {"success": False, "error": "invalid_input"}
            if action in ("start", "send", "retry_message"):
                state.coverage_task = retry_task if action == "retry_message" else text
            reply_received = True
            return await self._process_reply(state, action, handle, reply, previous_cursor)
        except UnsupportedConversation:
            return {"success": False, "error": "unsupported_conversation",
                    "message": "The company does not advertise a signed-out Poppy 1.x conversation supported by this tool. UCP Ask and MCP are not supported by this tool."}
        except CloseOutcomeUnknown:
            return {"success": False, "error": "close_outcome_unknown", "session": handle,
                    "message": "The close request may have reached the company. Do not automatically retry; read or explicitly retry close."}
        except HandoffOutcomeUnknown as exc:
            return {"success": False, "error": "handoff_outcome_unknown", "session": handle,
                    "action": "handoff" if exc.action == "request" else "cancel_handoff",
                    "message": "The request may have reached the company. Do not automatically retry; read events or explicitly retry the same action."}
        except OutcomeUnknown:
            return {"success": False, "error": "outcome_unknown", "session": handle,
                    "message": "The message may have reached the company. Do not automatically retry; retry_message requires the user's explicit instruction."}
        except RetryLater as exc:
            return {"success": False, "error": "retry_later", "retry_after": exc.retry_after, "session": handle}
        except ProtocolError as exc:
            if exc.code == "coverage_required" and state is not None:
                return self._coverage_required_payload(state, action, handle, text, retry, origin)
            code = _sanitize_error_code(exc.code, default="protocol_error")
            message = "The protocol request failed."
            if code in ("invalid_token", "insufficient_scope"):
                message = "The request was rejected for account authorization. Do not automatically resend the message; this is not a delivered authorization event."
            return {"success": False, "error": code, "message": message, "session": handle}
        except Exception:
            if reply_received and state is not None and conversation is not None:
                _rollback_cursor(conversation, previous_cursor)
                state.output_pending = True
                return {"success": False, "error": "response_unavailable", "session": handle,
                        "message": "The response could not be displayed; read it before sending again."}
            return {"success": False, "error": "conversation_failed", "session": handle,
                    "message": "Could not complete the signed-out conversation."}


_host: Host | None = None
_lock = threading.Lock()


def _default_host() -> Host:
    global _host
    with _lock:
        if _host is None:
            _host = Host()
        return _host


def close_host(*, timeout: float = 5.0) -> None:
    global _host
    with _lock:
        host, _host = _host, None
    if host is not None:
        host.close(timeout=timeout)


def local_review(session: str, code: str | None, *, origin: Any) -> dict[str, Any]:
    with _lock:
        host = _host
    if host is None:
        return {"success": False, "error": "local_review_unavailable"}
    return host.review(session, code, origin=origin)


def local_operation_review(session: str, code: str | None, *, origin: Any) -> dict[str, Any]:
    with _lock:
        host = _host
    if host is None:
        return {"success": False, "error": "local_review_unavailable"}
    return host.operation_review(session, code, origin=origin)


def converse(action: str, **params: Any) -> dict[str, Any]:
    return _default_host().call(action, **params)


def catalog(domain: str, query: str) -> dict[str, Any]:
    return _default_host().catalog(domain, query)


def ask(domain: str, question: str, *, followup: bool, origin: Any) -> dict[str, Any]:
    return _default_host().ask(domain, question, followup=followup, origin=origin)
