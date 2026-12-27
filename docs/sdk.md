# Python SDK Reference

`poppy-agent` is a PEP 561 typed (`py.typed`) Python 3.10+ client library for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (Poppy 1.0, plus backwards compatibility for Poppy 0.4). Every public module defines an explicit `__all__`.

## Discovery (`poppy_agent`)

```python
from poppy_agent import (
    DiscoveryError,
    DiscoveryResult,
    OutcomeUnknownError,
    PoppyError,
    __version__,
    discover,
    discover_async,
    discover_ucp_async,
    supports_signed_out_conversation,
    tasks_endpoint_status,
    validate_domain,
    validate_public_https_url,
)
```

- `discover(domain, *, authorize_url=None, user_agent=None) -> DiscoveryResult`: synchronous wrapper around `discover_async`.
- `discover_async(domain, *, authorize_url=None, user_agent=None) -> DiscoveryResult`: fetches `https://<domain>/.well-known/poppy.json`, selects the highest compatible protocol version when `supported_versions` is advertised, verifies OAuth Protected Resource Metadata (RFC 9728) and Authorization Server Metadata (RFC 8414), validates advertised HTTPS URLs, and returns a `DiscoveryResult` (`to_dict() -> DiscoveryResultDict`).
- `discover_ucp_async(domain, *, authorize_url=None, user_agent=None) -> dict[str, Any]`: checks that the company advertises `extensions.ucp` version `"1"` and fetches the raw UCP profile JSON object (capability negotiation and schema validation happen inside `ask_business` and `search_catalog`).
- `validate_domain(domain) -> str`: validates and normalizes an ASCII DNS hostname (lowercased, single optional trailing dot stripped).
- `tasks_endpoint_status(company) -> Literal["available", "unsupported_protocol", "coverage_not_advertised", "invalid_tasks_endpoint"]` and `supports_signed_out_conversation(company) -> bool`: inspect a `DiscoveryResult` for Poppy 1.x task coverage and signed-out conversation support.
- `validate_public_https_url(url, *, authorize_url=None) -> None`: async helper validating HTTPS URL format, public-IP DNS resolution, and any caller-supplied `authorize_url` callback (well-known path-traversal checks are enforced separately when resolving `/.well-known/*` endpoints).

## Identity & Signing (`poppy_agent.identity`, `poppy_agent.conversation`)

```python
from poppy_agent.conversation import Signer
from poppy_agent.identity import (
    HostedIdentityClient,
    IdentityError,
    PairwiseUserStore,
    StaticIdentityVerification,
    create_static_identity,
    read_private_key_bytes,
    verify_static_identity,
)
```

- `Signer(key, key_id)`: wraps a P-256 (`ec.SECP256R1`, `ES256`) or RSA (`>= 2048`-bit, `PS384`) identity key and creates short-lived per-user `poppy-delegation+jwt` tokens (`ES256` or `PS384`). Each delegation binds an ephemeral P-256 key that signs `poppy-session+jwt` request headers with `ES256` (even when the root identity key is RSA).
- `create_static_identity(client_id, *, key_path, public_dir, jwks_uri=None, client_name="Poppy Agent", key_id=None, algorithm="ES256", redirect_uris=("http://127.0.0.1/callback",), force=False) -> StaticIdentityFiles`: validates Poppy 1.0 §4.1 same-domain HTTPS URLs and OAuth redirect URIs, verifies an owner-only key directory outside `public_dir` via opened directory descriptors and inode ancestry, serializes writes with directory locks, and performs staged installation of a `0600` private PEM key alongside `0644` `client.json` and `jwks.json` files with best-effort rollback on failure.
- `await verify_static_identity(client_id, *, key_path=None, key_id=None, authorize_url=None) -> StaticIdentityVerification`: async helper that fetches published `client.json` and same-domain `jwks_uri` over public HTTPS without redirects, validates JWK/JWKS conformance, and optionally verifies that a local private key matches a published signing key.
- `read_private_key_bytes(path_value) -> bytes`: safely opens a private PEM file using `O_DIRECTORY`/`O_NOFOLLOW`/`O_NONBLOCK`, verifying owner-only permissions (`mode & 0o077 == 0`), regular-file status, and a 64 KiB size cap.
- `PairwiseUserStore(path, *, timeout=10.0)`: private SQLite store mapping `(user_id, issuer)` pairs to stable random pairwise `sub` values (`ensure_private()`, `get_or_create()`, `get_or_create_async()`, `resolver(user_id)`).
- `HostedIdentityClient(provider, state_path, *, http=None)`: manages enrolled hosted identities (`enroll`, `status`, `signer`, `rotate`, `retire`) with file locking and atomic persistence.
- **Pairwise user IDs:** pass `pairwise_user_id` as either a per-issuer string or an async callable `async def lookup(issuer: str) -> str` so every company issuer sees an unlinkable `sub`.
- **Optional operator signatures:** pass `operator_signer(method, url, headers, body) -> Mapping[str, str]` (e.g., RFC 9421 Ed25519 Web Bot Auth covering `poppy-session` and `authorization`) to `SignedOutSession`, `SignedOutConversation`, `ask_business`, or `search_catalog`.

## Sessions (`poppy_agent.session`)

```python
from poppy_agent.session import SignedOutSession, normalize_page_url
```

`SignedOutSession` manages delegated session signing, `company: DiscoveryResult | None` snapshot reuse (falling back to fresh discovery for multi-issuer snapshots or `version_unsupported`), task coverage (`task_coverage()`), company skills (`read_skill(name)`), read-only website page extraction (`read_page(url, authorize_page=...)`), and feedback (`send_feedback(...)`).

```python
company = await discover_async("company.example")
async with SignedOutSession(
    "company.example",
    client_id=client_id,
    pairwise_user_id=pairwise_lookup,
    signer=signer,
    company=company,
) as session:
    coverage = await session.task_coverage()
    index = (coverage or {}).get("skill_index") or {}
    skills = index.get("skills", [])
    if any(isinstance(s, dict) and s.get("name") == "returns" for s in skills):
        skill_md = await session.read_skill("returns")
    page = await session.read_page("https://company.example/help", authorize_page=allow_page)
```

## Conversations & Operations v3 (`poppy_agent.conversation`)

```python
from poppy_agent.conversation import (
    CloseOutcomeUnknown,
    ConversationCheckpoint,
    HandoffOutcomeUnknown,
    OutcomeUnknown,
    ProtocolError,
    RetryLater,
    SignedOutConversation,
    Signer,
    UnsupportedConversation,
    validate_checkpoint,
)
```

`SignedOutConversation` supports Poppy 1.0 signed-out and account-attached conversations, reusing a validated `company: DiscoveryResult | None` snapshot when provided:

- `await conv.send(text, *, wait=10, context=None, ...) -> Response`: starts or continues a conversation, returning an `EventPage` (subclass of `Response`) or a bare `Response`. Passing `wait=None` omits the `wait` query parameter; a successful non-blocking response may contain only `conversation_id` without events or cursor fields, in which case callers poll via `await conv.read_events(wait=...)`.
- `conv.acknowledge_events()`: confirms host delivery of the pending event page and permits checkpointing (and subsequent operation approval) when other conversation conditions are satisfied.
- `conv.export_checkpoint(*, allow_initial=False)` / `conv.export_read_checkpoint()`, `validate_checkpoint(...)`, and `conv.resume_checkpoint(checkpoint)`: export typed `ConversationCheckpoint` snapshots (including initial cursor-less checkpoints after bare 201/202 responses when `allow_initial=True`), validate owner/version bounds, and restore them on a freshly entered `SignedOutConversation` instance (`Mapping[str, Any]`).
- **Operations v3** (`enable_operations=True`): inspect `conv.pending_operation()`, present the exact operation summary and `terms` to the user, and call `await conv.approve_operation(operation_id, revision, authorize=callback, input_type=..., reference=...)` (supported in both signed-out and signed-in conversations, surviving `session_ended` rotation).
- **Handoff & Direct mode:** `await conv.request_handoff()`, `await conv.cancel_handoff()`, `await conv.close()`, and `conv.bind_direct_parent(checkpoint)` / `await conv.start_direct(...)` for trusted operator terminals.
- **Note:** the legacy `tenant_id` constructor argument is deprecated (emits `DeprecationWarning`) and unused.

## OAuth 2.1 & Browser Join (`poppy_agent.oauth`, `poppy_agent.browser`)

```python
from poppy_agent.browser import join_browser
from poppy_agent.oauth import (
    DeviceSignIn,
    DirectLoopback,
    DirectSignIn,
    OAuthError,
    Tokens,
    available_sign_in_flows,
    company_scopes,
    fetch_client_metadata,
    is_valid_scope,
    normalize_scope_hints,
    parse_scopes,
    refresh_persisted,
    revoke_persisted,
    sign_in_capabilities,
)
```

- `company_scopes(company, *, openapi_documents=())`: merges advertised Poppy scopes with human descriptions and `ScopeHint` (`changes`, `personal_data`) metadata.
- `normalize_scope_hints(raw, *, max_scopes=20, max_scope_length=200) -> tuple[dict[str, ScopeHint] | None, bool]`: validates and bounds a raw `auth.scope_hints` mapping into normalized `ScopeHint` entries plus an incompleteness flag.
- `sign_in_capabilities(company)` and `available_sign_in_flows(company)`: summarize advertised OAuth grant/PAR/DPoP/endpoint support and bounded scope metadata without leaking issuer URLs.
- `DeviceSignIn`: OAuth 2.0 Device Authorization Grant with `private_key_jwt`, negotiating `ES256` DPoP + per-origin `DPoP-Nonce` persistence when advertised by issuer metadata, plus `refresh(...)` and `revoke(...)`.
- `DirectSignIn` and `DirectLoopback`: Authorization Code + PKCE (`S256`) + `iss` validation (RFC 9207) + `private_key_jwt` + `preflight(scopes)`, negotiating PAR (RFC 9126) and `ES256` DPoP according to issuer metadata, paired with a hardened single-use RFC 8252 loopback HTTP callback receiver.
- `Tokens`, `await refresh_persisted(...)`, and `await revoke_persisted(...)`: host-owned token container with JSON-safe `to_dict()` / `from_dict()` serialization (validating P-256 DPoP keys) and async crash-safe refresh/revocation persistence helpers (taking a synchronous durable `persist` callback); bind to a pairwise user via `tokens.bind_user(pairwise_sub)` before attaching to sessions, conversations, or MCP.
- `join_browser(session, browser, *, tokens=None, authorize_account=None, allow_unscoped=False)`: performs Poppy browser session authorization (`poppy:browser-sign-in` when `browser_session_endpoint` is advertised).

## OpenAPI, MCP, UCP & Directory Search

- **`poppy_agent.openapi` (`ReadOnlyAPI`):** loads an advertised OpenAPI document, filters strictly to read-only `GET` operations, and supports both anonymous (`await api.get(operation_id, parameters=...)`) and signed-in (`await api.signed_in_get(operation_id, tokens, parameters=..., authorize_account=...)`) calls on sessions without `enable_operations=True`.
- **`poppy_agent.mcp` (`MCPClient`, `OperationOutcomeUnknown`):** connects to a company's Streamable HTTP MCP endpoint, supports optional signed-in accounts (`account_resource()`, `attach_account(tokens, required_scopes=..., authorize_account=...)` with subset scope checks and RFC 9728 resource binding), and enforces an explicit host-provided `authorize_tool(endpoint, tool_name, arguments)` callback on every call. `SignedOutSession` and `MCPClient` must use matching `enable_operations` values: leaving both at the default `False` supports ordinary MCP use, while both must be `True` only to enable Poppy Operations v3 over MCP `2026-07-28` (`_meta`, argument/revision binding, `pending_operation()`, `approve_operation(...)`, `retry_operation()`).
- **`poppy_agent.ask` (`ask_business`, `AskContinuation`):** executes UCP Ask queries and preserves single-use typed multi-turn continuation state via `AskContinuation`.
- **`poppy_agent.catalog` (`search_catalog`):** executes UCP Catalog searches with Draft 2020-12 JSON Schema validation.
- **`poppy_agent.search` (`search`, `SearchError`):** queries a caller-configured Poppy directory endpoint.

## Error Hierarchy

All public SDK-defined exception classes inherit from `PoppyError`, and all conversation/feedback/MCP indeterminate-delivery exception classes inherit from `OutcomeUnknownError(PoppyError)` (public entry points can also raise standard exceptions such as `ValueError` or `OSError` for invalid inputs or local I/O errors):

```text
PoppyError
├── DiscoveryError
├── ProtocolError
│   └── RetryLater
├── UnsupportedConversation      (also ValueError)
├── OAuthError                   (note: code="refresh_outcome_unknown" is a separate OAuth recovery path)
├── OpenAPIError                 (also ValueError)
├── IdentityError
├── BrowserJoinError
├── FeedbackNotSent
├── SearchError
└── OutcomeUnknownError
    ├── OutcomeUnknown           (message_id)
    ├── CloseOutcomeUnknown      (request_id)
    ├── HandoffOutcomeUnknown    (action, request_id)
    ├── FeedbackOutcomeUnknown
    └── OperationOutcomeUnknown  (operation_id, revision, also ProtocolError)
```

When catching `OutcomeUnknownError` (or `OAuthError` with `exc.code == "refresh_outcome_unknown"`), **never blindly send a new request or discard stored credentials** — inspect the exception (`message_id` / `request_id` / `tokens.refresh_status`) and require explicit host/operator recovery.

## CLI (`poppy_agent.cli`)

Installing `poppy-agent` from `main` exposes the `poppy` console script (with no extra dependencies beyond `poppy-agent`); a later PyPI release is needed to distribute it:

- `poppy --version`
- `poppy discover <domain> [--ucp] [--json]`
- `poppy init-identity --client-id <url> --out-dir <dir> [--key-path <path>] [--jwks-uri <url>] [--client-name <name>] [--key-id <kid>] [--alg ES256|PS384] [--redirect-uri <uri> ... | --no-redirect-uri] [--force] [--json]`
- `poppy verify-identity <client-id-url> [--key-path <path>] [--key-id <kid>] [--json]`

See [examples/](../examples/) for runnable scripts and [docs/conformance.md](./conformance.md) for protocol conformance details.
