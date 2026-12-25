# Poppy 1.0 Conformance & Verification

This document summarizes what `poppy-agent` and `poppy-hermes` implement against the [Personal Agent Protocol 1.0 specification](https://personalagentprotocol.org/docs/1.0/spec) (plus Poppy 0.4 compatibility), what is intentionally out of scope, and the in-repository automated verification suites that enforce these behaviors.

## Protocol & Extension Matrix

| Area | Spec / Standard | Status | Notes |
| --- | --- | --- | --- |
| **Discovery & well-known validation** | Poppy 1.0 §3, RFC 8414, RFC 9728 | **Supported** | Public-IP HTTPS pinning, no implicit redirects on metadata fetches, well-known path-traversal rejection, trailing-slash normalization, strict depth-bounded JSON rejecting `NaN`/`Infinity`, HTTPS validation on `logo_uri`, `tasks.endpoint`, and `extensions.*.endpoint`. |
| **Poppy 0.4 backwards compatibility** | Poppy 0.4 | **Supported (partial)** | Compatible version negotiation via `supported_versions` and `0.4` → `1.0` upgrade on `version_unsupported`; legacy OpenAPI opt-in via `allow_legacy_openapi=True`. |
| **Agent identity & delegated sessions** | Poppy 1.0 §4.1, §5 (§§5.1–5.3) | **Supported** | Static (`client.json` / same-domain `jwks_uri`) and hosted identities; `ES256` (P-256) or `PS384` (RSA >= 2048) root identity & `poppy-delegation+jwt` signatures; ephemeral P-256 `ES256` `poppy-session+jwt` request signatures; per-issuer pairwise `sub` & delegated-key isolation; `ath` token-hash binding; optional RFC 9421 operator signatures (`operator_signer`). |
| **OAuth 2.1 Sign-In (Direct & Device)** | Poppy 1.0 §4 (incl. §4.2), RFC 9126 (PAR), RFC 9449 (DPoP), RFC 9207 | **Supported** | `private_key_jwt`, PKCE `S256`, `iss` verification, discovery-negotiated PAR and `ES256` DPoP with per-origin `DPoP-Nonce` persistence, RFC 9728 resource binding, `company_scopes()` merge, multi-scheme `WWW-Authenticate` parsing, `403 extension_required`, refresh & revocation. |
| **Web browsing & Browser Join** | Poppy 1.0 §6 (`poppy:browser-sign-in`) | **Supported** | HTML5-safe visible-text `read_page()` with redirect-target allowlists; `join_browser()` gated on advertised `browser_session_endpoint` for signed-out and signed-in browser sessions. |
| **APIs: OpenAPI & MCP** | Poppy 1.0 §7, MCP Streamable HTTP (`2026-07-28`) | **Supported** | Read-only OpenAPI `GET` (anonymous and DPoP/Bearer signed-in with scheme-matched challenges; optional header parameter declarations in OpenAPI documents are tolerated while custom header values are not exposed as supported inputs); `MCPClient` with host `authorize_tool` allowlist, subset scope checks, DPoP nonce retry gated on unambiguous `DPoP error="use_dpop_nonce"`, dynamic `clientInfo.version`, and Operations v3 over MCP `2026-07-28`. |
| **Conversations, Handoff & Direct Mode** | Poppy 1.0 §8 | **Supported** | `wait=None` & long-poll `wait`, cursor recovery (`410 cursor_expired`/`400 invalid_cursor`), RFC 5646 BCP 47 + IANA `ZoneInfo` `context` validation, links & disclosures extensions, checkpoints, handoff, trusted-terminal direct mode, indeterminate-outcome guards (`OutcomeUnknownError`). |
| **Operations v3** | Poppy Operations v3 + MCP `2026-07-28` | **Supported** | Shared `_OperationState` implementation with independent per-client state in `SignedOutConversation` (signed-out & signed-in, surviving `session_ended` rotation) and `MCPClient` (`_meta`, call-arg & revision binding, dispatch-boundary pre/post-flight safety, post-authorize `approved_at`). |
| **Task Coverage, Skills & Feedback** | Poppy 1.0 §9 (incl. §9.3) | **Supported** | `task_coverage()`, `read_skill()`, and `send_feedback()` with in-memory per-session deduplication (reset when entering a new `SignedOutSession`). |
| **UCP Extensions (Ask & Catalog)** | UCP v1 (`extensions.ucp`) | **Supported** | `(name, version)` capability intersection, multi-version profiles, `UCP-Agent` header on `DELETE`, Draft 2020-12 JSON Schema validation with TTL-bounded registry cache, single-use typed `AskContinuation`. |
| **Directory Search** | Caller-configured Poppy directory | **Supported** | Explicit `base_url` opt-in; no hardcoded third-party directory. |

## Deliberate Scope Limits

- **No `browser-control` or raw `operations` execution:** `SignedOutSession` rejects unsupported/unsafe extension negotiations.
- **Read-only OpenAPI only:** `ReadOnlyAPI` intentionally restricts execution to `GET` operations on sessions without `enable_operations=True`.
- **Strict public-HTTPS SSRF defense:** production calls refuse loopback, private, link-local, multicast, and reserved IPs and never follow implicit redirects across untrusted targets.
- **Single-user Hermes operator attestation:** `poppy-hermes` requires an explicit operator attestation via `POPPY_SINGLE_USER=1` (and an explicit per-profile `POPPY_STATE_DIR` in multiplexed mode); the plugin cannot independently prove whether an external gateway serves one or multiple users.

## In-Repository Automated Verification

1. **Local TLS Wire-Conformance Suite ([`tests/interop/test_conformance_wire.py`](../tests/interop/test_conformance_wire.py)):**
   Zero-network multi-host TLS harness exercising Poppy 1.0 discovery, Direct + Device OAuth (PAR/PKCE/DPoP/nonce persistence), 2-Company pairwise `sub` & delegated-key isolation, both `ES256` and `PS384` JWKS verification, Ed25519 RFC 9421 operator signatures, Conversations + Operations v3 + Handoff, OpenAPI, MCP `2026-07-28`, Browser Join, UCP Ask/Catalog, and Draft 2020-12 JSON Schema checks.
2. **Packaging & Architectural Invariants ([`tests/test_packaging_and_invariants.py`](../tests/test_packaging_and_invariants.py)):**
   Enforces SDK independence from Hermes, public-API-only imports between `poppy_hermes` and `poppy_agent`/Hermes (AST-verified), explicit `__all__` and `py.typed` across all public modules, matching Apache-2.0 licenses, and doc/skill byte budgets.
3. **Hermes Manifest v2 Wrapper & Tests ([`integrations/hermes-plugin/plugin.yaml`](../integrations/hermes-plugin/plugin.yaml), [`integrations/hermes/tests/`](../integrations/hermes/tests/)):**
   Declares all 7 tools and 20 `optional_env` variables for Hermes validation (`hermes plugins validate` / `doctor`) and tests isolation, per-registration lifecycle teardown (`ctx.on_unload`), loopback auth callbacks, static/hosted identity CLIs, and local review slash commands.
4. **CI & Static Analysis ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`pyproject.toml`](../pyproject.toml)):**
   - GitHub Actions CI tests Python 3.10–3.14 across both wheels and sdists (installing `poppy-agent` alone, then installing `poppy-hermes` against it), validates built distributions with `twine check`, checks bundled `LICENSE` files, runs `ruff check --select E9,F`, and runs `mypy --ignore-missing-imports --python-version 3.10`.
   - `pyproject.toml` additionally configures ratcheted `[tool.ruff]` (`E4,E7,E9,F,I,B,UP,C4,PIE,RET,RUF021,RUF043,RUF059`) and `[tool.mypy]` (`python_version = "3.10"`, `check_untyped_defs = true`, `warn_unused_ignores = true`, `warn_redundant_casts = true`) for local verification (`ruff check src integrations tests examples` and `mypy src/poppy_agent integrations/hermes/src/poppy_hermes examples`).
