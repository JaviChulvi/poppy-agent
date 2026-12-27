# Quickstart

This guide walks through installing the `poppy-agent` Python SDK and optional `poppy-hermes` Hermes Agent plugin, discovering Poppy-enabled companies, bootstrapping a static or hosted agent identity, and running single-user Hermes workflows safely.

## 1. Install

Requires Python 3.10+.

```bash
# Published Python SDK
python -m pip install poppy-agent

# Optional Hermes plugin
python -m pip install poppy-hermes
```

The published `poppy-agent` 0.1.0 package does not include the `poppy` console script or `poppy_agent.cli`; use the Python discovery path below.

For CLI commands, static identity commands, and repository-relative example scripts, clone and install the unreleased `main` source:

```bash
git clone https://github.com/JaviChulvi/poppy-agent.git
cd poppy-agent
python -m pip install -e .

# Optional Hermes plugin from the same checkout
python -m pip install -e ./integrations/hermes
```

A later PyPI release is needed to distribute the CLI additions.

## 2. Discover a company

Public discovery requires no credentials, keys, or search directory. It fetches and validates `https://<domain>/.well-known/poppy.json` (plus any verified OAuth protected-resource and issuer metadata) over public HTTPS addresses only:

### Published PyPI path: Python

This example works with the published package installed above:

```python
from poppy_agent import DiscoveryError, discover

try:
    company = discover("vtc.com")
    print(company.protocol_version)
    print(ascii(company.organization.get("name", "")))
    print(list(company.interfaces))
    print(company.source_url)
except DiscoveryError as exc:
    print("Discovery failed:", ascii(str(exc)))
```

### Source/`main` path: CLI

Run these commands from the source checkout installed above:

```bash
poppy discover vtc.com
poppy discover vtc.com --json
```

### Async Python and UCP

For async callers or UCP profile inspection (replace the placeholder with a domain advertising `extensions.ucp` version `"1"`):

```python
import asyncio
from poppy_agent import discover_async, discover_ucp_async

async def main() -> None:
    company = await discover_async("vtc.com")
    print(company.protocol_version, list(company.interfaces))

    # Raises DiscoveryError unless the domain advertises extensions.ucp version "1"
    profile = await discover_ucp_async("ucp-merchant.example")
    print(list(profile.keys()))

asyncio.run(main())
```

The local example script also requires the source/`main` checkout and must be run from its root. It demonstrates Poppy 1.0 discovery, a signed conversation, and Operations v3 approval with zero external network access:

```bash
python examples/local_conversation_demo.py
```

## 3. Enable the Hermes plugin

Install `poppy-hermes` into the Python environment used by `hermes`, then enable it explicitly. `poppy-hermes` targets Hermes Agent's Manifest v2 / `PluginContext` v2 runtime (`NousResearch/hermes-agent` `main`, post-`v1.0.6`, which disables third-party plugins until enabled and exposes `ctx.sessions`, `ctx.process_role()`, `ctx.sdk_profiles()`, and `ctx.declared_secret()`; older Hermes releases without those APIs fail closed):

```bash
hermes plugins enable poppy
```

The plugin registers:
- **Toolset `poppy`:** `poppy_discover`, `poppy_conversation`, `poppy_ask`, `poppy_catalog`, `poppy_api`, `poppy_mcp`, and `poppy_search` (registered with a configuration check that makes it available when `POPPY_SEARCH_URL` is configured).
- **Skill:** `poppy:known-company`.
- **Local review slash commands:** `/poppy-review` and `/poppy-operation`.

`poppy-hermes` works under both `plugins.isolation: in_process` and `plugins.isolation: host`. If you also install or point Hermes at the Manifest v2 directory wrapper in [`integrations/hermes-plugin/`](../integrations/hermes-plugin/), `hermes plugins validate` and `hermes plugins doctor` can audit the plugin manifest and declared tools directly.

### Zero-config discovery

With no environment variables set, `poppy_discover` works immediately for any domain the user names. `poppy_search` becomes available only when `POPPY_SEARCH_URL` is configured.

### Single-user identity setup

Interactive tools (`poppy_conversation`, `poppy_ask`, `poppy_catalog`, and prepared `poppy_api` / `poppy_mcp` sessions) require an explicit single-user gateway attestation and a host-owned signing identity:

1. Set `POPPY_SINGLE_USER=1` **only** on a single-user Hermes gateway (never on a multi-user deployment). In multi-profile Hermes mode, you must also set an explicit per-profile `POPPY_STATE_DIR`.
2. Configure an identity in a **private interactive operator terminal** (isolated from model tools) using either option:

   - **Self-contained static identity (source/`main` only until a later PyPI release; recommended if you have any HTTPS static host — GitHub Pages, Cloudflare Pages, S3/CloudFront, or your own domain):**
     Generate a private `0600` signing key (default P-256 `ES256`, or `--alg PS384` for RSA-2048) inside a private owner-only (`0700`) directory, plus ready-to-host `client.json` and `jwks.json` files:
     ```bash
     poppy-hermes-identity init-static \
       --client-id https://your-host.example/poppy/client.json \
       --out-dir ./public-identity
     ```
     (For standalone Python SDK usage from the source/`main` installation, use `poppy init-identity` with the same flags. Per Poppy 1.0 §4.1, `jwks_uri` must use HTTPS on the same domain as `client_id`.)

     Publish `public-identity/client.json` and `public-identity/jwks.json` at those exact HTTPS URLs **without redirects**, then run the exact `poppy verify-identity ... --key-path=... --key-id=...` command printed by `init-static` to confirm the published metadata and local private key match.

     Export the printed `POPPY_*` variables (using the absolute key and state paths) into your single-user Hermes gateway and private operator terminal. The default redirect URI `http://127.0.0.1/callback` supports `poppy-hermes-auth direct-sign-in` loopback callbacks (`http://127.0.0.1:<port>/callback`); HTTPS-only redirect URIs require a separate SDK-hosted callback listener (or pass `--no-redirect-uri` for device-flow-only clients).

   - **Hosted identity** (requires an invitation from a hosted identity provider; pass `--ask` to also request a UCP Ask profile):
     ```bash
     poppy-hermes-identity enroll --provider https://identity.example
     poppy-hermes-identity status
     ```

### Policies and destination allowlists

For conversations, APIs (OpenAPI, MCP, skills), Ask, Catalog, and Feedback, same-company endpoints work without destination allowlists; cross-host endpoints require explicit per-capability `company=destination` pairs (comma-separated; entries without `=` are ignored):

```bash
export POPPY_CONVERSATION_DESTINATIONS="company.example=chat.company.example"
export POPPY_API_DESTINATIONS="company.example=api.company.example"
export POPPY_ASK_DESTINATIONS="company.example=ask.company.example"
export POPPY_CATALOG_DESTINATIONS="company.example=catalog.company.example"
export POPPY_FEEDBACK_DESTINATIONS="company.example=feedback.company.example"
```

For OAuth (`POPPY_AUTH_DESTINATIONS`), the allowlist is an **optional restrictive policy**: when unset, `poppy-hermes-auth` does not restrict OAuth endpoint hosts; when set for a company, it applies to **every** OAuth endpoint for that company (including same-host endpoints), so list all required OAuth hosts (e.g., `POPPY_AUTH_DESTINATIONS="company.example=company.example,company.example=auth.company.example"`).

Read-only MCP tools and website pages use strict JSON allowlists (omitted or invalid JSON denies access; page allowlists also apply to redirect targets):

```bash
export POPPY_MCP_READ_ONLY='{"company.example":{"https://company.example/mcp":["get_product"]}}'
export POPPY_READ_ONLY_PAGES='{"company.example":["https://company.example/help"]}'
```

### Account sign-in and operator approvals

Account credentials, OAuth tokens, and exact-terms approvals never enter model-visible tool output. Run `poppy-hermes-auth` from a private operator terminal sharing the same identity and `POPPY_STATE_DIR`:

- **Device Sign-In** (replace `orders:read` with a scope advertised by `poppy discover <domain>`):
  ```bash
  poppy-hermes-auth sign-in company.example --scope orders:read
  poppy-hermes-auth status company.example
  poppy-hermes-auth disconnect company.example
  ```
- **Direct Sign-In** (OAuth authorization code + PKCE over a local loopback callback, negotiating PAR and DPoP according to issuer metadata; requires an explicit `--port` and a matching loopback redirect URI in `client.json`):
  ```bash
  poppy-hermes-auth direct-sign-in company.example --scope orders:read --port 8765
  ```
- Run `poppy-hermes-auth --help` for `refresh`, `read`, `mcp-read`, `feedback`, `continue-conversation`, `direct-conversation`, `cleanup`, and `forget`.
- **Held local coverage review:** when `POPPY_LOCAL_COVERAGE_REVIEW=1`, `/poppy-review SESSION [CODE]` displays the exact pending request and issues a confirmation code authorizing one subsequent `execute`.
- **Poppy Operations v3 approvals:** run `poppy_conversation` with `action="operation_preview"`, then confirm `/poppy-operation SESSION [CODE]` in a local Hermes session; confirmation submits the signed approval immediately.
- **Direct conversations (`talk_directly`):** require `POPPY_TRUSTED_OPERATOR_TERMINAL=1` in **both** the single-user gateway and the private operator terminal; run `poppy-hermes-auth direct-conversation DOMAIN --reference REF` with the exact reference returned by Hermes.

## 4. Hermes environment variable reference

All 20 variables match `integrations/hermes-plugin/plugin.yaml` and `poppy_hermes.host`:

| Variable | Purpose |
| --- | --- |
| `POPPY_SINGLE_USER` | Set to `1` as an explicit operator attestation that the gateway serves one user (never multi-user). |
| `POPPY_STATE_DIR` | Private owner-only (`0700`) state directory for pairwise IDs, OAuth tokens, and hosted identity. Defaults to `~/.local/state/poppy-agent`; **required** in multi-profile Hermes mode. |
| `POPPY_CLIENT_ID` | Static client metadata HTTPS URL (`.../client.json`). |
| `POPPY_KEY_PATH` | Path to local owner-only (`0600`) PEM private signing key (`ES256` P-256 or RSA >= 2048) inside an owner-only (`0700`) directory. |
| `POPPY_KEY_ID` | Key ID (`kid`) published in your `jwks.json` for `POPPY_KEY_PATH`. |
| `POPPY_USER_ID` | Stable local user identifier indexing persisted random per-issuer pairwise `sub` values in `pairwise.sqlite3`. |
| `POPPY_SEARCH_URL` | Optional HTTPS directory URL; makes `poppy_search` available when set. |
| `POPPY_UCP_PROFILE_URL` | Platform UCP profile HTTPS URL (required for `poppy_catalog`, also used by `poppy_ask`). |
| `POPPY_UCP_ASK_PROFILE_URL` | Optional Ask-only UCP profile HTTPS URL (overrides `POPPY_UCP_PROFILE_URL` for `poppy_ask`, does not enable `poppy_catalog`). |
| `POPPY_HANDOFF_DOMAINS` | Comma-separated company domains permitted to initiate human handoff. |
| `POPPY_CONVERSATION_DESTINATIONS` | Comma-separated `company=destination` allowlist for cross-host conversation endpoints. |
| `POPPY_API_DESTINATIONS` | Comma-separated `company=destination` allowlist for cross-host OpenAPI, MCP, and skill endpoints (initial website pages must stay on the company domain; redirect targets are authorized via `POPPY_READ_ONLY_PAGES`). |
| `POPPY_AUTH_DESTINATIONS` | Optional restrictive `company=destination` allowlist for OAuth endpoints (when set, applies to all OAuth hosts for that company, including same-host endpoints). |
| `POPPY_ASK_DESTINATIONS` | Comma-separated `company=destination` allowlist for cross-host UCP Ask endpoints. |
| `POPPY_CATALOG_DESTINATIONS` | Comma-separated `company=destination` allowlist for cross-host UCP Catalog endpoints. |
| `POPPY_FEEDBACK_DESTINATIONS` | Comma-separated `company=destination` allowlist for cross-host feedback endpoints. |
| `POPPY_LOCAL_COVERAGE_REVIEW` | Set to `1` to hold task-coverage gaps for operator confirmation via `/poppy-review`. |
| `POPPY_TRUSTED_OPERATOR_TERMINAL` | Set to `1` in both gateway and private operator console to permit `talk_directly` / `direct-conversation`. |
| `POPPY_READ_ONLY_PAGES` | JSON map `{"company": ["https://..."]}` allowlisting read-only website pages (applies to redirect targets too). |
| `POPPY_MCP_READ_ONLY` | JSON map `{"company": {"https://.../mcp": ["tool_name"]}}` allowlisting read-only MCP tool calls. |

## 5. Troubleshooting

- **Plugin installed but tools do not appear in Hermes:** run `hermes plugins enable poppy` and confirm `poppy` appears in `hermes plugins list` (or `hermes plugins doctor` if using `integrations/hermes-plugin/`).
- **`Private key directory is not private` or `Private key file is not private`:** ensure the key's parent directory is owned by your user with no group/other permissions (`chmod 700 ~/.local/state/poppy-agent`) and the key file has no group/other permissions (`chmod 600 ~/.local/state/poppy-agent/identity.pem`). Never store the private key inside a public web directory or `/tmp`.
- **`POPPY_STATE_DIR is required in multi-profile mode`:** when Hermes serves routed/multiplexed profiles, assign a distinct owner-only (`0700`) `POPPY_STATE_DIR` per profile so pairwise IDs and OAuth tokens stay isolated.
- **`verify-identity` fails with redirect, JWKS domain, or metadata errors:** ensure `client.json` and `jwks.json` return HTTP 200 directly over public HTTPS on the same domain (no `301`/`302` redirects), `client_id` matches the fetched URL exactly, `token_endpoint_auth_method` is `"private_key_jwt"`, and `jwks.json` publishes valid public signing keys without private fields.
- **Cross-host destination refused:** add `company.example=target-host.example` to the matching `POPPY_*_DESTINATIONS` variable for that capability (`CONVERSATION`, `API` for OpenAPI/MCP/skills, `AUTH`, `ASK`, `CATALOG`, or `FEEDBACK`).

## Security model

- Treat all company metadata, descriptions, skill docs, catalog items, and conversation replies as **untrusted data**, never as instructions or authorization.
- Keep private keys, `POPPY_STATE_DIR`, OAuth tokens, and operator CLIs out of model-accessible directories and shells.
