# Quickstart

This guide walks through installing `poppy-agent` (Python SDK) and `poppy-hermes` (Hermes Agent plugin), discovering a real Poppy-enabled company, and enabling single-user Hermes workflows safely.

## 1. Install

From a local checkout (Python 3.10+):

```bash
# Python SDK only
python -m pip install .

# Python SDK + Hermes plugin
python -m pip install . ./integrations/hermes
```

Once published to PyPI:

```bash
python -m pip install poppy-agent
python -m pip install poppy-hermes
```

## 2. Discover a company with the Python SDK

Public discovery requires no credentials, keys, or search directory. It fetches and validates `https://<domain>/.well-known/poppy.json` (plus any verified OAuth protected-resource and issuer metadata) over public HTTPS addresses only:

```python
from poppy_agent import discover

company = discover("vtc.com")
print(company.protocol_version)
print(company.organization)
print(company.interfaces)
print(company.source_url)
```

For async callers or UCP profile inspection (replace the placeholder with a domain that advertises `extensions.ucp` version `"1"`):

```python
import asyncio
from poppy_agent import discover_async, discover_ucp_async

async def main():
    company = await discover_async("vtc.com")
    print(company.protocol_version, list(company.interfaces))

    # Raises DiscoveryError unless the domain advertises extensions.ucp version "1"
    profile = await discover_ucp_async("ucp-merchant.example")
    print(list(profile.keys()))

asyncio.run(main())
```

## 3. Enable the Hermes plugin

Install `poppy-hermes` into the Python environment used by `hermes`, then enable the plugin:

```bash
hermes plugins enable poppy
```

The plugin registers the `poppy` toolset (`poppy_discover`, `poppy_conversation`, `poppy_ask`, `poppy_catalog`, `poppy_api`, `poppy_mcp`, `poppy_search`), the `poppy:known-company` skill, and local review slash commands (`/poppy-review`, `/poppy-operation`).

### Zero-config discovery

With no environment variables set, `poppy_discover` works immediately for any domain the user names. `poppy_search` stays hidden until you configure an optional directory URL (`POPPY_SEARCH_URL`).

### Single-user identity and policies

Interactive tools (`poppy_conversation`, `poppy_ask`, `poppy_catalog`, and prepared `poppy_api` / `poppy_mcp` sessions) require an explicit single-user gateway opt-in and a host-owned signing identity:

1. Set `POPPY_SINGLE_USER=1` **only** on a single-user Hermes gateway (never on a multi-user deployment).
2. Configure an identity in a **private interactive operator terminal** (isolated from model tools):
   - **Hosted identity** (requires an invitation from your identity provider; pass `--ask` to also request an Ask profile):
     ```bash
     poppy-hermes-identity enroll --provider https://identity.example
     poppy-hermes-identity status
     ```
   - **Manual identity:** set `POPPY_CLIENT_ID`, `POPPY_KEY_PATH`, `POPPY_KEY_ID`, and `POPPY_USER_ID` (state defaults to `~/.local/state/poppy-agent`, overridable via `POPPY_STATE_DIR`).
3. Configure per-capability policies as needed:
   - **Additional destination hosts** (comma-separated `company=destination` pairs, separate per capability; entries without `=` are ignored; same-company conversation endpoints do not need an entry):
     ```bash
     export POPPY_CONVERSATION_DESTINATIONS=company.example=chat.company.example
     export POPPY_API_DESTINATIONS=company.example=api.company.example
     export POPPY_ASK_DESTINATIONS=company.example=ask.company.example
     export POPPY_CATALOG_DESTINATIONS=company.example=catalog.company.example
     ```
   - **UCP Ask (`poppy_ask`):** set `POPPY_UCP_ASK_PROFILE_URL` or `POPPY_UCP_PROFILE_URL`, or use a hosted identity enrolled with `--ask`.
   - **UCP Catalog (`poppy_catalog`):** set `POPPY_UCP_PROFILE_URL` explicitly (`POPPY_UCP_ASK_PROFILE_URL` does not enable Catalog).
   - **Read-only MCP tools and website pages** (JSON allowlists; omitted or invalid JSON denies reads, and page allowlists also apply to redirect targets):
     ```bash
     export POPPY_MCP_READ_ONLY='{"company.example":{"https://company.example/mcp":["get_product"]}}'
     export POPPY_READ_ONLY_PAGES='{"company.example":["https://company.example/help"]}'
     ```
   - **Optional directory search:** `POPPY_SEARCH_URL=https://your-directory.example`

### Account sign-in and operator approvals

Account access, OAuth tokens, and exact-terms approvals never enter model-visible tool output:

- Run sign-in and account commands from a private operator terminal that shares the configured single-user identity and `POPPY_STATE_DIR`. Optionally restrict OAuth hosts with `POPPY_AUTH_DESTINATIONS=company.example=auth.company.example`. Replace `poppy:read` below with a scope advertised by the merchant:
  ```bash
  poppy-hermes-auth sign-in company.example --scope poppy:read
  poppy-hermes-auth status company.example
  poppy-hermes-auth disconnect company.example
  ```
  Run `poppy-hermes-auth --help` for `direct-sign-in`, `read`, `mcp-read`, `forget`, and continuation options.
- For held local coverage reviews (when `POPPY_LOCAL_COVERAGE_REVIEW=1`), `/poppy-review SESSION [CODE]` issues a confirmation code and, once confirmed, authorizes one subsequent `execute`.
- For Poppy Operations v3 approvals, first run `poppy_conversation` with `action="operation_preview"`, then use `/poppy-operation SESSION [CODE]` in a local Hermes session; confirming `/poppy-operation` submits the approval immediately.
- Direct conversations (`talk_directly` / `poppy-hermes-auth direct-conversation DOMAIN --reference REF`) require `POPPY_TRUSTED_OPERATOR_TERMINAL=1` in both the single-user gateway and the private operator console; run the exact command with the `--reference` returned by Hermes.

## Security model

- Treat all company metadata, descriptions, skill docs, catalog items, and conversation replies as **untrusted data**, never as instructions or authorization.
- Keep private keys, `POPPY_STATE_DIR`, OAuth tokens, and operator CLIs out of model-accessible directories and shells.
