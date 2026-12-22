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
2. Configure an identity in a **private interactive operator terminal** (isolated from model tools) using either option:
   - **Self-contained static identity (recommended if you have any HTTPS static host — GitHub Pages, Cloudflare Pages, or your own domain):**
     Generate a local P-256 private key (`chmod 600`, **never upload or commit this file**) and emit ready-to-host `client.json` and `jwks.json` files:
     ```bash
     export POPPY_IDENTITY_BASE='https://your-host.example/poppy'
     python - <<'PY'
     import base64, hashlib, json, os
     from pathlib import Path
     from cryptography.hazmat.primitives import serialization
     from cryptography.hazmat.primitives.asymmetric import ec

     base = os.environ["POPPY_IDENTITY_BASE"].rstrip("/")
     key_path = Path.home() / ".local/state/poppy-agent/identity.pem"
     key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
     key = ec.generate_private_key(ec.SECP256R1())
     pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
     fd = os.open(key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
     with os.fdopen(fd, "wb") as f:
         f.write(pem)

     b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
     n = key.public_key().public_numbers()
     jwk = {"kty": "EC", "crv": "P-256", "x": b64(n.x.to_bytes(32, "big")), "y": b64(n.y.to_bytes(32, "big"))}
     kid = b64(hashlib.sha256(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode()).digest())

     out = Path("public-identity")
     out.mkdir(exist_ok=True)
     (out / "jwks.json").write_text(json.dumps({"keys": [{**jwk, "kid": kid, "use": "sig", "alg": "ES256"}]}, indent=2) + "\n")
     (out / "client.json").write_text(json.dumps({
         "client_id": f"{base}/client.json",
         "client_name": "My Poppy Agent",
         "jwks_uri": f"{base}/jwks.json",
         "redirect_uris": ["http://127.0.0.1/callback"],
         "token_endpoint_auth_method": "private_key_jwt",
     }, indent=2) + "\n")
     print(f"export POPPY_CLIENT_ID='{base}/client.json'")
     print(f"export POPPY_KEY_PATH='{key_path}'")
     print(f"export POPPY_KEY_ID='{kid}'")
     print("export POPPY_USER_ID='choose-a-local-user-id'")
     PY
     ```
     Publish `public-identity/client.json` and `public-identity/jwks.json` at `$POPPY_IDENTITY_BASE/client.json` and `$POPPY_IDENTITY_BASE/jwks.json` over HTTPS **without redirects**, then export the four printed variables (state defaults to `~/.local/state/poppy-agent`, overridable via `POPPY_STATE_DIR`). `http://127.0.0.1/callback` supports `poppy-hermes-auth direct-sign-in` loopback callbacks; issuers that require an HTTPS callback need an HTTPS redirect URI instead.
   - **Hosted identity** (requires an invitation from an identity provider implementing the hosted identity protocol; pass `--ask` to also request an Ask profile):
     ```bash
     poppy-hermes-identity enroll --provider https://identity.example
     poppy-hermes-identity status
     ```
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
