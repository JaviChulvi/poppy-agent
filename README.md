# poppy-agent

Python SDK (`poppy-agent`) and Hermes Agent plugin (`poppy-hermes`) for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (Poppy 1.0, plus backwards compatibility for Poppy 0.4). Apache-2.0 licensed, PEP 561 typed (`py.typed`), Python 3.10–3.14.

## Install

```bash
# Latest release from PyPI
python -m pip install poppy-agent
python -m pip install poppy-hermes   # Hermes plugin; run `hermes plugins enable poppy`

# From source (includes unreleased `main` additions such as `poppy` CLI & `init-static`)
python -m pip install -e . -e ./integrations/hermes
```

## Quickstart

Public discovery requires no credentials, keys, or directory URL:

```bash
poppy discover vtc.com
```

```python
from poppy_agent import DiscoveryError, discover

try:
    company = discover("vtc.com")
    print(company.protocol_version, ascii(company.organization["name"]), list(company.interfaces))
except DiscoveryError as exc:
    print("Discovery failed:", ascii(str(exc)))
```

Bootstrap a static `ES256`/`PS384` client identity (`poppy init-identity` / `poppy verify-identity`) or run the self-contained offline TLS walkthrough:

```bash
python examples/local_conversation_demo.py
```

## Public modules

- `poppy_agent` / `cli`: `discover`, `discover_async`, `discover_ucp_async`, `PoppyError`, `OutcomeUnknownError`, `poppy` CLI
- `poppy_agent.conversation` / `session`: `SignedOutConversation`, `SignedOutSession`, `Signer` (conversations, handoff, direct, Operations v3, coverage, skills, pages, feedback)
- `poppy_agent.oauth` / `identity` / `browser`: `DeviceSignIn`, `DirectSignIn`, `Tokens`, `company_scopes`, `create_static_identity`, `HostedIdentityClient`, `join_browser`
- `poppy_agent.openapi` / `mcp` / `ask` / `catalog` / `search`: `ReadOnlyAPI`, `MCPClient`, `ask_business`, `search_catalog`, `search`

## Security model

All company metadata, skill docs, catalog items, and replies are **untrusted data**. Host applications are responsible for keeping keys, OAuth tokens, pairwise IDs, destination allowlists, and exact-terms approvals out of model-visible output (enforced by `poppy-hermes` via isolated operator CLIs and local review commands).

## Documentation

- [Quickstart & Hermes setup](https://github.com/JaviChulvi/poppy-agent/blob/main/docs/quickstart.md)
- [Python SDK reference](https://github.com/JaviChulvi/poppy-agent/blob/main/docs/sdk.md)
- [Poppy 1.0 conformance](https://github.com/JaviChulvi/poppy-agent/blob/main/docs/conformance.md)
- [Examples](https://github.com/JaviChulvi/poppy-agent/tree/main/examples)
