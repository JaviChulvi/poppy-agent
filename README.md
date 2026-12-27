# poppy-agent

Python SDK (`poppy-agent`) and Hermes Agent plugin (`poppy-hermes`) for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (Poppy 1.0, plus backwards compatibility for Poppy 0.4). Apache-2.0 licensed, PEP 561 typed (`py.typed`), Python 3.10–3.14.

## Install & discover

The published PyPI SDK supports discovery through Python:

```bash
python -m pip install poppy-agent
```

```python
from poppy_agent import DiscoveryError, discover

try:
    company = discover("vtc.com")
    print(company.protocol_version, ascii(company.organization["name"]), list(company.interfaces))
except DiscoveryError as exc:
    print("Discovery failed:", ascii(str(exc)))
```

For the `main` CLI and checkout examples, install from source:

```bash
git clone https://github.com/JaviChulvi/poppy-agent.git
cd poppy-agent
python -m pip install -e .
poppy discover vtc.com
python examples/local_conversation_demo.py
```

The `poppy` CLI (including `init-identity` / `verify-identity`) needs source/`main` until a later PyPI release. See the [quickstart](https://github.com/JaviChulvi/poppy-agent/blob/main/docs/quickstart.md) for static identity setup.

Hermes support is optional: install `poppy-hermes` from PyPI and run `hermes plugins enable poppy`, or install `-e ./integrations/hermes` from the source checkout.

## Public modules

- `poppy_agent`; `cli` (source/`main`): `discover`, `discover_async`, `discover_ucp_async`, `PoppyError`, `OutcomeUnknownError`, `poppy` CLI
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
