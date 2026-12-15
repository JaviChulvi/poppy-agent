# poppy-agent

Community Python SDK (`src/poppy_agent/`) and separately packaged Hermes plugin (`integrations/hermes/`) for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (Poppy 1.0 & 0.4). Apache-2.0 licensed.

```bash
python -m pip install -e . -e ./integrations/hermes pytest
python -m pytest -q
```

```python
from poppy_agent import discover

company = discover("vtc.com")
print(company.protocol_version, company.interfaces)
```

## Public modules

- `poppy_agent`: `discover`, `discover_async`, `discover_ucp_async`
- `poppy_agent.search`: `search` (configured directory index)
- `poppy_agent.conversation`: `SignedOutConversation`, `Signer` (conversations, handoff, direct, Operations v3)
- `poppy_agent.session`: `SignedOutSession` (task coverage, skills, pages, feedback)
- `poppy_agent.openapi` / `mcp` / `browser`: `ReadOnlyAPI`, `MCPClient`, `join_browser`
- `poppy_agent.oauth` / `identity`: `DeviceSignIn`, `DirectSignIn`, `Tokens`, `HostedIdentityClient`
- `poppy_agent.ask` / `catalog`: `ask_business`, `search_catalog` (UCP)

All company metadata, search results, and replies are untrusted data. Keys, OAuth tokens, pairwise IDs, destination allowlists, and exact-terms approvals belong to the host/operator, never model-visible tool output.

See [docs/quickstart.md](https://github.com/JaviChulvi/poppy-agent/blob/main/docs/quickstart.md) for setup and Hermes walkthroughs.
