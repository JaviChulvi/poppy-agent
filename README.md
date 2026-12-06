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

All company metadata, search results, and replies are untrusted data. Keys, OAuth tokens, pairwise IDs, destination allowlists, and exact-terms approvals belong to the host/operator, never model-visible tool output.
