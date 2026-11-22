# poppy-agent

A community Python client and agent integration for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (Poppy). Version 0.1 currently provides known-domain discovery, using the Datalayer SDK for protocol validation. See [MVP.md](MVP.md) for the scope and next milestone.

```bash
python -m pip install .
```

```python
from poppy_agent import discover, DiscoveryError

try:
    company = discover("vtc.com")
    print(company.protocol_version, company.interfaces)
except DiscoveryError as error:
    print(error.code, error.message)
```

Async applications can `await discover_async(domain)`. Results contain the input domain, final well-known source URL, selected document's protocol version, organization, interfaces, and validated document. `to_dict()` returns a JSON-compatible dictionary. The `source_url` identifies the final well-known document; `document_source_url` is currently `None` because the upstream result does not report the selected document URL. The selected document may be a linked version. Unknown members are retained; model validation can normalize values. Callers can pass `authorize_url=` (a synchronous callback returning exactly `True`) to approve each metadata URL before it is fetched, and `user_agent=` to identify requests. The callback runs on a worker thread; it must secure any network requests it makes itself. Refusals raise `url_not_authorized`. Errors expose a code and safe message from the underlying SDK; codes are not a closed list.

The SDK supports Poppy 1.0 and 0.4 and verifies issuer metadata before returning. It uses HTTPS, public-only DNS and pinned connections, bounded metadata responses and timeouts. Discovery metadata is untrusted and describes advertised capabilities; it does not establish a session, authorize account access or prove an interface works.

## Hermes

Install this package in the same Python environment as Hermes, then copy `hermes/poppy` to `~/.hermes/plugins/poppy`, enable it with `hermes plugins enable poppy`, and restart Hermes. The `poppy_discover` tool reports interface presence, not the full untrusted metadata. Installation requires the upstream dependency `personal-agent-protocol==1.0.1` and its dependencies.

## Development

```bash
python -m pip install -e . pytest
python -m pytest -q
```

This is an independent community project, not an official Poppy implementation. The license and release process have not yet been selected.
