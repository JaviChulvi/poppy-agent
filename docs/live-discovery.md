# Live discovery sample

On 22 November 2026, we called the SDK against public company domains listed by [PAP Checker](https://papchecker.com/sites). These are point-in-time results, not a representative compatibility rate. Discovery reads public metadata; it does not prove that an advertised interface works. We used no credentials and did not start a session, sign in, invoke an API, or perform an action.

| Input domain (PAP Checker report) | SDK result | Final document host | Publication |
| --- | --- | --- | --- |
| [runtimewire.com](https://papchecker.com/site/runtimewire.com) | 1.0 | runtimewire.com | |
| [himalayas.app](https://papchecker.com/site/himalayas.app) | 1.0 | himalayas.app | |
| [rocketmortgage.com](https://papchecker.com/site/rocketmortgage.com) | 1.0 | www.rocketmortgage.com | |
| [geico.com](https://papchecker.com/site/geico.com) | 1.0 | www.geico.com | |
| [abilityatlas.app](https://papchecker.com/site/abilityatlas.app) | 1.0 | abilityatlas.app | |
| [chargezen.com](https://papchecker.com/site/chargezen.com) | 1.0 | chargezen.com | |
| [zero-slop.ai](https://papchecker.com/site/zero-slop.ai) | 1.0 | zero-slop.ai | |
| [saponis.app](https://papchecker.com/site/saponis.app) | 0.4 | saponis.app | |
| [stacktr.ee](https://papchecker.com/site/stacktr.ee) | 1.0 | stacktr.ee | |
| [khadas.com](https://papchecker.com/site/khadas.com) | 1.0 | www.khadas.com | Wix template, as identified by PAP Checker |
| [primary.com](https://papchecker.com/site/primary.com) | 0.4 | primary.com | Shopify template |
| [gymshark.com](https://papchecker.com/site/gymshark.com) | 0.4 | gymshark.com | Shopify template |

PAP Checker's saved reports can be older than the live response: its Rocket Mortgage report listed 0.3, while this run discovered 1.0. Wix and Shopify publish files for hosted sites, so these results do not establish that those businesses independently implemented or actively use Poppy. A blank publication cell makes no claim about authorship.

Additional directory entries returned these errors:

| Domain | SDK error | Observation |
| --- | --- | --- |
| yenidenergenekon.com, letsbot.net, capgo.app, yruz.one | `version_unsupported` | PAP Checker listed 0.1, outside the SDK's 0.4 and 1.x scope. |
| etsy.com, prijsprofeet.de | `version_unsupported` | PAP Checker listed 0.3. |
| relayshield.net | `invalid_document`: Metadata is not valid JSON | Its discovery file was JSON, but its protected-resource metadata returned HTTP 200 with HTML. |
| elf.acrwcllc.com | `http_error`: Metadata request failed | PAP Checker reported a 503 for protected-resource metadata. |
| expedia.com, orbitz.com | `http_error`: Metadata request failed | The request failed; this does not establish a protocol defect. |
| goodrx.com | `invalid_document`: Metadata is not valid JSON | The request returned non-JSON metadata. |

The [1.0 specification §3.2](https://personalagentprotocol.org/docs/1.0/spec) requires a client to reject invalid issuer metadata or an error response rather than fall back to a domain identity. Network responses and directory snapshots may change.

To repeat a discovery from the repository root in an environment with the package installed, run:

```sh
python -c 'from poppy_agent import discover; print(discover("runtimewire.com").to_dict())'
```

Replace the domain to check another entry. The original multi-domain sample limited concurrency to three requests; each discovery can fetch the well-known document and public OAuth metadata.
