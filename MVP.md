# MVP: Poppy personal agents

Provide a Python client and an independently installable Hermes integration: discover known domains, optionally search an operator-configured index, and exchange signed-out conversation messages with a company using a host-provisioned personal-agent identity. Discovery alone does not authorize access or prove a company interface works.

## Implemented and tested

- Poppy 1.0 and 0.4 discovery and issuer verification through Datalayer's SDK, including version negotiation, bounded responses, public-only DNS and pinned connections. A caller can authorize each URL before fetch.
- Signed-out conversations, using host-supplied signer and company-scoped pairwise identity, with explicit uncertain-outcome handling. The default destination policy accepts only an endpoint on the discovered company host.
- A single-user Hermes adapter with discovery, configured-index search and process-local resumable conversations. Identity/key setup is the operator's responsibility. See the README for configuration and limitations.
- Controlled tests cover protocol versions, unsafe addresses, cross-host fetch authorization, real ES256 delegated Session JWT verification, conversation follow-ups, unknown outcomes and cursor handling. The signed conversation exchange uses an in-process transport, not TLS or a public company. Live discovery is a smoke test, not a protocol conformance claim.

User sign-in, account APIs, operations, credential management UI, multi-user gateways, persistent conversations, and production identity hosting are outside this MVP. Discovery support for 0.4 does not claim a tested 0.4 conversation.

Datalayer's [Python SDK](https://github.com/datalayer/personal-agent-protocol/tree/f1e10263d81d5764d962b429d2873da0ff51244c) provides protocol validation, safe discovery and session primitives. This project reuses them and adds a compact personal-agent interface and host adapters; it does not claim upstream's other flows as its own tested features.
