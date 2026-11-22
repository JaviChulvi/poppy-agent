# MVP: Poppy personal agents

Provide a Python client and an independently installable Hermes integration. Start with verified discovery of a known domain; build signed-out conversation on a configured agent identity before claiming a usable interaction client. Discovery alone does not authorize access or prove a company interface works.

## Implemented

- Discover and validate Poppy 1.0 and 0.4 metadata using the Datalayer SDK 1.0.1, including version negotiation and issuer verification.
- Expose the discovery result in Python and a read-only Hermes tool.
- Test both versions, invalid input, private addresses, domain mismatch and integration registration. Live discovery is a smoke test, not a protocol conformance claim.

## Next milestone

Support a signed-out conversation using a user-provisioned public agent identity, protected signing key and stable per-user identity. Verify against a controlled company that validates real signatures. User sign-in, account APIs, operations, credential management UI and production identity hosting remain outside this discovery milestone.

Datalayer's [Python SDK](https://github.com/datalayer/personal-agent-protocol/tree/f1e10263d81d5764d962b429d2873da0ff51244c) supports both versions and provides secure discovery and session primitives. Reuse avoids duplicating protocol validation and security controls. This project adds a compact personal-agent interface and host adapters; it does not claim upstream's other flows as its own tested features.
