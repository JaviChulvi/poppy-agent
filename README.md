# poppy-agent

Open-source tooling for personal agents to discover and interact with companies that support the [Personal Agent Protocol](https://personalagentprotocol.org/) (Poppy).

> **Status:** Early planning. There is no SDK, plugin, or supported protocol flow in this repository yet.

## The idea

Given a company domain, a personal agent should be able to find the company's Poppy metadata, understand the interfaces it advertises, and use a supported interface on behalf of a user. The user and the company remain in control of account access and actions.

This is an independent community project, not an official Poppy implementation. We intend to publish the project as open source; the license and release process have not yet been selected.

## Planned scope

- **Discovery:** Fetch and validate a known company's `/.well-known/poppy.json`, report its protocol version and advertised interfaces, and return useful errors and source information.
- **Personal-agent client:** Support selected Poppy sessions, user-authorized sign-in, conversations, and company APIs as they are implemented and tested. Handle credentials and action approvals outside model-visible tool output.
- **SDKs:** Provide Python and TypeScript libraries with consistent behavior and shared protocol test cases. Evaluate existing community libraries before deciding what to reuse or implement.
- **Agent integrations:** Explore independently installable integrations for Hermes, OpenClaw, and Pi. Each integration should adapt the client to the host's tools and user interaction rather than duplicate protocol logic unnecessarily.

Company metadata describes what is advertised; it does not prove an authenticated session or a particular task will succeed. Poppy and its extensions evolve, so supported versions and flows will be stated and tested explicitly. In particular, a client targeting 1.0 must not assume compatibility with a company's 0.4 document.

## Initial plan

1. Compare existing personal-agent SDKs and define a small, testable discovery API.
2. Implement and test known-domain discovery in one language, using real public metadata and controlled test cases.
3. Use discovery in [poppy-search](https://github.com/JaviChulvi/poppy-search) to experiment with a small, evidence-backed company index.
4. Add one end-to-end personal-agent flow and host integration, then expand SDK and integration coverage where there is a demonstrated need.

The search service is optional: a user or agent that already knows a company domain should be able to discover it without depending on the index. The client must re-check the company's current metadata before connecting. Agent identity hosting, secure key and token storage, user sign-in, and exact-terms approvals require explicit design and testing.

## References

- [Personal Agent Protocol specification and guides](https://personalagentprotocol.org/docs/1.0/spec)
- [Awesome Poppy](https://github.com/JaviChulvi/awesome-poppy) — community resources, SDKs, and examples
- [poppy-search](https://github.com/JaviChulvi/poppy-search) — planned company discovery index
