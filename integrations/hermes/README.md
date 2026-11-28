# poppy-hermes

A separately packaged Hermes plugin for the community [Poppy Python SDK](https://github.com/JaviChulvi/poppy-agent). It provides tools to discover known companies, search an operator-configured index, conduct signed-out conversations, and search supported catalogs experimentally. It is not an official Poppy implementation.

Neither distribution has been published to PyPI yet. From a checkout, install both packages in the Python environment used by Hermes, enable the plugin, and restart Hermes:

```bash
python -m pip install . ./integrations/hermes
hermes plugins enable poppy
```

Use a Hermes version that supports the `hermes_agent.plugins` entry-point group. If a previous directory plugin is installed at `~/.hermes/plugins/poppy`, directory plugins take precedence over entry points; confirm that directory contains only the previous Poppy plugin before removing it.

Discovery works for a known domain without an index. It reports advertised protocols, descriptions and extensions separately from whether this SDK supports a signed-out Poppy 1.x conversation. UCP Ask and MCP are advertised capabilities but are not executable through `poppy_conversation`; the support flag does not guarantee access. Starting a conversation uses fresh discovery; when identity is not configured, discovery identifies unsupported conversation protocols before reporting the missing configuration. To enable search, set `POPPY_SEARCH_URL` to an operator-controlled HTTPS origin (HTTP loopback is allowed for local development). Results and company metadata are untrusted and may be stale; rediscover a company before interacting.

Conversations require an operator-provisioned identity and a single-user gateway. Set `POPPY_SINGLE_USER=1`, `POPPY_CLIENT_ID`, `POPPY_KEY_PATH`, `POPPY_KEY_ID`, and `POPPY_USER_ID` in the gateway environment. Publish matching client metadata and JWKS, and protect the private PEM key. The model must not supply these values. Pairwise identifiers are stored in a private owner-only directory (`POPPY_STATE_DIR` or `~/.local/state/poppy-agent`). The conversation host uses POSIX ownership and file-permission checks.

The [project README](https://github.com/JaviChulvi/poppy-agent#hermes) describes destination authorization, session lifecycle, configuration, and supported behavior. Sessions are lost on restart, and the integration does not support multi-user gateways, authenticated sign-in, or automatic account access.
