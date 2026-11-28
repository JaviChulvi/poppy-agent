# poppy-hermes

A separately packaged Hermes plugin for the community [Poppy Python SDK](https://github.com/JaviChulvi/poppy-agent). It provides tools to discover known companies, search an operator-configured index, and conduct signed-out conversations. It is not an official Poppy implementation.

Neither distribution has been published to PyPI yet. From a checkout, install both packages in the Python environment used by Hermes, enable the plugin, and restart Hermes:

```bash
python -m pip install . ./integrations/hermes
hermes plugins enable poppy
```

Use a Hermes version that supports the `hermes_agent.plugins` entry-point group. If a previous directory plugin is installed at `~/.hermes/plugins/poppy`, directory plugins take precedence over entry points; confirm that directory contains only the previous Poppy plugin before removing it.

Discovery works for a known domain without an index. It reports advertised protocols, descriptions and extensions separately from whether this SDK supports a signed-out Poppy 1.x conversation. UCP Ask and MCP are advertised capabilities but are not executable through `poppy_conversation`; the support flag does not guarantee access. Starting a conversation uses fresh discovery; when identity is not configured, discovery identifies unsupported conversation protocols before reporting the missing configuration. To enable search, set `POPPY_SEARCH_URL` to an operator-controlled HTTPS origin (HTTP loopback is allowed for local development). Results and company metadata are untrusted and may be stale; rediscover a company before interacting.

Conversations require an operator-provisioned identity and a single-user gateway. Set `POPPY_SINGLE_USER=1`, `POPPY_CLIENT_ID`, `POPPY_KEY_PATH`, `POPPY_KEY_ID`, and `POPPY_USER_ID` in the gateway environment. Publish matching client metadata and JWKS, and protect the private PEM key. The model must not supply these values. Pairwise identifiers are stored in a private owner-only directory (`POPPY_STATE_DIR` or `~/.local/state/poppy-agent`). The conversation host uses POSIX ownership and file-permission checks.

For device sign-in, an operator can run `poppy-hermes-auth sign-in example.com --scope orders:read` from a private interactive terminal using the same identity environment. The command displays the company's name, verification URL and user code directly in the terminal and waits for approval. Use `poppy-hermes-auth status example.com`, `refresh example.com`, or `disconnect example.com` to manage that credential. Credentials and the DPoP key are stored in the owner-only state directory, scoped to the configured user, company domain and client; protect and back up that directory. Sign-in is not exposed as a model tool. Setting `POPPY_AUTH_DESTINATIONS` to `company.example=issuer.example` enables an explicit OAuth endpoint policy when configured. A lost refresh response is marked unknown and requires a new sign-in after resolving the old credential. This stores credentials only; conversations and API calls remain signed out until a separate signed-in integration is available.

If the issuer changes or is unreachable, `poppy-hermes-auth forget example.com` asks for explicit confirmation and deletes the local credential without contacting an issuer. It does not establish remote revocation; revoke access with the company separately if needed.

The [project README](https://github.com/JaviChulvi/poppy-agent#hermes) describes destination authorization, session lifecycle, configuration, and supported behavior. Sessions are lost on restart, and the integration does not support multi-user gateways, authenticated sign-in, or automatic account access.

`poppy_mcp` supports advertised signed-out MCP servers using handshake versions 2025-06-18 and 2025-11-25. `prepare` returns task coverage for review; `list` negotiates and returns one page, and `call` invokes only a previously listed tool allowed by the operator. Configure `POPPY_MCP_READ_ONLY` as JSON mapping exact requested company domains to exact advertised endpoint URLs and lists of tool names, for example `{"example.com":{"https://example.com/mcp":["business_info"]}}`. Bind only tools independently verified to be read-only; descriptions and annotations are company claims and do not grant permission. `POPPY_API_DESTINATIONS` controls cross-host destinations as for OpenAPI. Sessions are in memory and capped at 32; `discard` requests termination of any server-assigned MCP session and releases local resources after success. If termination fails, retry `discard` or use `release_local` to free local resources without confirming remote termination. MCP 2026-07-28 and authenticated calls are not supported.

Pass the user-requested `task` to `prepare`. Hermes must compare that task with the returned exclusions, including conditions, before a call and report an applicable exclusion and alternative. This model-assisted judgment does not authorize a tool; the operator's exact endpoint/tool binding is the separate permission gate. Hosts using the Python SDK can implement a stricter per-task `authorize_tool` callback that closes over the task and returned coverage.
