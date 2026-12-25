# poppy-hermes

Hermes Agent plugin for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (`hermes_agent.plugins` entry point `poppy`). Supports both `plugins.isolation: in_process` and `plugins.isolation: host`.

## Install and enable

```bash
# Latest release from PyPI
python -m pip install poppy-hermes
hermes plugins enable poppy

# From source (includes unreleased `main` additions such as `init-static`)
python -m pip install . ./integrations/hermes
```

Requires Hermes Agent Manifest v2 / `PluginContext` v2 (`NousResearch/hermes-agent` `main`, post-`v1.0.6`; enable with `hermes plugins enable poppy`; older releases fail closed). Optional wrapper: [`integrations/hermes-plugin/`](https://github.com/JaviChulvi/poppy-agent/tree/main/integrations/hermes-plugin) (`validate` / `doctor`).

## Tools, commands, and CLIs

- **Toolset `poppy`:** `poppy_discover` (zero-config), `poppy_conversation`, `poppy_ask`, `poppy_catalog`, `poppy_api`, `poppy_mcp`, and `poppy_search` (available when `POPPY_SEARCH_URL` is set).
- **Skill & local review commands:** `poppy:known-company`, `/poppy-review`, `/poppy-operation`.
- **Private operator CLIs:** `poppy-hermes-identity` (`init-static`, `enroll`, `status`, `rotate`, `retire`) and `poppy-hermes-auth` (`sign-in`, `direct-sign-in`, `status`, `refresh`, `read`, `mcp-read`, `feedback`, `continue-conversation`, `direct-conversation`, `disconnect`, `cleanup`, `forget`).

## Security rules

- Set `POPPY_SINGLE_USER=1` **only** on a single-user gateway (never multi-user); set per-profile `POPPY_STATE_DIR` in multi-profile mode.
- Keep `poppy-hermes-identity`, `poppy-hermes-auth`, private keys, and `POPPY_STATE_DIR` isolated from model tools.
- Set `POPPY_TRUSTED_OPERATOR_TERMINAL=1` in **both** the single-user gateway and private operator console only when model tools cannot reach the console, keys, or receipt store.

See [docs/quickstart.md](https://github.com/JaviChulvi/poppy-agent/blob/main/docs/quickstart.md) for static/hosted identity setup, all 20 `POPPY_*` variables, and troubleshooting.
