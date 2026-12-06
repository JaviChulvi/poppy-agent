# poppy-hermes

Separately packaged Hermes plugin for `poppy-agent` (`hermes_agent.plugins` entry point `poppy`).

```bash
python -m pip install . ./integrations/hermes
hermes plugins enable poppy
```

- Set `POPPY_SINGLE_USER=1` only on a single-user gateway (never multi-user).
- Keep `poppy-hermes-identity` and `poppy-hermes-auth` in a private operator terminal isolated from the model and its tools.
- For direct conversations, set `POPPY_TRUSTED_OPERATOR_TERMINAL=1` in **both the single-user gateway and private operator console**, only when model tools are isolated from the console, signing keys, and receipt store.
- Run `poppy-hermes-auth --help` and `poppy-hermes-identity --help` for CLI options.
