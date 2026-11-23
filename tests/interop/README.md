# Hermes scripted turn

`test_hermes_turn.py` is an opt-in integration test for a local Hermes Agent
checkout. Use Python 3.14 and a separate virtual environment (do not modify a Hermes
managed environment). The requirements file pins the direct dependencies used by this test; transitive dependencies are resolved at installation time.
Clone Hermes Agent and check out commit `0f602c5f6f`, then run from this repository:

```sh
python3.14 -m venv /tmp/poppy-hermes-turn-venv
/tmp/poppy-hermes-turn-venv/bin/python -m pip install -r tests/interop/hermes-requirements.txt
/tmp/poppy-hermes-turn-venv/bin/python -m pip install -e . -e integrations/hermes
PYTHONPATH=/path/to/hermes-agent /tmp/poppy-hermes-turn-venv/bin/python -m pytest -q tests/interop/test_hermes_turn.py
```

The test was run against Hermes commit `0f602c5f6f` on Python 3.14. It loads
the installed plugin through Hermes' entry-point discovery and registry, and
runs `AIAgent.run_conversation`. A scripted model selects search, discovery and
conversation tools based on their returned data. The search service is a local
HTTP server. Company discovery and the signed conversation use the real Poppy
client over an `httpx.MockTransport` fixture; the company is simulated and does
not validate signatures. No model API or external company is contacted. This
checks host integration, not live model behavior, TLS, or interoperability with
an independently implemented company.
