"""Coverage tests for poppy_hermes.identity CLI, direct conversation loop, and key-type validation."""
from __future__ import annotations

import asyncio
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from poppy_hermes import auth, direct, host
from poppy_hermes import identity as identity_cli
from poppy_hermes.continuation import DirectConsoleError

from poppy_agent.identity import IdentityError


def test_identity_cli_status_enroll_rotate_retire_and_errors(monkeypatch, tmp_path, capsys):
    """Cover poppy_hermes.identity.main across all subcommands and error paths."""
    calls: list[tuple[str, object]] = []
    state = {"status": "not_enrolled"}

    class FakeClient:
        def __init__(self, provider, path):
            self.provider = provider
            self.path = path

        def enroll(self, *, invitation=None, ask=False):
            calls.append(("enroll", (self.provider, invitation, ask)))
            state.clear()
            state.update({"provider": self.provider, "status": "active", "user_id": "secret-user"})

        def rotate(self):
            calls.append(("rotate", None))

        def retire(self):
            calls.append(("retire", None))
            state["status"] = "retired"

        def status(self):
            if state.get("status") == "not_enrolled":
                raise IdentityError("identity_not_found")
            if state.get("status") == "broken":
                raise IdentityError("provider_error_500")
            return dict(state)

    monkeypatch.setattr(identity_cli, "HostedIdentityClient", FakeClient)
    monkeypatch.setattr(identity_cli, "_hosted_identity", lambda: FakeClient(None, tmp_path / "id.json"))
    monkeypatch.setattr(identity_cli, "identity_configured", lambda: state.get("status") == "active")
    for var in host._IDENTITY_VARIABLES:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("POPPY_SINGLE_USER", "1")

    # status when not enrolled -> returns 0 with not_enrolled and source=none
    monkeypatch.setattr(sys, "argv", ["poppy-hermes-identity", "status"])
    assert identity_cli.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hosted"] == {"status": "not_enrolled"}
    assert out["this_process"]["source"] == "none"

    # enroll rejects non-tty stdin
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys, "argv", ["poppy-hermes-identity", "enroll", "--provider", "https://id.example"])
    with pytest.raises(SystemExit) as err:
        identity_cli.main()
    assert err.value.code == 2
    capsys.readouterr()

    # enroll on tty succeeds and strips user_id from output
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(identity_cli.getpass, "getpass", lambda _: "inv-code")
    monkeypatch.setattr(sys, "argv", ["poppy-hermes-identity", "enroll", "--provider", "https://id.example", "--ask"])
    assert identity_cli.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert "user_id" not in out["hosted"]
    assert out["hosted"]["status"] == "active"
    assert out["this_process"]["source"] == "hosted"

    # rotate & retire
    monkeypatch.setattr(sys, "argv", ["poppy-hermes-identity", "rotate"])
    assert identity_cli.main() == 0
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["poppy-hermes-identity", "retire"])
    assert identity_cli.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hosted"]["status"] == "retired"

    # non-identity_not_found IdentityError returns 1 and writes to stderr
    state["status"] = "broken"
    monkeypatch.setattr(sys, "argv", ["poppy-hermes-identity", "status"])
    assert identity_cli.main() == 1
    assert "provider_error_500" in capsys.readouterr().err
    assert [c[0] for c in calls] == ["enroll", "rotate", "retire"]


def test_direct_loop_and_run_direct_branches(monkeypatch, capsys):
    """Cover poppy_hermes.direct interactive loop and guard branches."""
    # Guard checks: missing terminal flag, non-tty, missing reference.
    monkeypatch.delenv("POPPY_TRUSTED_OPERATOR_TERMINAL", raising=False)
    with pytest.raises(DirectConsoleError, match="trusted private operator terminal"):
        asyncio.run(direct.run_direct("example.com", "ref"))

    monkeypatch.setenv("POPPY_TRUSTED_OPERATOR_TERMINAL", "1")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with pytest.raises(DirectConsoleError, match="--reference"):
        asyncio.run(direct.run_direct("example.com", ""))

    # Direct interactive _loop: SEND/CLOSE blocked when not ready, then READ -> SEND -> CLOSE.
    class FakePage:
        def __init__(self, *, closed=False, has_more=False, working=False, events=None):
            self.closed = closed
            self.has_more = has_more
            self.working = working
            self._events = events or []

        def model_dump(self, **_kw):
            return {"conversation_id": "child-1", "events": self._events, "closed": self.closed, "has_more": self.has_more, "working": self.working}

    class FakeChild:
        def __init__(self):
            self.sent: list[str] = []
            self.closed_calls = 0
            self.reads = 0
            self.acked = 0

        async def task_coverage(self):
            return {"excluded_tasks": []}

        def approve_task_coverage(self, fn, *, task=None):
            assert fn({"excluded_tasks": []}) is True

        def acknowledge_events(self):
            self.acked += 1

        def export_checkpoint(self):
            return {"version": 1, "conversation_id": "child-1"}

        def export_read_checkpoint(self):
            return {"version": 2, "conversation_id": "child-1"}

        async def read_events(self, **_kw):
            self.reads += 1
            if self.reads == 1:
                return FakePage(closed=False, has_more=False, working=False)
            return FakePage(closed=True, has_more=False, working=False)

        async def send_user(self, text, *, message_id=None):
            self.sent.append(text)
            return FakePage(closed=False, has_more=False, working=False)

        async def close(self, *, request_id=None):
            self.closed_calls += 1

    class FakeReceipt:
        def __init__(self, data):
            self.data = data

        def update(self, data):
            self.data = data

    child = FakeChild()
    receipt = FakeReceipt({"status": "open"})
    prompts = iter(["SEND", "CLOSE", "READ", "SEND", "CLOSE"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))
    monkeypatch.setattr(direct, "_words", lambda: "Operator message")
    asyncio.run(direct._loop(child, receipt, ready=False))
    out = capsys.readouterr().out
    assert "Read the remaining company response first." in out
    assert child.sent == ["Operator message"]
    assert child.closed_calls == 1
    assert receipt.data["status"] == "closed_confirmed"

    # LEAVE exits immediately.
    monkeypatch.setattr("builtins.input", lambda _: "LEAVE")
    asyncio.run(direct._loop(child, FakeReceipt({"status": "open"}), ready=True))

    # run_direct early status exits (unknown, opening without invitation, decline without invitation).
    from poppy_hermes import continuation

    @contextmanager
    def noop_lock(_domain, _ref):
        yield

    def make_claim(initial_data):
        rec = FakeReceipt(initial_data)

        @contextmanager
        def _claim(_domain, _ref):
            yield rec

        return _claim, rec

    monkeypatch.setattr(continuation, "direct_terminal_lock", noop_lock)
    base_parent = {
        "version": 1, "domain": "example.com", "client_id": "https://agent.example/c",
        "issuer": "https://example.com", "endpoint": "https://example.com/conversations",
        "user_id": "u", "account_key": None, "conversation_id": "parent-1",
        "cursor": "c1", "protocol_version": "1.0",
    }

    for status, expected in (
        ("unknown", "Direct conversation status: unknown"),
        ("opening", "The opening outcome is unknown"),
    ):
        claim_fn, _ = make_claim({"kind": "direct", "status": status, "parent_checkpoint": base_parent})
        monkeypatch.setattr(continuation, "claim_direct", claim_fn)
        asyncio.run(direct.run_direct("example.com", "ref-1"))
        assert expected in capsys.readouterr().out

    # DECLINE without invitation marks declined_not_created without sending parent message.
    claim_fn, rec = make_claim({"kind": "direct", "status": "pending", "parent_checkpoint": base_parent, "invitation": None})
    monkeypatch.setattr(continuation, "claim_direct", claim_fn)
    monkeypatch.setattr(direct, "_identity", lambda _d: ("https://agent.example/c", object(), "u", None))

    class FakeParent:
        def __init__(self, *_a, **_kw):
            self.company = SimpleNamespace(organization={"name": "Example", "domain": "example.com"})
            self.domain = "example.com"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        def resume_checkpoint(self, _cp):
            return None

    monkeypatch.setattr(direct, "SignedOutConversation", FakeParent)
    monkeypatch.setattr("builtins.input", lambda _: "DECLINE")
    asyncio.run(direct.run_direct("example.com", "ref-1"))
    assert rec.data["status"] == "declined_not_created"


def test_hermes_rejects_unsupported_private_key_types(monkeypatch, tmp_path, write_private_key):
    """host._identity and auth._unpack reject Ed25519, P-384, and secp256k1 keys."""
    monkeypatch.setenv("POPPY_SINGLE_USER", "1")
    monkeypatch.setenv("POPPY_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("POPPY_CLIENT_ID", "https://agent.example/client.json")
    monkeypatch.setenv("POPPY_KEY_ID", "k1")
    monkeypatch.setenv("POPPY_USER_ID", "u1")

    bad_keys = [
        ("ed25519", ed25519.Ed25519PrivateKey.generate()),
        ("p384", ec.generate_private_key(ec.SECP384R1())),
        ("secp256k1", ec.generate_private_key(ec.SECP256K1())),
    ]
    for label, key in bad_keys:
        pem = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode("ascii")
        key_path = write_private_key(tmp_path, pem, name=f"{label}.pem")
        monkeypatch.setenv("POPPY_KEY_PATH", str(key_path))

        with pytest.raises(ValueError, match="P-256 or RSA"):
            host._identity("example.com")

        with pytest.raises(ValueError, match="Invalid DPoP key"):
            auth._unpack({
                "access_token": "tok",
                "token_type": "DPoP",
                "refresh_token": "ref",
                "scopes": ["read"],
                "grant_scopes": ["read"],
                "expires_in": 60,
                "issuer": "https://issuer.example",
                "client_id": "https://agent.example/client.json",
                "refresh_status": "ready",
                "dpop_key": pem,
            })


def test_hermes_public_modules_export_valid_all():
    """Every public poppy_hermes module exposes every symbol listed in its __all__ at runtime."""
    import importlib
    from pathlib import Path

    pkg_dir = Path(host.__file__).resolve().parent
    for py_file in sorted(pkg_dir.glob("*.py")):
        stem = py_file.stem
        if stem.startswith("_") and stem != "__init__":
            continue
        mod_name = "poppy_hermes" if stem == "__init__" else f"poppy_hermes.{stem}"
        mod = importlib.import_module(mod_name)
        exported = getattr(mod, "__all__", None)
        assert isinstance(exported, list) and exported, f"{mod_name} must define __all__"
        for name in exported:
            assert hasattr(mod, name), f"{mod_name}.__all__ lists missing attribute {name}"


def test_identity_cli_init_static_and_host_compatibility(monkeypatch, tmp_path, capsys):
    """poppy-hermes-identity init-static enforces multi-profile state, preserves user_id, exports absolute paths."""
    state_dir = tmp_path / "hermes-state"
    pub_dir = tmp_path / "public-site"
    monkeypatch.setenv("POPPY_STATE_DIR", str(state_dir))
    for var in host._IDENTITY_VARIABLES:
        monkeypatch.delenv(var, raising=False)

    # 1. Explicit --key-path in multiplexed mode WITHOUT POPPY_STATE_DIR must fail
    monkeypatch.delenv("POPPY_STATE_DIR", raising=False)
    real_is_multiplexed = host._is_multiplexed
    monkeypatch.setattr(host, "_is_multiplexed", lambda: True)
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(pub_dir),
        "--key-path", str(tmp_path / "explicit" / "id.pem"),
    ]) == 1
    assert "POPPY_STATE_DIR is required" in capsys.readouterr().err
    monkeypatch.setattr(host, "_is_multiplexed", real_is_multiplexed)

    # 2. Scoped config raising UnscopedSecretError falls back cleanly (refuses multiplexed without POPPY_STATE_DIR)
    class _UnscopedErr(Exception):
        pass

    fake_secret_scope = SimpleNamespace(
        UnscopedSecretError=_UnscopedErr,
        get_secret=lambda _name: (_ for _ in ()).throw(_UnscopedErr("unscoped")),
        is_multiplex_active=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "agent", SimpleNamespace(secret_scope=fake_secret_scope))
    monkeypatch.setitem(sys.modules, "agent.secret_scope", fake_secret_scope)
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(pub_dir),
        "--key-path", str(tmp_path / "explicit2" / "id.pem"),
    ]) == 1
    assert "POPPY_STATE_DIR is required" in capsys.readouterr().err
    monkeypatch.delitem(sys.modules, "agent.secret_scope", raising=False)
    monkeypatch.delitem(sys.modules, "agent", raising=False)

    # 3. Relative paths are exported as absolute paths and --key-id= is emitted safely
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POPPY_STATE_DIR", "hermes-state")
    rc = identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", "public-site",
        "--key-id=-leading-dash",
    ])
    assert rc == 0
    human_out = capsys.readouterr().out
    assert "PRIVATE KEY" not in human_out
    assert "--key-id=-leading-dash" in human_out
    assert str(state_dir / "identity.pem") in human_out

    # 4. Refuses overwrite without --force
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(pub_dir),
    ]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err

    # 5. --force preserves existing configured POPPY_USER_ID and rejects nonprintable --user-id
    monkeypatch.setenv("POPPY_USER_ID", "stable-user-42")
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(pub_dir),
        "--user-id", "bad\u202euser",
        "--force",
    ]) == 1
    assert "printable" in capsys.readouterr().err

    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(pub_dir),
        "--force",
        "--json",
    ]) == 0
    raw = capsys.readouterr().out
    assert "PRIVATE KEY" not in raw
    payload = json.loads(raw)
    assert payload["env"]["POPPY_USER_ID"] == "stable-user-42"
    assert payload["env"]["POPPY_KEY_PATH"] == str(state_dir / "identity.pem")
    assert payload["env"]["POPPY_STATE_DIR"] == str(state_dir)

    # 6. Generated variables are immediately accepted by poppy_hermes.host._identity
    for env_name, env_val in payload["env"].items():
        monkeypatch.setenv(env_name, env_val)
    client_id, signer, _pairwise, _authorize = host._identity("company.example")
    assert client_id == "https://agent.example/poppy/client.json"
    assert signer.key_id == payload["identity"]["key_id"]

    # 7. POPPY_STATE_DIR inside --out-dir is rejected even when --key-path is outside --out-dir
    outer_pub = tmp_path / "outer-public"
    nested_state = outer_pub / "hermes-private-state"
    nested_state.mkdir(parents=True, mode=0o700)
    nested_state.chmod(0o700)
    separate_key = tmp_path / "separate-keys" / "id.pem"
    monkeypatch.setenv("POPPY_STATE_DIR", str(nested_state))
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(outer_pub),
        "--key-path", str(separate_key),
    ]) == 1
    assert "must not be inside public_dir" in capsys.readouterr().err

    # 7b. POPPY_STATE_DIR containing '..' traversal or leading '~' is rejected before normalization
    monkeypatch.setenv("POPPY_STATE_DIR", str(nested_state / ".." / "hermes-private-state"))
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(outer_pub),
        "--key-path", str(separate_key),
    ]) == 1
    assert "must not contain '..'" in capsys.readouterr().err

    monkeypatch.setenv("POPPY_STATE_DIR", "~/hermes-state")
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(outer_pub),
        "--key-path", str(separate_key),
    ]) == 1
    assert "without leading '~'" in capsys.readouterr().err

    # 8. Non-printable key path emits escaped JSON immediately
    monkeypatch.setenv("POPPY_STATE_DIR", str(state_dir))
    ctrl_key = tmp_path / "ctrl-keys" / "k\x1b.pem"
    assert identity_cli.main([
        "init-static",
        "--client-id", "https://agent.example/ctrl/client.json",
        "--out-dir", str(tmp_path / "ctrl-pub"),
        "--key-path", str(ctrl_key),
    ]) == 0
    ctrl_out = capsys.readouterr().out
    assert "\x1b" not in ctrl_out
    ctrl_parsed = json.loads(ctrl_out.split("\n", 1)[1])
    assert ctrl_parsed["identity"]["client_id"] == "https://agent.example/ctrl/client.json"
