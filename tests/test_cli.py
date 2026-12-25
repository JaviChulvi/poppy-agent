"""Unit and integration tests for static identity helpers, poppy CLI, and runnable examples."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import load_pem_private_key

import poppy_agent
import poppy_agent.cli as cli_module
import poppy_agent.identity as identity_module
import poppy_agent.oauth as oauth_module
import poppy_agent.openapi as openapi_module
import poppy_agent.session as session_module
from poppy_agent import DiscoveryError, DiscoveryResult, __version__
from poppy_agent._ask_result import _TOKEN as _ASK_TOKEN
from poppy_agent.ask import AskAnswer, AskContinuation
from poppy_agent.conversation import EventPage, OutcomeUnknown, Signer
from poppy_agent.identity import create_static_identity, read_private_key_bytes
from poppy_agent.oauth import DirectSignIn, OAuthError, Tokens

from .interop._conformance_company import ConformanceTLSServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_example_module(filename: str):
    path = REPO_ROOT / "examples" / filename
    if not path.is_file():
        pytest.skip(f"example file not present in isolated install: {filename}")
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_create_static_identity_es256_ps384_and_umask(tmp_path: Path):
    old_umask = os.umask(0o077)
    try:
        key_dir = tmp_path / "private-state"
        pub_dir = tmp_path / "public-es256"
        result = create_static_identity(
            "https://agent.example/poppy/client.json",
            key_path=key_dir / "identity.pem",
            public_dir=pub_dir,
        )
    finally:
        os.umask(old_umask)

    assert result["algorithm"] == "ES256"
    assert result["jwks_uri"] == "https://agent.example/poppy/jwks.json"
    assert (key_dir.stat().st_mode & 0o777) == 0o700
    assert ((key_dir / "identity.pem").stat().st_mode & 0o777) == 0o600
    # Explicit fchmod guarantees readable 0644 public JSON even under umask 0077
    assert ((pub_dir / "client.json").stat().st_mode & 0o777) == 0o644
    assert ((pub_dir / "jwks.json").stat().st_mode & 0o777) == 0o644

    client_doc = json.loads((pub_dir / "client.json").read_text(encoding="utf-8"))
    jwks_doc = json.loads((pub_dir / "jwks.json").read_text(encoding="utf-8"))
    assert client_doc["client_id"] == "https://agent.example/poppy/client.json"
    assert client_doc["jwks_uri"] == "https://agent.example/poppy/jwks.json"
    assert client_doc["token_endpoint_auth_method"] == "private_key_jwt"
    assert client_doc["redirect_uris"] == ["http://127.0.0.1/callback"]
    assert len(jwks_doc["keys"]) == 1
    jwk = jwks_doc["keys"][0]
    assert jwk["kty"] == "EC" and jwk["crv"] == "P-256" and jwk["alg"] == "ES256"
    assert jwk["kid"] == result["key_id"]
    assert "d" not in jwk

    # Key loads via read_private_key_bytes and signs with Signer
    loaded = load_pem_private_key(read_private_key_bytes(key_dir / "identity.pem"), password=None)
    assert isinstance(loaded, ec.EllipticCurvePrivateKey)
    delegation = Signer(loaded, result["key_id"]).delegate(result["client_id"])
    assert delegation.token.count(".") == 2

    # PS384 RSA support + explicit same-domain jwks_uri + explicit key_id + custom redirects
    rsa_pub = tmp_path / "public-rsa"
    rsa_res = create_static_identity(
        "https://agent.example/id",
        jwks_uri="https://agent.example/keys.json",
        key_path=key_dir / "rsa.pem",
        public_dir=rsa_pub,
        key_id="-rsa-key-1",
        algorithm="PS384",
        redirect_uris=("https://agent.example/cb", "http://[::1]/callback"),
    )
    assert rsa_res["algorithm"] == "PS384"
    assert rsa_res["key_id"] == "-rsa-key-1"
    rsa_jwk = json.loads((rsa_pub / "jwks.json").read_text(encoding="utf-8"))["keys"][0]
    assert rsa_jwk["kty"] == "RSA" and rsa_jwk["alg"] == "PS384" and rsa_jwk["kid"] == "-rsa-key-1"
    assert "d" not in rsa_jwk


def test_create_static_identity_safety_symlinks_and_rollback(monkeypatch, tmp_path: Path):
    key_dir = tmp_path / "priv"
    pub_dir = tmp_path / "pub"
    first = create_static_identity(
        "https://agent.example/client.json",
        key_path=key_dir / "id.pem",
        public_dir=pub_dir,
    )
    orig_pem = (key_dir / "id.pem").read_bytes()
    orig_jwks = (pub_dir / "jwks.json").read_bytes()
    orig_client = (pub_dir / "client.json").read_bytes()

    # Refuses overwrite without force=True and leaves files untouched
    with pytest.raises(FileExistsError):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "id.pem",
            public_dir=pub_dir,
        )
    assert (key_dir / "id.pem").read_bytes() == orig_pem

    # Forced replacement rollback: if installing the 3rd file fails, existing identity is restored intact
    real_replace = os.replace
    replace_calls = 0

    def failing_replace(src, dst, **kwargs):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 3:
            raise OSError("simulated disk full during client.json replace")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(identity_module.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated disk full"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "id.pem",
            public_dir=pub_dir,
            force=True,
        )
    monkeypatch.setattr(identity_module.os, "replace", real_replace)
    assert (key_dir / "id.pem").read_bytes() == orig_pem
    assert (pub_dir / "jwks.json").read_bytes() == orig_jwks
    assert (pub_dir / "client.json").read_bytes() == orig_client
    assert not [p for p in key_dir.iterdir() if p.name.startswith(".")]
    assert not [p for p in pub_dir.iterdir() if p.name.startswith(".")]

    # Rollback failure itself is reported (not silently suppressed) and preserves the backup file
    rb_calls = 0

    def failing_install_and_restore(src, dst, **kwargs):
        nonlocal rb_calls
        rb_calls += 1
        if rb_calls == 2:
            raise OSError("install boom")
        if rb_calls == 3:
            raise OSError("restore boom")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(identity_module.os, "replace", failing_install_and_restore)
    with pytest.raises(OSError, match=r"rollback errors:.*preserved backups:"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "id.pem",
            public_dir=pub_dir,
            force=True,
        )
    monkeypatch.setattr(identity_module.os, "replace", real_replace)
    preserved = [p for p in key_dir.iterdir() if p.name.startswith(".poppy-bak-")]
    assert len(preserved) == 1
    assert preserved[0].read_bytes() == orig_pem
    preserved[0].unlink()
    (key_dir / "id.pem").write_bytes(orig_pem)
    (key_dir / "id.pem").chmod(0o600)

    # Non-force rollback: if os.link fails mid-way, zero files or temps remain
    fresh_key_dir = tmp_path / "fresh_priv"
    fresh_pub_dir = tmp_path / "fresh_pub"
    real_link = os.link
    link_calls = 0

    def failing_link(src, dst, **kwargs):
        nonlocal link_calls
        assert kwargs.get("follow_symlinks") is False
        link_calls += 1
        if link_calls == 2:
            raise OSError("simulated link failure")
        return real_link(src, dst, **kwargs)

    monkeypatch.setattr(identity_module.os, "link", failing_link)
    with pytest.raises(OSError, match="simulated link failure"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=fresh_key_dir / "id.pem",
            public_dir=fresh_pub_dir,
        )
    monkeypatch.setattr(identity_module.os, "link", real_link)
    assert list(fresh_key_dir.iterdir()) == []
    assert list(fresh_pub_dir.iterdir()) == []

    # Normal force=True replaces cleanly with a fresh key and leaves no temps/backups
    second = create_static_identity(
        "https://agent.example/client.json",
        key_path=key_dir / "id.pem",
        public_dir=pub_dir,
        force=True,
    )
    assert second["key_id"] != first["key_id"]
    assert ((key_dir / "id.pem").stat().st_mode & 0o777) == 0o600
    assert not [p for p in key_dir.iterdir() if p.name.startswith(".")]
    assert not [p for p in pub_dir.iterdir() if p.name.startswith(".")]

    # Refuses key inside public_dir or a subdirectory of public_dir (inode check)
    with pytest.raises(ValueError, match="must not be inside public_dir"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=pub_dir / "nested" / "id.pem",
            public_dir=pub_dir,
            force=True,
        )

    # Refuses intermediate symlink unconditionally via descriptor walk (even as root)
    real_sub = tmp_path / "real_sub"
    real_sub.mkdir(mode=0o700)
    real_sub.chmod(0o700)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_sub)
    with pytest.raises(ValueError, match="symlink"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=sym_parent / "sub" / "id.pem",
            public_dir=tmp_path / "pub_sym",
        )
    # read_private_key_bytes also rejects intermediate symlinks
    nested_real = real_sub / "deep"
    nested_real.mkdir(mode=0o700)
    nested_real.chmod(0o700)
    (nested_real / "k.pem").write_bytes(orig_pem)
    (nested_real / "k.pem").chmod(0o600)
    with pytest.raises(OSError):
        read_private_key_bytes(sym_parent / "deep" / "k.pem")

    # Post-install backup cleanup failure preserves the installed identity and reports cleanup_warnings
    real_unlink = os.unlink

    def fail_backup_unlink(path, **kwargs):
        if isinstance(path, str) and path.startswith(".poppy-bak-"):
            raise OSError("simulated backup unlink permission error")
        return real_unlink(path, **kwargs)

    monkeypatch.setattr(identity_module.os, "unlink", fail_backup_unlink)
    cleanup_res = create_static_identity(
        "https://agent.example/client.json",
        key_path=key_dir / "id.pem",
        public_dir=pub_dir,
        force=True,
    )
    monkeypatch.setattr(identity_module.os, "unlink", real_unlink)
    assert cleanup_res.get("cleanup_warnings")
    assert any(".poppy-bak-" in w for w in cleanup_res["cleanup_warnings"])
    assert json.loads((pub_dir / "jwks.json").read_text(encoding="utf-8"))["keys"][0]["kid"] == cleanup_res["key_id"]
    for leftover in list(key_dir.glob(".poppy-bak-*")) + list(pub_dir.glob(".poppy-bak-*")):
        leftover.unlink()

    # Rejects raw '..' path components and empty public_dir/key_path before normalization
    with pytest.raises(ValueError, match="invalid"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "sub" / ".." / "id.pem",
            public_dir=tmp_path / "pub_dotdot",
        )
    with pytest.raises(ValueError, match="public_dir path is invalid"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "empty_pub.pem",
            public_dir="",
        )
    with pytest.raises(ValueError, match="Private key path is invalid"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path="",
            public_dir=tmp_path / "pub_empty_key",
        )
    with pytest.raises(ValueError, match="sequence of directory paths"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=key_dir / "bad_pdirs.pem",
            public_dir=tmp_path / "pub_bad_pdirs",
            private_dirs="db",
        )

    # Refuses pre-existing group/world-accessible parent directory (e.g. 0755)
    loose_dir = tmp_path / "loose"
    loose_dir.mkdir(mode=0o755)
    loose_dir.chmod(0o755)
    with pytest.raises(ValueError, match="group or other permissions"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=loose_dir / "id.pem",
            public_dir=tmp_path / "pub2",
        )

    # Refuses symlink target even with force=True
    sym_dir = tmp_path / "sympriv"
    sym_dir.mkdir(mode=0o700)
    sym_dir.chmod(0o700)
    target = tmp_path / "decoy.pem"
    target.write_text("decoy", encoding="utf-8")
    (sym_dir / "id.pem").symlink_to(target)
    with pytest.raises(ValueError, match="non-regular"):
        create_static_identity(
            "https://agent.example/client.json",
            key_path=sym_dir / "id.pem",
            public_dir=tmp_path / "pub3",
            force=True,
        )

    # Validation: cross-domain JWKS, normalized-identical URLs, empty delimiters, backslashes, nonprintable name, redirects
    with pytest.raises(ValueError, match="same domain"):
        create_static_identity(
            "https://agent.example/client.json",
            jwks_uri="https://other.example/jwks.json",
            key_path=key_dir / "k1.pem",
            public_dir=tmp_path / "pub4",
        )
    with pytest.raises(ValueError, match="differ from client_id"):
        create_static_identity(
            "https://agent.example/client.json",
            jwks_uri="https://AGENT.example:443/client.json",
            key_path=key_dir / "k1b.pem",
            public_dir=tmp_path / "pub4b",
        )
    for bad_url in (
        "https://agent.example/client.json?",
        "https://agent.example/client.json#",
        "https://agent.example/a\\client.json",
        "https://agent.example/metadata/../client.json",
    ):
        with pytest.raises(ValueError, match=r"HTTPS URL|dot path"):
            create_static_identity(
                bad_url,
                jwks_uri="https://agent.example/jwks.json",
                key_path=key_dir / "k2.pem",
                public_dir=tmp_path / "pub5",
            )
    with pytest.raises(ValueError, match="printable"):
        create_static_identity(
            "https://agent.example/client.json",
            client_name="Agent \u202e evil",
            key_path=key_dir / "k3.pem",
            public_dir=tmp_path / "pub6",
        )
    for bad_redirect in (
        "https://other.example/cb",
        "https://agent.example./cb",
        "http://127.0.0.1/cb?state=abc",
        "http://127.0.0.1/cb#",
        "http://127.0.0.1/cb\\x",
        "http://example.com/cb",
    ):
        with pytest.raises(ValueError):
            create_static_identity(
                "https://agent.example/client.json",
                key_path=key_dir / "k4.pem",
                public_dir=tmp_path / "pub7",
                redirect_uris=(bad_redirect,),
            )


def test_cli_version_and_discover(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_module.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    fake_company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop\x1b[31mEvil\nCo", "domain": "shop.example"},
        interfaces={"agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conv"}]}},
        document={
            "extensions": {"operations": [{"version": "3"}], "ucp": {"version": "1"}},
            "auth": {"scopes": {"orders:read": "Read orders"}},
        },
        identifier="https://shop.example",
        issuer_metadata={
            "issuer": "https://shop.example",
            "grant_types_supported": [
                "authorization_code",
                "urn:ietf:params:oauth:grant-type:device_code",
            ],
            "authorization_endpoint": "https://shop.example/authorize",
            "pushed_authorization_request_endpoint": "https://shop.example/par",
            "device_authorization_endpoint": "https://shop.example/device",
            "token_endpoint": "https://shop.example/token",
            "scopes_supported": ["orders:read"],
        },
    )

    async def fake_discover(domain: str, **_kwargs: Any) -> DiscoveryResult:
        assert domain == "shop.example"
        return fake_company

    async def fake_ucp(_domain: str, **_kwargs: Any) -> dict[str, Any]:
        return {"ucp": {"services": {"dev.ucp.shopping": {}}}}

    monkeypatch.setattr(cli_module, "discover_async", fake_discover)
    monkeypatch.setattr(cli_module, "discover_ucp_async", fake_ucp)

    assert cli_module.main(["discover", "shop.example", "--ucp"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "\\u001b" in out
    assert "Protocol:     1.0" in out
    assert "Extensions:   operations@3, ucp@1" in out
    assert "Sign-in:      direct (PAR), device" in out
    assert "orders:read" in out
    assert "UCP services: dev.ucp.shopping" in out

    # require_pushed_authorization_requests=True without PAR endpoint excludes Direct Sign-In
    par_missing_issuer = dict(fake_company.issuer_metadata or {})
    par_missing_issuer.pop("pushed_authorization_request_endpoint", None)
    par_missing_issuer["require_pushed_authorization_requests"] = True
    par_missing_company = DiscoveryResult(**{**fake_company.to_dict(), "issuer_metadata": par_missing_issuer})

    async def fake_discover_par_missing(_domain: str, **_kwargs: Any) -> DiscoveryResult:
        return par_missing_company

    monkeypatch.setattr(cli_module, "discover_async", fake_discover_par_missing)
    assert cli_module.main(["discover", "shop.example", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sign_in"]["flows"] == ["device"]

    # dpop_signing_alg_values_supported without ES256 hides both flows
    bad_dpop_issuer = {**(fake_company.issuer_metadata or {}), "dpop_signing_alg_values_supported": ["RS256"]}
    bad_dpop_company = DiscoveryResult(**{**fake_company.to_dict(), "issuer_metadata": bad_dpop_issuer})

    async def fake_discover_bad_dpop(_domain: str, **_kwargs: Any) -> DiscoveryResult:
        return bad_dpop_company

    monkeypatch.setattr(cli_module, "discover_async", fake_discover_bad_dpop)
    assert cli_module.main(["discover", "shop.example", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sign_in"]["flows"] == []

    # auth.disabled hides sign-in flows even when endpoints are present
    disabled_company = DiscoveryResult(**{**fake_company.to_dict(), "document": {"auth": {"disabled": True}}})

    async def fake_discover_disabled(_domain: str, **_kwargs: Any) -> DiscoveryResult:
        return disabled_company

    monkeypatch.setattr(cli_module, "discover_async", fake_discover_disabled)
    assert cli_module.main(["discover", "shop.example", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sign_in"]["flows"] == []

    async def boom(_domain: str, **_kwargs: Any) -> DiscoveryResult:
        raise DiscoveryError("not_found", "No Poppy\x1b[31m doc")

    monkeypatch.setattr(cli_module, "discover_async", boom)
    assert cli_module.main(["discover", "missing.example"]) == 1
    err = capsys.readouterr().err
    assert "\x1b" not in err and "No Poppy" in err


def test_cli_init_and_verify_identity_comprehensive(monkeypatch, tmp_path: Path, capsys, rsa_identity_key):
    # 1. ES256 init-identity + verify-identity (including leading-dash kid formatting)
    key_path = tmp_path / "state" / "identity.pem"
    pub_dir = tmp_path / "public"
    rc = cli_module.main([
        "init-identity",
        "--client-id", "https://agent.example/poppy/client.json",
        "--out-dir", str(pub_dir),
        "--key-path", str(key_path),
        "--key-id=-dash-kid",
    ])
    assert rc == 0
    human_out = capsys.readouterr().out
    assert "PRIVATE KEY" not in human_out
    assert "--key-id=-dash-kid" in human_out

    # Non-printable path emits escaped JSON immediately (no broken rerun instruction)
    ctrl_key_path = tmp_path / "ctrl-state" / "bad\x1bkey.pem"
    ctrl_pub_dir = tmp_path / "ctrl-pub"
    assert cli_module.main([
        "init-identity",
        "--client-id", "https://agent.example/ctrl/client.json",
        "--out-dir", str(ctrl_pub_dir),
        "--key-path", str(ctrl_key_path),
    ]) == 0
    ctrl_out = capsys.readouterr().out
    assert "\x1b" not in ctrl_out
    ctrl_json = json.loads(ctrl_out.split("\n", 1)[1])
    assert ctrl_json["client_id"] == "https://agent.example/ctrl/client.json"

    client_doc = json.loads((pub_dir / "client.json").read_text(encoding="utf-8"))
    jwks_doc = json.loads((pub_dir / "jwks.json").read_text(encoding="utf-8"))

    # 2. RSA PS384 init + matching & mismatched RSA verification
    rsa_key_path = tmp_path / "state" / "rsa.pem"
    rsa_pub_dir = tmp_path / "public-rsa"
    assert cli_module.main([
        "init-identity",
        "--client-id", "https://agent.example/rsa/client.json",
        "--out-dir", str(rsa_pub_dir),
        "--key-path", str(rsa_key_path),
        "--alg", "PS384",
        "--json",
    ]) == 0
    rsa_created = json.loads(capsys.readouterr().out)
    rsa_client_doc = json.loads((rsa_pub_dir / "client.json").read_text(encoding="utf-8"))
    rsa_jwks_doc = json.loads((rsa_pub_dir / "jwks.json").read_text(encoding="utf-8"))

    active_client = client_doc
    active_jwks = jwks_doc
    jwks_fetch_count = 0

    async def fake_fetch_client_metadata(url: str, **_kwargs: Any) -> dict[str, Any]:
        assert url == active_client["client_id"]
        return active_client

    class _DummyClient:
        async def __aenter__(self) -> Any:
            return SimpleNamespace()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    async def fake_fetch(_http: Any, url: str, _auth: Any) -> tuple[dict[str, Any], str]:
        nonlocal jwks_fetch_count
        jwks_fetch_count += 1
        return active_jwks, url

    monkeypatch.setattr(cli_module, "fetch_client_metadata", fake_fetch_client_metadata)
    monkeypatch.setattr(cli_module, "_safe_client", _DummyClient)
    monkeypatch.setattr(cli_module, "_fetch", fake_fetch)

    # Matching ES256 succeeds
    assert cli_module.main([
        "verify-identity",
        client_doc["client_id"],
        "--key-path", str(key_path),
        "--key-id=-dash-kid",
        "--json",
    ]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["verified"] is True and verified["matched_alg"] == "ES256"

    # Matching RSA succeeds
    active_client, active_jwks = rsa_client_doc, rsa_jwks_doc
    assert cli_module.main([
        "verify-identity",
        rsa_client_doc["client_id"],
        "--key-path", str(rsa_key_path),
        "--json",
    ]) == 0
    rsa_ver = json.loads(capsys.readouterr().out)
    assert rsa_ver["verified"] is True and rsa_ver["matched_alg"] == "PS384" and rsa_ver["matched_kid"] == rsa_created["key_id"]

    # Different RSA key fails
    other_rsa_path = tmp_path / "state" / "other_rsa.pem"
    other_rsa_path.write_bytes(
        rsa_identity_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    other_rsa_path.chmod(0o600)
    assert cli_module.main(["verify-identity", rsa_client_doc["client_id"], "--key-path", str(other_rsa_path)]) == 1
    assert "did not match" in capsys.readouterr().err

    # Encrypted PEM key fails cleanly (no uncaught TypeError traceback)
    enc_path = tmp_path / "state" / "encrypted.pem"
    enc_path.write_bytes(
        ec.generate_private_key(ec.SECP256R1()).private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(b"secret-passphrase"),
        )
    )
    enc_path.chmod(0o600)
    active_client, active_jwks = client_doc, jwks_doc
    assert cli_module.main(["verify-identity", client_doc["client_id"], "--key-path", str(enc_path)]) == 1
    assert "unencrypted PEM" in capsys.readouterr().err

    # Cross-domain JWKS rejected BEFORE fetching JWKS
    jwks_fetch_count = 0
    active_client = {**client_doc, "jwks_uri": "https://other.example/jwks.json"}
    assert cli_module.main(["verify-identity", client_doc["client_id"]]) == 1
    assert "same domain" in capsys.readouterr().err
    assert jwks_fetch_count == 0

    # Inline jwks rejected
    active_client = {**client_doc, "jwks": jwks_doc}
    assert cli_module.main(["verify-identity", client_doc["client_id"]]) == 1
    assert "inline jwks" in capsys.readouterr().err

    # Invalid published redirect URI rejected
    active_client = {**client_doc, "redirect_uris": ["https://evil.example/cb"]}
    assert cli_module.main(["verify-identity", client_doc["client_id"]]) == 1
    assert "match client_id host" in capsys.readouterr().err

    # Invalid --key-id rejected consistently
    active_client = client_doc
    assert cli_module.main(["verify-identity", client_doc["client_id"], "--key-id", ""]) == 1
    assert "key_id" in capsys.readouterr().err

    # Noncanonical base64url (non-zero trailing unused bits on 32-byte x coordinate)
    orig_x = jwks_doc["keys"][0]["x"]
    # Flip LSB of last base64url char (32 bytes = 256 bits; 43 chars = 258 bits -> bottom 2 bits are unused)
    b64_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    noncanon_x = orig_x[:-1] + b64_alphabet[b64_alphabet.index(orig_x[-1]) ^ 1]

    # Malformed / unusable / null / contradictory JWKS cases rejected across all modes
    bad_jwks_cases = [
        ({"keys": [{}]}, "kid"),
        ({"keys": [{"kid": "only-kid"}]}, "key type"),
        ({"keys": [{**jwks_doc["keys"][0], "d": "secret"}]}, "private key parameters"),
        ({"keys": [{**jwks_doc["keys"][0], "x": noncanon_x}]}, "Non-canonical base64url"),
        ({"keys": [{**jwks_doc["keys"][0], "x": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}]}, "curve point"),
        ({"keys": [{**jwks_doc["keys"][0], "use": None}]}, "Unsupported JWK 'use'"),
        ({"keys": [{**jwks_doc["keys"][0], "key_ops": None}]}, "JWK 'key_ops'"),
        ({"keys": [{**jwks_doc["keys"][0], "alg": None}]}, "JWK 'alg'"),
        ({"keys": [{**jwks_doc["keys"][0], "key_ops": ["encrypt"]}]}, "conflicts"),
        ({"keys": [{**jwks_doc["keys"][0], "use": "enc", "key_ops": ["verify"]}, jwks_doc["keys"][0]]}, "use=enc"),
        ({"keys": [{**jwks_doc["keys"][0], "use": "sig", "key_ops": ["sign"]}]}, "no valid Poppy signing keys"),
        ({"keys": [jwks_doc["keys"][0], jwks_doc["keys"][0]]}, "duplicate key ID"),
        ({"keys": [{**rsa_jwks_doc["keys"][0], "e": "AQ"}]}, "exponent"),
    ]
    for bad_jwks, expected_msg in bad_jwks_cases:
        active_jwks = bad_jwks
        assert cli_module.main(["verify-identity", client_doc["client_id"]]) == 1
        err_text = capsys.readouterr().err
        assert expected_msg in err_text, f"Expected {expected_msg!r} in {err_text!r} for {bad_jwks!r}"

    # Loose private key permissions fail verify-identity
    active_jwks = jwks_doc
    key_path.chmod(0o644)
    assert cli_module.main(["verify-identity", client_doc["client_id"], "--key-path", str(key_path)]) == 1
    assert "not private" in capsys.readouterr().err
    key_path.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_verify_identity_real_transport_public_address_and_redirect_rejection(monkeypatch, tmp_path: Path, capsys):
    """Exercise verify-identity through real SDK _fetch/_safe_client (public-IP + no-redirect checks)."""
    assert cli_module.main(["verify-identity", "https://127.0.0.1/client.json"]) == 1
    err = capsys.readouterr().err
    assert "non-public" in err or "public address" in err

    identity_key = ec.generate_private_key(ec.SECP256R1())
    server = ConformanceTLSServer(tmp_path, identity_key, "k-real")
    seen_paths: list[str] = []
    orig_route = server._route

    def redirect_jwks(host, method, path, query, headers, body):
        if host == "agent.example":
            seen_paths.append(path)
            if path == "/jwks.json":
                return 302, {"Location": "https://agent.example/other.json"}, b""
        return orig_route(host, method, path, query, headers, body)

    monkeypatch.setattr(server, "_route", redirect_jwks)

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", server.make_client)
    monkeypatch.setattr(oauth_module, "_safe_client", server.make_client)
    monkeypatch.setattr(cli_module, "_safe_client", server.make_client)

    async def run_check():
        await server.start()
        try:
            with pytest.raises(DiscoveryError) as exc:
                await cli_module._verify_identity("https://agent.example/client.json")
            assert exc.value.code == "invalid_redirect"
        finally:
            await server.close()

    asyncio.run(run_check())
    assert seen_paths == ["/client.json", "/jwks.json"]


def test_runnable_examples_coverage(monkeypatch, tmp_path: Path, capsys):
    """Exercise local_conversation_demo (TLS subprocess), discover_company (mocked), and authenticated_tools_recipe (real TLS for OAuth/OpenAPI/MCP + targeted mocks for UCP/OutcomeUnknown)."""
    # 1. Offline TLS local_conversation_demo.py subprocess execution
    demo = REPO_ROOT / "examples" / "local_conversation_demo.py"
    if not demo.is_file():
        pytest.skip("examples directory not present in isolated install")
    demo_proc = subprocess.run([sys.executable, str(demo)], capture_output=True, text=True, timeout=30, check=False)
    assert demo_proc.returncode == 0, demo_proc.stderr
    assert "Operation approved on server: True" in demo_proc.stdout
    assert "Conversation closed cleanly: True" in demo_proc.stdout

    # 2. examples/discover_company.py execution (sanitization + output)
    discover_mod = _load_example_module("discover_company.py")
    fake_company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Demo\x1b[31mCo", "domain": "shop.example"},
        interfaces={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}]},
        document={"auth": {"scopes": {"orders:read": "Read orders"}}},
        identifier="https://shop.example",
        issuer_metadata={"issuer": "https://shop.example", "scopes_supported": ["orders:read"]},
    )

    async def _mock_disc(_domain: str, **_kw: Any) -> DiscoveryResult:
        return fake_company

    monkeypatch.setattr(discover_mod, "discover_async", _mock_disc)
    assert asyncio.run(discover_mod.run("shop.example", include_ucp=False, as_json=False)) == 0
    disc_out = capsys.readouterr().out
    assert "\x1b" not in disc_out and "orders:read" in disc_out

    # 3. examples/authenticated_tools_recipe.py exercised against real ConformanceTLSServer
    recipe = _load_example_module("authenticated_tools_recipe.py")
    identity_key = ec.generate_private_key(ec.SECP256R1())
    server = ConformanceTLSServer(tmp_path, identity_key, "k-recipe")

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", server.make_client)
    monkeypatch.setattr(session_module, "_safe_client", server.make_client)
    monkeypatch.setattr(oauth_module, "_safe_client", server.make_client)
    monkeypatch.setattr(openapi_module, "_safe_client", server.make_client)

    client_id = "https://agent.example/client.json"
    signer = Signer(identity_key, "k-recipe")
    allow_all = lambda _url: True

    # Isolated time proxy on oauth_module only (never touches global time.monotonic / asyncio clock)
    clock = [time.monotonic()]
    monkeypatch.setattr(oauth_module, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock[0]))

    async def advance_sleep(seconds: float) -> None:
        clock[0] += max(seconds, 0.0)

    def _serialize_tokens(tok: Tokens, status_override: str | None) -> str:
        return json.dumps({
            "access_token": tok.access_token,
            "token_type": tok.token_type,
            "refresh_token": tok.refresh_token,
            "scopes": sorted(tok.scopes),
            "grant_scopes": sorted(tok.grant_scopes),
            "expires_in": tok.expires_in,
            "issuer": tok.issuer,
            "client_id": tok.client_id,
            "refresh_status": status_override if status_override is not None else tok.refresh_status,
            "resource": tok.resource,
            "user_id": tok.user_id,
            "offline_access_granted": tok.offline_access_granted,
            "dpop_key": tok.dpop_key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            ).decode("ascii") if tok.dpop_key else None,
        })

    def _deserialize_tokens(raw_json: str) -> Tokens:
        d = json.loads(raw_json)
        dpop_key = load_pem_private_key(d["dpop_key"].encode("ascii"), password=None) if d["dpop_key"] else None
        assert dpop_key is None or isinstance(dpop_key, ec.EllipticCurvePrivateKey)
        return Tokens(
            d["access_token"], d["token_type"], d["refresh_token"],
            frozenset(d["scopes"]), dpop_key, d["expires_in"],
            frozenset(d["grant_scopes"]), d["issuer"], d["client_id"],
            d["refresh_status"], resource=d["resource"], user_id=d["user_id"],
            offline_access_granted=d["offline_access_granted"],
        )

    async def exercise_recipe():
        await server.start()
        try:
            company = await poppy_agent.discover_async("company-a.example", authorize_url=allow_all)

            dev_tokens = await recipe.sign_in_with_device_flow(
                company,
                client_id=client_id,
                signer=signer,
                pairwise_user_id="user-recipe-1",
                scopes=["orders:read"],
                authorize_destination=allow_all,
                sleep=advance_sleep,
            )
            assert dev_tokens.access_token

            direct = DirectSignIn(
                company,
                client_id,
                signer,
                redirect_uri="http://127.0.0.1:8765/callback",
                registered_redirect_uris=["http://127.0.0.1/callback"],
                authorize_callback=lambda prov: prov == "trusted",
                authorize_destination=allow_all,
            )
            try:
                started = await direct.start(["orders:read", "mcp:tools"])
                req_uri = dict(parse_qsl(urlsplit(started["authorization_url"]).query))["request_uri"]
                state = server.par_requests[req_uri]["state"]
                acct_tokens = await direct.finish(
                    f"http://127.0.0.1:8765/callback?code=c-rec&state={state}&iss={company.identifier}",
                    provenance="trusted",
                )
                acct_tokens.bind_user("user-recipe-1")

                # Independent serialized JSON snapshot store (mirrors durable disk persistence)
                persisted_snapshots: list[str] = [_serialize_tokens(acct_tokens, None)]
                cred_lock = asyncio.Lock()

                def load_latest_snapshot() -> Tokens:
                    return _deserialize_tokens(persisted_snapshots[-1])

                def persist_snapshot(tok: Tokens, status_override: str | None) -> None:
                    persisted_snapshots.append(_serialize_tokens(tok, status_override))

                async def refresh_for_resource(scopes, resource):
                    return await recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes=scopes,
                        resource=resource,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    )

                # Mismatched user fails BEFORE any refresh request is dispatched
                before_snaps = len(persisted_snapshots)
                with pytest.raises(OAuthError) as user_err:
                    await recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="wrong-user",
                        refresh_lock=cred_lock,
                    )
                assert user_err.value.code == "token_user_mismatch"
                assert len(persisted_snapshots) == before_snaps

                # Active scopes narrower than needed on same resource triggers refresh cleanly
                narrow_tokens = _deserialize_tokens(_serialize_tokens(acct_tokens, None))
                narrow_tokens.scopes = frozenset({"mcp:tools"})
                persisted_snapshots.append(_serialize_tokens(narrow_tokens, None))

                mcp_auth_calls: list[tuple[str, str, frozenset[str]]] = []

                def authorize_mcp_account(method: str, endpoint: str, scopes: frozenset[str]) -> bool:
                    mcp_auth_calls.append((method, endpoint, scopes))
                    return endpoint == "https://company-a.example/mcp" and scopes <= {"mcp:tools"}

                result = await recipe.read_openapi_and_mcp(
                    "company-a.example",
                    company=company,
                    client_id=client_id,
                    signer=signer,
                    pairwise_user_id="user-recipe-1",
                    account_tokens=narrow_tokens,
                    openapi_operation_id="list_orders",
                    openapi_scopes={"orders:read"},
                    mcp_scopes={"mcp:tools"},
                    refresh_for_resource=refresh_for_resource,
                    authorize_openapi_account=allow_all,
                    authorize_mcp_account=authorize_mcp_account,
                    authorize_mcp_tool=lambda _ep, name, _args: name == "cancel_order",
                    authorize_destination=allow_all,
                )
                assert result["openapi_data"] == {"orders": ["ord-1"]}
                assert result["mcp_protocol_version"] == "2026-07-28"
                assert result["mcp_tools"] == ["cancel_order"]
                assert "refreshed_mcp_tokens" not in result
                reloaded_latest = load_latest_snapshot()
                assert reloaded_latest.resource == "https://company-a.example/mcp"
                assert reloaded_latest.refresh_status == "ready"
                assert mcp_auth_calls

                # Non-ready stored snapshot (e.g. replaced) rejects BEFORE persisting or mutating store
                replaced_copy = load_latest_snapshot()
                replaced_copy.refresh_status = "replaced"
                snaps_before_stale = len(persisted_snapshots)
                latest_snap_before = persisted_snapshots[-1]
                with pytest.raises(OAuthError) as stale_err:
                    await recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=lambda: replaced_copy,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    )
                assert stale_err.value.code == "refresh_token_replaced"
                assert len(persisted_snapshots) == snaps_before_stale
                assert persisted_snapshots[-1] == latest_snap_before

                # Two concurrent callers using independently deserialized copies via the shared lock
                # never replay a consumed refresh token: second caller loads the replacement persisted by first
                seen_refresh_tokens: list[str] = []
                rot_counter = [0]
                orig_refresh_route = server._route

                def rotating_refresh(host, method, path, query, headers, body):
                    status, resp_hdrs, resp_body = orig_refresh_route(host, method, path, query, headers, body)
                    if host == "auth.company-a.example" and path == "/token" and b"refresh_token=" in body and status == 200:
                        form = dict(parse_qsl(body.decode("utf-8")))
                        seen_refresh_tokens.append(form["refresh_token"])
                        rot_counter[0] += 1
                        payload = json.loads(resp_body.decode("utf-8"))
                        payload["refresh_token"] = f"ref-rotated-{rot_counter[0]}"
                        resp_body = json.dumps(payload).encode("utf-8")
                    return status, resp_hdrs, resp_body

                monkeypatch.setattr(server, "_route", rotating_refresh)
                r1, r2 = await asyncio.gather(
                    recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    ),
                    recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"mcp:tools"},
                        resource="https://company-a.example/mcp",
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    ),
                )
                monkeypatch.setattr(server, "_route", orig_refresh_route)
                assert len(seen_refresh_tokens) == 2
                # Second refresh received the rotated token issued by the first (never replayed the consumed one)
                assert seen_refresh_tokens[0] != seen_refresh_tokens[1]
                assert seen_refresh_tokens[1] == r1.refresh_token == "ref-rotated-1"
                assert load_latest_snapshot().refresh_token == r2.refresh_token == "ref-rotated-2"

                # Pre-dispatch asyncio.CancelledError during refresh restores durable snapshot to 'ready'
                orig_assert_safe = oauth_module._assert_safe_url

                async def cancel_pre_dispatch(_url: str) -> None:
                    raise asyncio.CancelledError

                monkeypatch.setattr(oauth_module, "_assert_safe_url", cancel_pre_dispatch)
                with pytest.raises(asyncio.CancelledError):
                    await recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    )
                monkeypatch.setattr(oauth_module, "_assert_safe_url", orig_assert_safe)
                assert load_latest_snapshot().refresh_status == "ready"

                # Cancelling a concurrent waiting refresh B does NOT overwrite in-flight refresh A's durable 'unknown' state
                entered_a = asyncio.Event()
                release_a = asyncio.Event()

                async def paused_assert_safe(url: str) -> None:
                    entered_a.set()
                    await release_a.wait()
                    await orig_assert_safe(url)

                monkeypatch.setattr(oauth_module, "_assert_safe_url", paused_assert_safe)
                task_a = asyncio.create_task(
                    recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    )
                )
                await entered_a.wait()
                assert load_latest_snapshot().refresh_status == "unknown"
                task_b = asyncio.create_task(
                    recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    )
                )
                await asyncio.sleep(0)
                task_b.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task_b
                # Durable snapshot MUST remain 'unknown' while task A is still in flight
                assert load_latest_snapshot().refresh_status == "unknown"
                release_a.set()
                await task_a
                monkeypatch.setattr(oauth_module, "_assert_safe_url", orig_assert_safe)
                assert load_latest_snapshot().refresh_status == "ready"

                # Real TLS refresh_outcome_unknown: inject 500 on /token refresh after dispatch
                def break_refresh(host, method, path, query, headers, body):
                    if host == "auth.company-a.example" and path == "/token" and b"refresh_token" in body:
                        return 500, {"Content-Type": "application/json"}, b'{"error":"server_error"}'
                    return orig_refresh_route(host, method, path, query, headers, body)

                monkeypatch.setattr(server, "_route", break_refresh)
                with pytest.raises(OAuthError) as refresh_err:
                    await recipe.refresh_and_persist_tokens(
                        direct,
                        load_tokens=load_latest_snapshot,
                        persist_tokens=persist_snapshot,
                        scopes={"orders:read"},
                        resource=None,
                        pairwise_user_id="user-recipe-1",
                        refresh_lock=cred_lock,
                    )
                assert refresh_err.value.code == "refresh_outcome_unknown"
                # Reloading durable snapshot after restart keeps refresh blocked as 'unknown'
                reloaded_after_crash = load_latest_snapshot()
                assert reloaded_after_crash.refresh_status == "unknown"
                with pytest.raises(OAuthError) as blocked_err:
                    await direct.refresh(reloaded_after_crash, scopes={"orders:read"}, resource=None)
                assert blocked_err.value.code == "refresh_outcome_unknown"
            finally:
                await direct.aclose()

            # ucp_ask_and_catalog returns the LATEST continuation (not the consumed first one)
            cont1 = AskContinuation(_ASK_TOKEN, "cnv-1", None, ("b",))
            cont2 = AskContinuation(_ASK_TOKEN, "cnv-1", None, ("b",))
            ask_calls: list[Any] = []

            async def fake_ask(_domain, _q, **kwargs):
                ask_calls.append(kwargs.get("continuation"))
                if len(ask_calls) == 1:
                    return AskAnswer("30 days", [], [], cont1)
                return AskAnswer("Final sale excluded", [], [], cont2)

            async def fake_catalog(_domain, _q, **_kwargs):
                return {"items": [{"name": "Shell Jacket"}]}

            monkeypatch.setattr(recipe, "ask_business", fake_ask)
            monkeypatch.setattr(recipe, "search_catalog", fake_catalog)
            ans, latest_cont, cat = await recipe.ucp_ask_and_catalog(
                "company-a.example",
                platform_profile_url="https://platform.example/ucp.json",
                client_id=client_id,
                signer=signer,
                pairwise_user_id="user-recipe-1",
            )
            assert ans == "Final sale excluded"
            assert latest_cont is cont2
            assert ask_calls == [None, cont1]
            assert cat == {"items": [{"name": "Shell Jacket"}]}

            # send_with_outcome_guard delivers events BEFORE acknowledging, and handles OutcomeUnknown
            order: list[str] = []

            class _FakeConv:
                async def send(self, _text: str):
                    return EventPage({
                        "conversation_id": "cnv-1",
                        "events": [{"id": "e1"}],
                        "cursor": "c1",
                        "has_more": False,
                        "working": False,
                        "closed": False,
                        "handoff": "none",
                        "responder": "agent",
                    })

                def acknowledge_events(self) -> None:
                    order.append("ack")

            assert await recipe.send_with_outcome_guard(
                _FakeConv(),
                "hi",
                deliver_events=lambda _page: order.append("deliver"),
            ) == "delivered:1"
            assert order == ["deliver", "ack"]

            class _BoomUnknownConv:
                async def send(self, _text: str):
                    raise OutcomeUnknown("msg-unknown-1")

            assert await recipe.send_with_outcome_guard(
                _BoomUnknownConv(),
                "hi",
                deliver_events=lambda _page: order.append("never"),
            ) == "unknown:msg-unknown-1"
            assert "never" not in order
        finally:
            await server.close()

    asyncio.run(exercise_recipe())
