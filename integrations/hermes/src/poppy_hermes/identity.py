"""Private operator commands for hosted and static agent identities."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import shlex
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from poppy_agent.identity import (
    HostedIdentityClient,
    IdentityError,
    create_static_identity,
)

from .host import (
    _IDENTITY_VARIABLES,
    _get_config,
    _hosted_identity,
    _private_state_dir,
    identity_configured,
)

__all__ = ["main"]


def _display_text(value: Any, *, limit: int = 300) -> str:
    text = str(value)
    rendered = "".join(
        f"\\u{ord(ch):04x}"
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp")
        else ch
        for ch in text[:limit]
    )
    return rendered + ("..." if len(text) > limit else "")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage the local Hermes agent identity in a private terminal")
    sub = parser.add_subparsers(dest="action", required=True)
    enroll = sub.add_parser("enroll", help="Enroll with a hosted Poppy identity provider")
    enroll.add_argument("--provider", required=True, help="Identity provider URL")
    enroll.add_argument("--ask", action="store_true", help="Request the optional Ask profile")
    sub.add_parser("status", help="Show local hosted and configured identity status")
    sub.add_parser("rotate", help="Rotate the hosted identity signing key")
    sub.add_parser("retire", help="Retire the hosted identity")

    init_static = sub.add_parser(
        "init-static",
        help="Generate a local static signing key plus client.json and jwks.json for self-hosting",
    )
    init_static.add_argument("--client-id", required=True, help="Public HTTPS URL where client.json will be hosted")
    init_static.add_argument("--out-dir", required=True, help="Directory where public client.json and jwks.json will be written")
    init_static.add_argument("--key-path", default=None, help="Private PEM key path (default: <POPPY_STATE_DIR>/identity.pem)")
    init_static.add_argument("--jwks-uri", default=None, help="Public HTTPS URL for jwks.json on the same domain (default: sibling of /client.json)")
    init_static.add_argument("--client-name", default="Poppy Hermes Agent", help="Human-readable client_name for client.json")
    init_static.add_argument("--key-id", default=None, help="Explicit JWK kid (default: RFC 7638 SHA-256 thumbprint)")
    init_static.add_argument("--alg", choices=("ES256", "PS384"), default="ES256", help="Signing algorithm (default: ES256)")
    init_static.add_argument("--redirect-uri", action="append", dest="redirect_uris", default=None, help="OAuth redirect URI (repeatable; default: http://127.0.0.1/callback)")
    init_static.add_argument("--no-redirect-uri", action="store_true", help="Emit an empty redirect_uris list (for device-only clients)")
    init_static.add_argument("--user-id", default=None, help="Local POPPY_USER_ID value (default: keep configured POPPY_USER_ID or generate random token)")
    init_static.add_argument("--force", action="store_true", help="Overwrite existing identity files safely with rollback")
    init_static.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (never includes private key material)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.action == "init-static":
            if args.no_redirect_uri and args.redirect_uris:
                parser.error("--no-redirect-uri cannot be combined with --redirect-uri")
            redirects: tuple[str, ...] = () if args.no_redirect_uri else (
                tuple(args.redirect_uris) if args.redirect_uris else ("http://127.0.0.1/callback",)
            )
            configured_state = _get_config("POPPY_STATE_DIR")
            if configured_state is not None:
                if configured_state.startswith("~"):
                    raise ValueError("POPPY_STATE_DIR must be an explicit path without leading '~'")
                if ".." in Path(configured_state).parts:
                    raise ValueError("POPPY_STATE_DIR must not contain '..'")
            raw_state_dir = _private_state_dir()
            if ".." in raw_state_dir.parts:
                raise ValueError("State directory path must not contain '..'")
            key_path: str | Path = args.key_path if args.key_path is not None else (raw_state_dir / "identity.pem")
            existing_user_id = _get_config("POPPY_USER_ID")
            if args.user_id is not None:
                user_id = args.user_id
            elif existing_user_id:
                user_id = existing_user_id
            else:
                user_id = secrets.token_urlsafe(18)
            if not isinstance(user_id, str) or not user_id.strip() or not user_id.isprintable():
                raise ValueError("user_id must be a non-empty printable string")
            files = create_static_identity(
                args.client_id,
                key_path=key_path,
                public_dir=args.out_dir,
                jwks_uri=args.jwks_uri,
                client_name=args.client_name,
                key_id=args.key_id,
                algorithm=args.alg,
                redirect_uris=redirects,
                private_dirs=(raw_state_dir,),
                force=args.force,
            )
            state_dir_export = os.path.abspath(raw_state_dir)
            exports = {
                "POPPY_SINGLE_USER": "1",
                "POPPY_CLIENT_ID": files["client_id"],
                "POPPY_KEY_PATH": files["key_path"],
                "POPPY_KEY_ID": files["key_id"],
                "POPPY_USER_ID": user_id,
            }
            if configured_state:
                exports["POPPY_STATE_DIR"] = state_dir_export
            payload = {"identity": files, "env": exports}
            shell_safe = all(v.isprintable() for v in (*exports.values(), files["client_id"], files["key_path"], files["key_id"]))
            if args.as_json:
                print(json.dumps(payload, indent=2, ensure_ascii=True))
            elif not shell_safe:
                print("Generated identity (paths contain non-printable characters; emitting escaped JSON):")
                print(json.dumps(payload, indent=2, ensure_ascii=True))
            else:
                print(f"Private key (mode 0600, keep secret): {_display_text(files['key_path'])}")
                print(f"Public client metadata:               {_display_text(files['client_metadata_path'])}")
                print(f"Public JWKS:                          {_display_text(files['jwks_path'])}")
                print()
                print("1. Host the public files over HTTPS without redirects:")
                print(f"   - {_display_text(files['client_metadata_path'])} -> {_display_text(files['client_id'])}")
                print(f"   - {_display_text(files['jwks_path'])} -> {_display_text(files['jwks_uri'])}")
                print()
                print("2. Verify published metadata and key match:")
                print(f"   poppy verify-identity {shlex.quote(files['client_id'])} --key-path={shlex.quote(files['key_path'])} --key-id={shlex.quote(files['key_id'])}")
                print()
                print("3. Configure these variables in your single-user Hermes gateway and private operator terminal:")
                for env_name, env_val in exports.items():
                    print(f"   export {env_name}={shlex.quote(env_val)}")
            for warning in files.get("cleanup_warnings", []):
                print(f"Warning (identity installed; manual cleanup required): {_display_text(warning)}", file=sys.stderr)
            return 0

        if args.action == "enroll":
            if not sys.stdin.isatty():
                parser.error("enrollment requires a private interactive terminal")
            client = HostedIdentityClient(args.provider, _hosted_identity().path)
            client.enroll(invitation=getpass.getpass("Invitation: "), ask=args.ask)
        else:
            client = _hosted_identity()
            if args.action == "rotate":
                client.rotate()
            elif args.action == "retire":
                client.retire()
        try:
            status: dict[str, Any] = dict(client.status())
        except IdentityError as exc:
            if args.action != "status" or str(exc) != "identity_not_found":
                raise
            status = {"status": "not_enrolled"}
        status.pop("user_id", None)
        source = "environment" if any(_get_config(name) for name in _IDENTITY_VARIABLES) else ("hosted" if status.get("status") != "not_enrolled" else "none")
        print(json.dumps({"hosted": status, "this_process": {"source": source, "configured": identity_configured(),
                         "single_user_enabled": _get_config("POPPY_SINGLE_USER") == "1"}}, indent=2))
    except (OSError, ValueError, IdentityError) as exc:
        print(f"Identity operation failed: {_display_text(exc)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
