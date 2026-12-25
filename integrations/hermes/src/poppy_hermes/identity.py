"""Private operator commands for the hosted agent identity."""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from typing import Any

from poppy_agent.identity import HostedIdentityClient, IdentityError

from .host import (
    _IDENTITY_VARIABLES,
    _get_config,
    _hosted_identity,
    identity_configured,
)

__all__ = ["main"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage the local Hermes hosted identity in a private terminal")
    sub = parser.add_subparsers(dest="action", required=True)
    enroll = sub.add_parser("enroll")
    enroll.add_argument("--provider", required=True, help="Identity provider URL")
    enroll.add_argument("--ask", action="store_true", help="Request the optional Ask profile")
    sub.add_parser("status")
    sub.add_parser("rotate")
    sub.add_parser("retire")
    args = parser.parse_args()
    try:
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
        print(f"Identity operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
