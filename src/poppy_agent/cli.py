"""Onboarding CLI for the Poppy Python SDK (no extra dependencies beyond poppy-agent)."""
from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import DiscoveryResult, PoppyError, __version__, _ucp_profile, discover_async
from .identity import create_static_identity, verify_static_identity
from .oauth import available_sign_in_flows, company_scopes

__all__ = ["main"]


def _safe_text(value: Any, *, limit: int = 300) -> str:
    """Sanitize untrusted remote text before printing to a terminal."""
    text = str(value)
    rendered = "".join(f"\\u{ord(ch):04x}"
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp") else ch
        for ch in text[:limit])
    return rendered + ("..." if len(text) > limit else "")


def _default_key_path() -> Path:
    return Path.home() / ".local/state/poppy-agent/identity.pem"


async def _run_discover(domain: str, *, include_ucp: bool) -> tuple[DiscoveryResult, dict[str, Any] | None]:
    company = await discover_async(domain)
    ucp_profile = await _ucp_profile(company, None, None) if include_ucp else None
    return company, ucp_profile


def _discover_summary(company: DiscoveryResult, ucp_profile: dict[str, Any] | None) -> dict[str, Any]:
    doc = company.document if isinstance(company.document, dict) else {}
    extensions = doc.get("extensions") if isinstance(doc.get("extensions"), dict) else {}
    issuer = company.issuer_metadata if isinstance(company.issuer_metadata, dict) else {}
    scopes = company_scopes(company)
    payload: dict[str, Any] = {
        "input_domain": company.input_domain,
        "protocol_version": company.protocol_version,
        "source_url": company.source_url,
        "document_source_url": company.document_source_url,
        "identifier": company.identifier,
        "organization": company.organization,
        "interfaces": company.interfaces,
        "extensions": extensions,
        "sign_in": {"issuer": issuer.get("issuer"), "flows": available_sign_in_flows(company),
            "authorization_endpoint": issuer.get("authorization_endpoint"),
            "pushed_authorization_request_endpoint": issuer.get("pushed_authorization_request_endpoint"),
            "device_authorization_endpoint": issuer.get("device_authorization_endpoint"),
            "token_endpoint": issuer.get("token_endpoint"), "scopes": scopes},
    }
    if ucp_profile is not None:
        payload["ucp_profile"] = ucp_profile
    return payload


def _print_discover(summary: dict[str, Any]) -> None:
    raw_org = summary.get("organization")
    org: dict[str, Any] = raw_org if isinstance(raw_org, dict) else {}
    org_name = _safe_text(org.get("name", ""))
    org_domain = _safe_text(org.get("domain", ""))
    print(f"Organization: {org_name} ({org_domain})")
    print(f"Protocol:     {_safe_text(summary['protocol_version'])}")
    print(f"Source URL:   {_safe_text(summary['source_url'])}")
    if summary.get("identifier"):
        print(f"Issuer ID:    {_safe_text(summary['identifier'])}")
    raw_interfaces = summary.get("interfaces")
    interfaces: dict[str, Any] = raw_interfaces if isinstance(raw_interfaces, dict) else {}
    print(f"Interfaces:   {', '.join(_safe_text(k) for k in sorted(interfaces)) or '(none)'}")
    raw_extensions = summary.get("extensions")
    extensions: dict[str, Any] = raw_extensions if isinstance(raw_extensions, dict) else {}
    if extensions:
        ext_list = []
        for name in sorted(extensions):
            val = extensions[name]
            if isinstance(val, list):
                vers = [str(item["version"]) for item in val if isinstance(item, dict) and item.get("version") is not None]
                ext_list.append(f"{_safe_text(name)}@{','.join(_safe_text(v) for v in vers)}" if vers else _safe_text(name))
            elif isinstance(val, dict) and val.get("version") is not None:
                ext_list.append(f"{_safe_text(name)}@{_safe_text(val['version'])}")
            else:
                ext_list.append(_safe_text(name))
        print(f"Extensions:   {', '.join(ext_list)}")
    raw_sign_in = summary.get("sign_in")
    sign_in: dict[str, Any] = raw_sign_in if isinstance(raw_sign_in, dict) else {}
    raw_flows = sign_in.get("flows")
    flows = [str(f) for f in raw_flows] if isinstance(raw_flows, list) else []
    if flows:
        print(f"Sign-in:      {', '.join(_safe_text(f) for f in flows)}")
    raw_scopes = sign_in.get("scopes")
    scopes: dict[str, Any] = raw_scopes if isinstance(raw_scopes, dict) else {}
    if scopes:
        print(f"Scopes ({len(scopes)}):  {', '.join(_safe_text(s) for s in sorted(scopes))}")
    if "ucp_profile" in summary:
        ucp = summary["ucp_profile"]
        services = ucp.get("ucp", {}).get("services") if isinstance(ucp, dict) and isinstance(ucp.get("ucp"), dict) else None
        if isinstance(services, dict):
            print(f"UCP services: {', '.join(_safe_text(k) for k in sorted(services))}")
        else:
            print("UCP profile:  fetched")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="poppy",
        description="CLI for discovering Poppy-enabled companies and managing static client identities.")
    parser.add_argument("--version", action="version", version=f"poppy-agent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    disc = sub.add_parser("discover", help="Discover a company's Poppy metadata over public HTTPS")
    disc.add_argument("domain", help="Company domain name (for example, vtc.com)")
    disc.add_argument("--ucp", action="store_true", help="Also fetch the company's UCP profile (requires advertised UCP v1)")
    disc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    init = sub.add_parser("init-identity", help="Generate a local private signing key plus client.json and jwks.json")
    init.add_argument("--client-id", required=True, help="Public HTTPS URL where client.json will be hosted")
    init.add_argument("--out-dir", required=True, help="Directory where public client.json and jwks.json will be written")
    init.add_argument("--key-path", default=str(_default_key_path()), help="Private PEM key output path (default: ~/.local/state/poppy-agent/identity.pem)")
    init.add_argument("--jwks-uri", default=None, help="Public HTTPS URL for jwks.json on the same domain (default: sibling of /client.json)")
    init.add_argument("--client-name", default="Poppy Agent", help="Human-readable client_name for client.json")
    init.add_argument("--key-id", default=None, help="Explicit JWK kid (default: RFC 7638 SHA-256 thumbprint)")
    init.add_argument("--alg", choices=("ES256", "PS384"), default="ES256", help="Signing algorithm (default: ES256)")
    init.add_argument("--redirect-uri", action="append", dest="redirect_uris", default=None, help="OAuth redirect URI (repeatable; default: http://127.0.0.1/callback)")
    init.add_argument("--no-redirect-uri", action="store_true", help="Emit an empty redirect_uris list (for device-only clients)")
    init.add_argument("--force", action="store_true", help="Overwrite existing identity files safely with rollback")
    init.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (never includes private key material)")

    verify = sub.add_parser("verify-identity", help="Verify published client.json and jwks.json (and optional local key match)")
    verify.add_argument("client_id", help="Published HTTPS client_id URL")
    verify.add_argument("--key-path", default=None, help="Optional local private PEM key to verify against published JWKS")
    verify.add_argument("--key-id", default=None, help="Optional expected JWK kid to verify")
    verify.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "discover":
            company, ucp_profile = asyncio.run(_run_discover(args.domain, include_ucp=args.ucp))
            summary = _discover_summary(company, ucp_profile)
            if args.as_json:
                print(json.dumps(summary, indent=2, ensure_ascii=True))
            else:
                _print_discover(summary)
            return 0

        if args.command == "init-identity":
            if args.no_redirect_uri and args.redirect_uris:
                parser.error("--no-redirect-uri cannot be combined with --redirect-uri")
            redirects: tuple[str, ...] = () if args.no_redirect_uri else (tuple(args.redirect_uris) if args.redirect_uris else ("http://127.0.0.1/callback",))
            result = create_static_identity(args.client_id, key_path=args.key_path, public_dir=args.out_dir,
                jwks_uri=args.jwks_uri, client_name=args.client_name, key_id=args.key_id, algorithm=args.alg,
                redirect_uris=redirects, force=args.force)
            cleanup_warnings = result.get("cleanup_warnings", [])
            if args.as_json:
                print(json.dumps(result, indent=2, ensure_ascii=True))
            elif not all(v.isprintable() for v in (result["client_id"], result["key_path"], result["key_id"])):
                print("Generated identity (paths contain non-printable characters; emitting escaped JSON):")
                print(json.dumps(result, indent=2, ensure_ascii=True))
            else:
                print(f"Private key (mode 0600, keep secret): {_safe_text(result['key_path'])}")
                print(f"Public client metadata:               {_safe_text(result['client_metadata_path'])}")
                print(f"Public JWKS:                          {_safe_text(result['jwks_path'])}")
                print(f"Key ID (kid):                         {_safe_text(result['key_id'])} ({result['algorithm']})")
                print()
                print("Next steps:")
                print(f"  1. Host {_safe_text(result['client_metadata_path'])} at {_safe_text(result['client_id'])} (HTTPS, no redirects)")
                print(f"  2. Host {_safe_text(result['jwks_path'])} at {_safe_text(result['jwks_uri'])} (HTTPS, no redirects)")
                print(f"  3. Verify: poppy verify-identity {shlex.quote(result['client_id'])} --key-path={shlex.quote(result['key_path'])} --key-id={shlex.quote(result['key_id'])}")
            for warning in cleanup_warnings:
                print(f"Warning (identity installed; manual cleanup required): {_safe_text(warning)}", file=sys.stderr)
            return 0

        if args.command == "verify-identity":
            verified = asyncio.run(verify_static_identity(args.client_id, key_path=args.key_path, key_id=args.key_id))
            if args.as_json:
                print(json.dumps(verified, indent=2, ensure_ascii=True))
            else:
                print(f"Verified client_id: {_safe_text(verified['client_id'])}")
                print(f"JWKS URI:           {_safe_text(verified['jwks_uri'])} ({verified['key_count']} signing key(s))")
                if verified["key_verified"]:
                    print(f"Local key match:    OK (kid={_safe_text(verified['matched_kid'])}, alg={_safe_text(verified['matched_alg'])})")
                elif verified["matched_kid"]:
                    print(f"Key ID present:     OK (kid={_safe_text(verified['matched_kid'])}, alg={_safe_text(verified['matched_alg'])})")
            return 0
    except (PoppyError, ValueError, OSError) as exc:
        print(f"Error: {_safe_text(exc)}", file=sys.stderr)
        return 1
    raise AssertionError(f"Unhandled command: {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
