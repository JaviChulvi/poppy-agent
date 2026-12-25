"""Onboarding CLI for the Poppy Python SDK (no extra dependencies beyond poppy-agent)."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import shlex
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from . import (
    DiscoveryResult,
    PoppyError,
    __version__,
    _fetch,
    _safe_client,
    discover_async,
    discover_ucp_async,
)
from .conversation import _b64
from .identity import (
    _KEY_ID_RE,
    _jwk_thumbprint,
    _public_jwk_for_key,
    _validate_identity_url,
    _validate_identity_urls,
    _validate_redirect_uri,
    create_static_identity,
    read_private_key_bytes,
)
from .oauth import _DEVICE_GRANT, company_scopes, fetch_client_metadata

__all__ = ["main"]

_PRIVATE_JWK_FIELDS = frozenset({"d", "p", "q", "dp", "dq", "qi", "oth", "k"})
_B64U_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ENCRYPTION_KEY_OPS = frozenset({"encrypt", "decrypt", "wrapKey", "unwrapKey", "deriveKey", "deriveBits"})


def _safe_text(value: Any, *, limit: int = 300) -> str:
    """Sanitize untrusted remote text before printing to a terminal."""
    text = str(value)
    rendered = "".join(
        f"\\u{ord(ch):04x}"
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp")
        else ch
        for ch in text[:limit]
    )
    return rendered + ("..." if len(text) > limit else "")


def _default_key_path() -> Path:
    return Path.home() / ".local/state/poppy-agent/identity.pem"


def _b64u_decode_canonical(value: Any) -> bytes:
    if not isinstance(value, str) or not value or not _B64U_RE.fullmatch(value):
        raise ValueError("Invalid base64url JWK parameter")
    try:
        decoded = base64.urlsafe_b64decode((value + "=" * (-len(value) % 4)).encode("ascii"))
    except ValueError:
        raise ValueError("Invalid base64url JWK parameter") from None
    if _b64(decoded) != value:
        raise ValueError("Non-canonical base64url JWK parameter")
    return decoded


def _parse_public_signing_jwk(entry: dict[str, Any]) -> tuple[str, Literal["ES256", "PS384"], dict[str, str]] | None:
    """Validate an RFC 7517 public signing JWK for Poppy 1.0 (ES256 P-256 or PS384 RSA >= 2048).

    Validates ``use`` and ``key_ops`` consistency before returning ``None`` for non-signing keys,
    and rejects explicit JSON nulls and malformed or unusable signing keys.
    """
    use: str | None = None
    if "use" in entry:
        raw_use = entry["use"]
        if not isinstance(raw_use, str) or raw_use not in ("sig", "enc"):
            raise ValueError(f"Unsupported JWK 'use': {raw_use!r}")
        use = raw_use

    key_ops: list[str] | None = None
    if "key_ops" in entry:
        raw_ops = entry["key_ops"]
        if not isinstance(raw_ops, list) or not raw_ops or any(not isinstance(op, str) for op in raw_ops):
            raise ValueError("JWK 'key_ops' must be a non-empty list of strings")
        if len(raw_ops) != len(set(raw_ops)):
            raise ValueError("JWK 'key_ops' must not contain duplicates")
        key_ops = raw_ops

    if key_ops is not None:
        has_enc_ops = bool(_ENCRYPTION_KEY_OPS.intersection(key_ops))
        has_sig_ops = bool({"sign", "verify"}.intersection(key_ops))
        if has_enc_ops and has_sig_ops:
            raise ValueError("JWK 'key_ops' mixes signing and encryption operations")
        if use == "sig" and has_enc_ops:
            raise ValueError("JWK 'use=sig' conflicts with encryption 'key_ops'")
        if use == "enc" and has_sig_ops:
            raise ValueError("JWK 'use=enc' conflicts with signing 'key_ops'")

    if use == "enc":
        return None
    if key_ops is not None and "verify" not in key_ops:
        return None

    kid = entry.get("kid")
    if not isinstance(kid, str) or not _KEY_ID_RE.fullmatch(kid):
        raise ValueError("Signing JWK must include a valid printable ASCII 'kid'")

    kty = entry.get("kty")
    alg: str | None = None
    if "alg" in entry:
        raw_alg = entry["alg"]
        if not isinstance(raw_alg, str) or not raw_alg:
            raise ValueError("JWK 'alg' must be a non-empty string")
        alg = raw_alg

    if kty == "EC":
        if entry.get("crv") != "P-256":
            raise ValueError("EC signing JWK must use curve P-256")
        if alg not in (None, "ES256"):
            raise ValueError("P-256 signing JWK 'alg' must be 'ES256'")
        x_bytes = _b64u_decode_canonical(entry.get("x"))
        y_bytes = _b64u_decode_canonical(entry.get("y"))
        if len(x_bytes) != 32 or len(y_bytes) != 32:
            raise ValueError("P-256 JWK coordinates must be 32 bytes each")
        try:
            ec.EllipticCurvePublicNumbers(
                int.from_bytes(x_bytes, "big"),
                int.from_bytes(y_bytes, "big"),
                ec.SECP256R1(),
            ).public_key()
        except ValueError:
            raise ValueError("P-256 JWK public coordinates are not a valid curve point") from None
        return kid, "ES256", {"crv": "P-256", "kty": "EC", "x": _b64(x_bytes), "y": _b64(y_bytes)}

    if kty == "RSA":
        if alg not in (None, "PS384"):
            raise ValueError("RSA signing JWK 'alg' must be 'PS384'")
        n_bytes = _b64u_decode_canonical(entry.get("n"))
        e_bytes = _b64u_decode_canonical(entry.get("e"))
        if not n_bytes or not e_bytes or n_bytes[0] == 0 or e_bytes[0] == 0:
            raise ValueError("RSA JWK modulus/exponent must be minimal unsigned base64url integers")
        n = int.from_bytes(n_bytes, "big")
        e = int.from_bytes(e_bytes, "big")
        if n.bit_length() < 2048 or e < 3 or e % 2 == 0:
            raise ValueError("RSA signing JWK must be at least 2048 bits with a valid odd public exponent")
        try:
            rsa.RSAPublicNumbers(e, n).public_key()
        except ValueError:
            raise ValueError("RSA JWK parameters are invalid") from None
        return kid, "PS384", {"e": _b64(e_bytes), "kty": "RSA", "n": _b64(n_bytes)}

    raise ValueError(f"Unsupported signing JWK key type: {kty!r}")


async def _run_discover(domain: str, *, include_ucp: bool) -> tuple[DiscoveryResult, dict[str, Any] | None]:
    company = await discover_async(domain)
    ucp_profile = await discover_ucp_async(domain) if include_ucp else None
    return company, ucp_profile


def _available_sign_in_flows(company: DiscoveryResult) -> list[str]:
    doc = company.document if isinstance(company.document, dict) else {}
    auth = doc.get("auth")
    if isinstance(auth, dict) and auth.get("disabled") is True:
        return []
    issuer = company.issuer_metadata if isinstance(company.issuer_metadata, dict) else {}
    if "dpop_signing_alg_values_supported" in issuer:
        dpop_algs = issuer["dpop_signing_alg_values_supported"]
        if not isinstance(dpop_algs, list) or "ES256" not in dpop_algs:
            return []
    grants = issuer.get("grant_types_supported")
    grant_set = set(grants) if isinstance(grants, list) and all(isinstance(g, str) for g in grants) else set()
    flows: list[str] = []
    par_endpoint = issuer.get("pushed_authorization_request_endpoint")
    par_required = issuer.get("require_pushed_authorization_requests") is True
    if issuer.get("authorization_endpoint") and "authorization_code" in grant_set and (not par_required or par_endpoint):
        flows.append("direct" + (" (PAR)" if par_endpoint else ""))
    if issuer.get("device_authorization_endpoint") and _DEVICE_GRANT in grant_set:
        flows.append("device")
    return flows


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
        "sign_in": {
            "issuer": issuer.get("issuer"),
            "flows": _available_sign_in_flows(company),
            "authorization_endpoint": issuer.get("authorization_endpoint"),
            "pushed_authorization_request_endpoint": issuer.get("pushed_authorization_request_endpoint"),
            "device_authorization_endpoint": issuer.get("device_authorization_endpoint"),
            "token_endpoint": issuer.get("token_endpoint"),
            "scopes": scopes,
        },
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


async def _verify_identity(
    client_id: str,
    *,
    key_path: str | None = None,
    key_id: str | None = None,
) -> dict[str, Any]:
    validated_client_id, client_host = _validate_identity_url(client_id, label="client_id")
    if key_id is not None and (not isinstance(key_id, str) or not _KEY_ID_RE.fullmatch(key_id)):
        raise ValueError("key_id must be 1..256 printable ASCII characters without whitespace")

    metadata = await fetch_client_metadata(validated_client_id)
    if metadata.get("token_endpoint_auth_method") != "private_key_jwt":
        raise ValueError("client metadata must set token_endpoint_auth_method='private_key_jwt'")
    redirects = metadata.get("redirect_uris")
    if not isinstance(redirects, list):
        raise ValueError("client metadata redirect_uris must be a list")
    validated_redirects = [_validate_redirect_uri(uri, client_host) for uri in redirects]

    if "jwks" in metadata:
        raise ValueError("client metadata must publish keys via jwks_uri rather than inline jwks (Poppy 1.0 §4.1)")
    jwks_uri = metadata.get("jwks_uri")
    if not isinstance(jwks_uri, str):
        raise ValueError("client metadata must include a valid HTTPS jwks_uri")
    _, validated_jwks_uri, _ = _validate_identity_urls(validated_client_id, jwks_uri)

    async with _safe_client() as http:
        jwks, _ = await _fetch(http, validated_jwks_uri, None)

    keys = jwks.get("keys")
    if not isinstance(keys, list) or not keys or any(not isinstance(entry, dict) for entry in keys):
        raise ValueError("JWKS must contain a non-empty 'keys' list")

    seen_kids: set[str] = set()
    signing_keys: list[tuple[str, Literal["ES256", "PS384"], dict[str, str]]] = []
    for entry in keys:
        leaked = _PRIVATE_JWK_FIELDS.intersection(entry.keys())
        if leaked:
            raise ValueError(f"Public JWKS must not contain private key parameters ({', '.join(sorted(leaked))})")
        entry_kid = entry.get("kid")
        if isinstance(entry_kid, str):
            if entry_kid in seen_kids:
                raise ValueError(f"Published JWKS contains duplicate key ID: {entry_kid!r}")
            seen_kids.add(entry_kid)
        parsed = _parse_public_signing_jwk(entry)
        if parsed is not None:
            signing_keys.append(parsed)

    if not signing_keys:
        raise ValueError("Published JWKS contains no valid Poppy signing keys (ES256 P-256 or PS384 RSA >= 2048)")

    matched_kid: str | None = None
    matched_alg: str | None = None
    key_verified = False

    if key_path is not None:
        raw_pem = read_private_key_bytes(key_path)
        try:
            private_key = load_pem_private_key(raw_pem, password=None)
        except (TypeError, ValueError, UnsupportedAlgorithm):
            raise ValueError("Private key must be an unencrypted PEM P-256 or RSA key") from None
        expected_jwk, expected_alg = _public_jwk_for_key(private_key)
        expected_thumbprint = _jwk_thumbprint(expected_jwk)
        matches = [
            (kid, alg)
            for kid, alg, pub_jwk in signing_keys
            if pub_jwk == expected_jwk and alg == expected_alg and (key_id is None or kid == key_id)
        ]
        if len(matches) > 1:
            raise ValueError("Local private key matched multiple published signing keys; pass --key-id to disambiguate")
        if not matches:
            if key_id is not None:
                raise ValueError(f"Local private key (expected kid={key_id!r}, thumbprint={expected_thumbprint!r}) did not match any published signing JWK")
            raise ValueError(f"Local private key (thumbprint={expected_thumbprint!r}) did not match any published signing JWK")
        matched_kid, matched_alg = matches[0]
        key_verified = True
    elif key_id is not None:
        id_matches = [(kid, alg) for kid, alg, _ in signing_keys if kid == key_id]
        if not id_matches:
            raise ValueError(f"Published JWKS does not contain a valid signing key with kid={key_id!r}")
        matched_kid, matched_alg = id_matches[0]

    return {
        "verified": True,
        "client_id": validated_client_id,
        "jwks_uri": validated_jwks_uri,
        "key_count": len(signing_keys),
        "redirect_uris": validated_redirects,
        "key_verified": key_verified,
        "matched_kid": matched_kid,
        "matched_alg": matched_alg,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="poppy",
        description="CLI for discovering Poppy-enabled companies and managing static client identities.",
    )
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
            result = create_static_identity(
                args.client_id,
                key_path=args.key_path,
                public_dir=args.out_dir,
                jwks_uri=args.jwks_uri,
                client_name=args.client_name,
                key_id=args.key_id,
                algorithm=args.alg,
                redirect_uris=redirects,
                force=args.force,
            )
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
            verified = asyncio.run(_verify_identity(args.client_id, key_path=args.key_path, key_id=args.key_id))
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
    return 1


if __name__ == "__main__":
    sys.exit(main())
