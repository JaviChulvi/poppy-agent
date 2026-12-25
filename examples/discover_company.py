"""Discover a Poppy-enabled company over public HTTPS and inspect its advertised interfaces.

Usage:
    python examples/discover_company.py vtc.com
    python examples/discover_company.py vtc.com --json
    python examples/discover_company.py ucp-merchant.example --ucp --json  # requires advertised UCP v1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import unicodedata
from typing import Any

from poppy_agent import PoppyError, discover_async, discover_ucp_async
from poppy_agent.oauth import company_scopes


def _safe(value: Any, limit: int = 200) -> str:
    text = str(value)
    cleaned = "".join(
        f"\\u{ord(ch):04x}"
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp")
        else ch
        for ch in text[:limit]
    )
    return cleaned + ("..." if len(text) > limit else "")


async def run(domain: str, *, include_ucp: bool, as_json: bool) -> int:
    company = await discover_async(domain)
    scopes = company_scopes(company)
    ucp = await discover_ucp_async(domain) if include_ucp else None

    if as_json:
        payload: dict[str, Any] = {
            "protocol_version": company.protocol_version,
            "source_url": company.source_url,
            "identifier": company.identifier,
            "organization": company.organization,
            "interfaces": company.interfaces,
            "scopes": scopes,
        }
        if ucp is not None:
            payload["ucp_profile"] = ucp
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0

    print(f"Company:    {_safe(company.organization.get('name', domain))} ({_safe(company.organization.get('domain', domain))})")
    print(f"Protocol:   {_safe(company.protocol_version)}")
    print(f"Source URL: {_safe(company.source_url)}")
    print(f"Interfaces: {', '.join(_safe(k) for k in sorted(company.interfaces)) or '(none)'}")
    if scopes:
        print(f"Scopes:     {', '.join(_safe(s) for s in sorted(scopes))}")
    if ucp is not None:
        print(f"UCP keys:   {', '.join(_safe(k) for k in sorted(ucp))}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a company's public Poppy discovery metadata.")
    parser.add_argument("domain", nargs="?", default="vtc.com", help="Company domain (default: vtc.com)")
    parser.add_argument("--ucp", action="store_true", help="Also fetch the UCP profile (requires advertised UCP v1)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")
    args = parser.parse_args()
    try:
        return asyncio.run(run(args.domain, include_ucp=args.ucp, as_json=args.as_json))
    except (PoppyError, ValueError) as exc:
        print(f"Discovery failed: {_safe(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
