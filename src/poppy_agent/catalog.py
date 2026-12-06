"""A narrowly negotiated, signed-out UCP catalog search."""
from __future__ import annotations

import asyncio
import concurrent.futures
import base64
import hashlib
import json
import math
import re
import secrets
import sys
import time
from collections.abc import Awaitable, Callable
import threading
from typing import Any
import uuid
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

import httpx
from cryptography.hazmat.primitives.asymmetric import ec
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

from . import _assert_safe_url, _authorize_url, _fetch, _rate_limited, _retry_delay, _safe_client, _ucp_profile, discover_async
from .conversation import ProtocolError, RetryLater, Signer, _json
from .session import _SSE_LINE_END

VERSION = "2026-08-25"
CAPABILITY = "dev.ucp.shopping.catalog.search"
SCHEMA = f"https://ucp.dev/{VERSION}/schemas/shopping/catalog_search.json"
SPEC = f"https://ucp.dev/{VERSION}/specification/shopping/catalog"
EXTENSION = "dev.shopify.catalog"
EXTENSION_SPEC = "https://shopify.dev/docs/agents/catalog/storefront-catalog"
EXTENSION_SCHEMA = f"https://shopify.dev/ucp/schemas/{VERSION}/shopify_catalog.json"
SERVICE_SCHEMA = f"https://ucp.dev/{VERSION}/services/shopping/mcp.openrpc.json"
_schema_cache = None
_schema_guard = threading.Lock()
_schema_pending = None


def _entry(profile, name, *, extension=False):
    ucp = profile.get("ucp", {})
    entries = ucp.get("capabilities", {}).get(name, []) if isinstance(ucp, dict) and isinstance(ucp.get("capabilities"), dict) else []
    return [x for x in entries if isinstance(x, dict) and x.get("version") == VERSION and (("extends" in x) == extension)] if isinstance(entries, list) else []


async def _schemas(client):
    global _schema_pending
    with _schema_guard:
        if _schema_cache and _schema_cache[0] > time.monotonic():
            return _schema_cache[1]
        owner = _schema_pending is None
        if owner:
            _schema_pending = concurrent.futures.Future()
        pending = _schema_pending
    if not owner:
        return await asyncio.shield(asyncio.wrap_future(pending))
    try:
        result = await _load_schemas(client)
    except BaseException as exc:
        pending.set_exception(exc)
        raise
    else:
        pending.set_result(result)
        return result
    finally:
        with _schema_guard:
            if _schema_pending is pending:
                _schema_pending = None


async def _load_schemas(client):
    global _schema_cache
    registry, seen = await _schema_registry(client, [SCHEMA, EXTENSION_SCHEMA])
    result = registry, seen[SCHEMA]
    _schema_cache = (time.monotonic() + 3600, result)
    return result


async def _schema_registry(client, roots):
    registry, seen, pending = Registry(), {}, list(roots)
    while pending:
        url = pending.pop()
        if url in seen:
            continue
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.query or len(seen) >= 100 or not ((parsed.netloc == "ucp.dev" and parsed.path.startswith(f"/{VERSION}/schemas/")) or (parsed.netloc == "shopify.dev" and parsed.path.startswith(f"/ucp/schemas/{VERSION}/"))):
            raise ProtocolError("Unsupported catalog schema reference")
        document, _ = await _fetch(client, url, None)
        if document.get("$id") != url:
            raise ProtocolError("Unexpected catalog schema identity")
        seen[url] = document
        registry = registry.with_resource(url, Resource.from_contents(document))
        stack = [document]
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                if isinstance(value.get("$ref"), str):
                    pending.append(urldefrag(urljoin(url, value["$ref"]))[0])
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
    return registry, seen


_registry_cache: dict[tuple[str, ...], Any] = {}
_registry_pending: dict[tuple[str, ...], Any] = {}
_registry_guard = threading.Lock()


async def _cached_schema_registry(client, roots):
    key = tuple(sorted(roots))
    with _registry_guard:
        cached = _registry_cache.get(key)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        owner = key not in _registry_pending
        if owner:
            _registry_pending[key] = concurrent.futures.Future()
        pending = _registry_pending[key]
    if not owner:
        return await asyncio.shield(asyncio.wrap_future(pending))
    try:
        result = await _schema_registry(client, key)
        with _registry_guard:
            _registry_cache[key] = (time.monotonic() + 3600, result)
        pending.set_result(result)
        return result
    except BaseException as exc:
        pending.set_exception(exc)
        raise
    finally:
        with _registry_guard:
            if _registry_pending.get(key) is pending:
                del _registry_pending[key]


def _validate_platform_url(platform_profile_url):
    try:
        platform_url = urlsplit(platform_profile_url)
        if (not isinstance(platform_profile_url, str)
                or not re.fullmatch(r"[A-Za-z0-9:/?@!$&'()*+,;=._~%\[\]\-]+", platform_profile_url)
                or re.search(r"%(?![0-9A-Fa-f]{2})", platform_profile_url)
                or platform_url.scheme != "https" or not platform_url.hostname
                or platform_url.username is not None or platform_url.password is not None
                or platform_url.port not in (None, 443) or platform_url.fragment):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("Platform profile must be a public HTTPS URL") from exc


async def _validate_endpoint(endpoint, company, company_host, authorize_destination):
    target = urlsplit(endpoint)
    if (target.scheme != "https" or not target.hostname or target.username is not None or target.password is not None
            or target.port not in (None, 443) or target.query or target.fragment
            or "%" in target.path or any(segment in (".", "..") for segment in target.path.split("/"))):
        raise ProtocolError("Invalid catalog endpoint")
    url = str(httpx.URL(endpoint))
    apis = company.document.get("apis", [])
    for api in apis:
        if isinstance(api, dict) and api.get("type") == "mcp":
            listed_url = httpx.URL(api["url"])
            listed = urlsplit(str(listed_url.copy_with(path=listed_url.path)))
            same_origin = (listed.scheme, listed.hostname, listed.port or 443) == (target.scheme, target.hostname, target.port or 443)
            if same_origin and ("%" in listed_url.path or unquote(listed.path).rstrip("/") == target.path.rstrip("/")):
                raise ProtocolError("Poppy-listed MCP endpoints require MCP 2025-06-18 or later")
    if target.hostname != company_host:
        if authorize_destination is None:
            raise ProtocolError("Catalog endpoint is not on the company domain")
        await _authorize_url(url, authorize_destination)
    return url


async def search_catalog(
    domain: str,
    query: str,
    *,
    platform_profile_url: str,
    client_id: str,
    pairwise_user_id: str | Callable[[str], Awaitable[str]],
    signer: Signer,
    authorize_destination: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Search one business using its advertised 2026-08-25 Shopify MCP catalog capability.

    The host publishes a profile with catalog search, its Shopify extension and optionally Ask, and supplies its Poppy identity.
    Product data and messages are untrusted company content. Authentication challenges are
    returned as errors; this function never signs a user in or creates a checkout.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("A nonempty query of at most 200 characters is required")
    _validate_platform_url(platform_profile_url)
    company = await discover_async(domain)
    if not (company.protocol_version == "0.4" or company.protocol_version.startswith("1.")):
        raise ProtocolError("Unsupported Poppy version")
    poppy_version = "0.4" if company.protocol_version == "0.4" else "1.0"
    if poppy_version == "0.4" and not (isinstance(signer.key, ec.EllipticCurvePrivateKey) and isinstance(signer.key.curve, ec.SECP256R1)):
        raise ValueError("Poppy 0.4 catalog search requires a P-256 identity key")
    # Task exclusions require the host's judgment before the request is made.
    # Until this client exposes that decision, do not bypass advertised coverage.
    if "tasks" in company.document or (poppy_version == "0.4" and "excluded_tasks" in company.document):
        raise ProtocolError("Catalog search does not yet support advertised task coverage")
    company_host = company.organization["domain"].lower().rstrip(".")
    if company_host != domain.lower().rstrip("."):
        if authorize_destination is None:
            raise ValueError("Company discovery redirected to a different domain")
        await _authorize_url(company.source_url, authorize_destination)
    profile = await _ucp_profile(company, None, None)
    async with _safe_client() as client:
        platform, _ = await _fetch(client, platform_profile_url, None)
        business_ucp, platform_ucp = profile.get("ucp", {}), platform.get("ucp", {})
        if not isinstance(business_ucp, dict) or not isinstance(platform_ucp, dict) or business_ucp.get("version") != VERSION or platform_ucp.get("version") != VERSION:
            raise ProtocolError("Unsupported UCP version")
        platform_caps = platform_ucp.get("capabilities")
        platform_entries = _entry(platform, CAPABILITY)
        ask_name = "dev.ucp.common.ask"
        if not isinstance(platform_caps, dict) or set(platform_caps) not in ({CAPABILITY, EXTENSION}, {CAPABILITY, EXTENSION, ask_name}) or len(platform_entries) != 1 or platform_caps[CAPABILITY] != platform_entries or platform_entries[0].get("spec") not in (SPEC, SPEC + "/") or platform_entries[0].get("schema") != SCHEMA:
            raise ProtocolError("Platform profile must advertise only catalog search, its Shopify extension and optionally Ask")
        if ask_name in platform_caps:
            ask_entries = _entry(platform, ask_name)
            common = platform_ucp.get("services", {}).get("dev.ucp.common", []) if isinstance(platform_ucp.get("services"), dict) else []
            if (len(ask_entries) != 1 or platform_caps[ask_name] != ask_entries
                    or ask_entries[0].get("spec") not in (f"https://ucp.dev/{VERSION}/specification/common/ask", f"https://ucp.dev/{VERSION}/specification/common/ask/")
                    or ask_entries[0].get("schema") != f"https://ucp.dev/{VERSION}/schemas/common/ask.json"
                    or not isinstance(common, list) or not any(isinstance(s, dict) and s.get("transport") == "mcp" and s.get("version") == VERSION and s.get("schema") == f"https://ucp.dev/{VERSION}/services/common/mcp.openrpc.json" for s in common)):
                raise ProtocolError("Invalid platform Ask capability")
        platform_services = platform_ucp.get("services", {}).get("dev.ucp.shopping", []) if isinstance(platform_ucp.get("services"), dict) else []
        if not isinstance(platform_services, list) or not any(isinstance(s, dict) and s.get("transport") == "mcp" and s.get("version") == VERSION and s.get("schema") == SERVICE_SCHEMA for s in platform_services):
            raise ProtocolError("Platform profile does not advertise the shopping MCP service")
        entries = _entry(profile, CAPABILITY)
        if len(entries) != 1 or entries[0].get("spec") not in (SPEC, SPEC + "/") or entries[0].get("schema") != SCHEMA:
            raise ProtocolError("Catalog search capability is not supported")
        for candidate in (profile, platform):
            extensions = _entry(candidate, EXTENSION, extension=True)
            if len(extensions) != 1 or extensions[0].get("spec") not in (EXTENSION_SPEC, EXTENSION_SPEC + "/") or extensions[0].get("schema") != EXTENSION_SCHEMA or CAPABILITY not in extensions[0].get("extends", []):
                raise ProtocolError("Shopify catalog extension is not supported")
        if len(platform_caps[EXTENSION]) != 1:
            raise ProtocolError("Ambiguous Shopify catalog extension")
        services = business_ucp.get("services", {})
        services = services.get("dev.ucp.shopping", []) if isinstance(services, dict) else []
        services = [s for s in services if isinstance(s, dict) and s.get("transport") == "mcp" and s.get("version") == VERSION and s.get("schema") == SERVICE_SCHEMA] if isinstance(services, list) else []
        if len(services) != 1 or not isinstance(services[0].get("endpoint"), str):
            raise ProtocolError("Catalog MCP service is not supported")
        url = await _validate_endpoint(services[0]["endpoint"], company, company_host, authorize_destination)
        try:
            registry, schema = await asyncio.wait_for(_schemas(client), timeout=30)
        except asyncio.TimeoutError as exc:
            raise ProtocolError("Catalog schemas timed out") from exc
        try:
            for value, kind in ((business_ucp, "business_schema"), (platform_ucp, "platform_schema")):
                Draft202012Validator({"$ref": f"https://ucp.dev/{VERSION}/schemas/ucp.json#/$defs/{kind}"}, registry=registry).validate(value)
        except ValidationError as exc:
            raise ProtocolError("Invalid UCP profile") from exc
        body = {"query": query}
        Draft202012Validator({"$ref": EXTENSION_SCHEMA + "#/$defs/dev.ucp.shopping.catalog.search/$defs/search_request"}, registry=registry).validate(body)
        await _assert_safe_url(url)
        if not company.identifier:
            raise ProtocolError("Missing company identifier")
        user_id = await pairwise_user_id(company.identifier) if callable(pairwise_user_id) else pairwise_user_id
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("Pairwise user ID is required")
        delegation = signer.delegate(client_id)
        sid = secrets.token_urlsafe(24)
        result = await _mcp_call(client, url=url, poppy_version=poppy_version, delegation=delegation,
            client_id=client_id, company=company, sid=sid, user_id=user_id,
            platform_profile_url=platform_profile_url, tool="search_catalog",
            arguments={"meta": {"ucp-agent": {"profile": platform_profile_url}}, "catalog": body},
            validate=lambda value: Draft202012Validator({"$ref": EXTENSION_SCHEMA + "#/$defs/dev.ucp.shopping.catalog.search/$defs/search_response"}, registry=registry).validate(value))
        active = result.get("ucp", {})
        if not isinstance(active, dict) or active.get("version") != VERSION or not isinstance(active.get("capabilities"), dict) or set(active["capabilities"]) not in ({CAPABILITY, EXTENSION}, {CAPABILITY, EXTENSION, ask_name}) or len(_entry(result, CAPABILITY)) != 1 or not isinstance(active["capabilities"].get(EXTENSION), list) or len(active["capabilities"][EXTENSION]) != 1 or not isinstance(active["capabilities"][EXTENSION][0], dict) or active["capabilities"][EXTENSION][0].get("version") != VERSION:
            raise ProtocolError("Catalog capability was not negotiated")
        if ask_name in active["capabilities"]:
            business_ask = _entry(profile, ask_name)
            active_ask = active["capabilities"][ask_name]
            if (ask_name not in platform_caps or len(business_ask) != 1
                    or ("spec" in business_ask[0] and business_ask[0]["spec"] not in (f"https://ucp.dev/{VERSION}/specification/common/ask", f"https://ucp.dev/{VERSION}/specification/common/ask/"))
                    or business_ask[0].get("schema") != f"https://ucp.dev/{VERSION}/schemas/common/ask.json"
                    or not isinstance(active_ask, list) or len(active_ask) != 1
                    or not isinstance(active_ask[0], dict) or active_ask[0].get("version") != VERSION):
                raise ProtocolError("Unexpected negotiated Ask capability")
        return result


async def _mcp_call(client, *, url, poppy_version, delegation, client_id, company, sid, user_id,
                    platform_profile_url, tool, arguments, validate, retry_session=True, operation="Catalog"):
    mcp_session = None

    origin = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"

    async def call_once(message):
        nonlocal mcp_session
        remaining = _rate_limited(origin)
        if remaining is None or remaining > 0:
            raise RetryLater(math.inf if remaining is None else remaining)
        body_bytes = _json(message)
        digest = base64.b64encode(hashlib.sha256(body_bytes).digest()).decode("ascii")
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "Content-Digest": f"sha-256=:{digest}:", "Request-Id": str(uuid.uuid4()),
                   "UCP-Agent": f'profile="{platform_profile_url}"', "Poppy-Version": poppy_version,
                   "Poppy-Extensions": '"ucp";v="1"',
                   "Poppy-Session": delegation.session(client_id, company.identifier, sid, user_id, "POST", url),
                   "Accept-Encoding": "identity"}
        if mcp_session:
            headers["Mcp-Session-Id"] = mcp_session
        if message.get("method") != "initialize":
            headers["MCP-Protocol-Version"] = "2025-03-26"
        async with client.stream("POST", url, content=body_bytes, headers=headers, follow_redirects=False, timeout=20) as response:
            if message.get("method") == "initialize" and response.status_code == 200:
                session_id = response.headers.get("mcp-session-id")
                if session_id is not None and (len(session_id) > 256 or not re.fullmatch(r"[\x21-\x7e]+", session_id)):
                    raise ProtocolError("Invalid MCP session ID")
                mcp_session = session_id
            if response.status_code == 429:
                delay = _retry_delay(response.headers.get("retry-after", ""))
                remaining = _rate_limited(origin, math.inf if delay is None else delay)
                raise RetryLater(math.inf if remaining is None else remaining)
            if response.status_code not in (200, 202, 400):
                raise ProtocolError(f"{operation} request rejected", status_code=response.status_code)
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ProtocolError(f"Compressed {operation.lower()} response is not supported")
            async def read_body():
                data = bytearray()
                total = scan = last_yield = lines_processed = 0
                first_line, skip_lf = True, False
                event_data = []
                event_stream = response.headers.get("content-type", "").split(";")[0].strip().lower() == "text/event-stream"
                request_id = message.get("id")
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > 1024 * 1024:
                        raise ProtocolError(f"{operation} response too large")
                    data.extend(chunk)
                    if event_stream and total - last_yield >= 65536:
                        last_yield = total
                        await asyncio.sleep(0)
                    if not event_stream or request_id is None:
                        continue
                    start = 0
                    while True:
                        if skip_lf:
                            if start == len(data):
                                scan = start
                                break
                            if data[start] == 10:
                                start += 1
                            scan, skip_lf = start, False
                        match = _SSE_LINE_END.search(data, scan)
                        if match is None:
                            scan = len(data)
                            break
                        end = match.start()
                        line = bytes(data[start:end])
                        skip_lf = data[end] == 13
                        start = scan = end + 1
                        if first_line:
                            line, first_line = line.removeprefix(b"\xef\xbb\xbf"), False
                        lines_processed += 1
                        if lines_processed % 256 == 0:
                            await asyncio.sleep(0)
                        if line.startswith(b"data:"):
                            value = line[5:]
                            event_data.append(value[1:] if value.startswith(b" ") else value)
                        elif not line:
                            payload = b"\n".join(event_data)
                            event_data.clear()
                            if payload:
                                parsed = parse(payload)
                                if isinstance(parsed, dict) and parsed.get("id") == request_id:
                                    return payload
                    if start:
                        del data[:start]
                        scan -= start
                if event_stream and request_id is not None:
                    raise ProtocolError("MCP response stream ended without a result")
                return bytes(data)
            data = await asyncio.wait_for(read_body(), timeout=20)
            return response.status_code, response.headers, data

    def parse(data):
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError("duplicate key")
                result[key] = value
            return result
        return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("invalid number")))

    async def call(message):
        nonlocal sid
        for attempt in range(2):
            status, headers, data = await call_once(message)
            if status != 400:
                return status, headers, data
            try:
                error = parse(data).get("error", {})
                code = error if isinstance(error, str) else error.get("data", {}).get("code") if isinstance(error, dict) and isinstance(error.get("data"), dict) else None
            except (ValueError, AttributeError):
                code = None
            if code != "session_ended" or attempt or not retry_session:
                raise ProtocolError(f"{operation} request rejected", status_code=status, code=code or "protocol_error")
            sid = secrets.token_urlsafe(24)
        raise ProtocolError(f"{operation} request rejected")

    try:
        status, headers, data = await call({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "poppy-agent", "version": "0.1"}}})
        initialized = parse(data)
        if status != 200 or not isinstance(initialized, dict) or initialized.get("jsonrpc") != "2.0" or initialized.get("id") != 1 or not isinstance(initialized.get("result"), dict) or initialized["result"].get("protocolVersion") != "2025-03-26":
            raise ProtocolError("Unsupported MCP initialization")
        status, _, _ = await call({"jsonrpc": "2.0", "method": "notifications/initialized"})
        if status not in (200, 202):
            raise ProtocolError("MCP initialization notification failed")
        status, _, data = await call({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": tool, "arguments": arguments}})
        rpc = parse(data)
        if status != 200 or not isinstance(rpc, dict) or rpc.get("jsonrpc") != "2.0" or rpc.get("id") != 2 or not isinstance(rpc.get("result"), dict) or rpc["result"].get("isError"):
            raise ProtocolError(f"{operation} request failed")
        result = rpc["result"].get("structuredContent")
        validate(result)
    except (httpx.HTTPError, ValueError, ValidationError, asyncio.TimeoutError) as exc:
        raise ProtocolError(f"Invalid {operation.lower()} response") from exc
    finally:
        if mcp_session:
            prior_error = sys.exc_info()[1]
            try:
                remaining = _rate_limited(origin)
                if remaining is None or remaining > 0:
                    raise RetryLater(math.inf if remaining is None else remaining)
                await _assert_safe_url(url)
                headers = {"Mcp-Session-Id": mcp_session, "MCP-Protocol-Version": "2025-03-26",
                           "Poppy-Version": poppy_version, "Poppy-Extensions": '"ucp";v="1"',
                           "Poppy-Session": delegation.session(client_id, company.identifier, sid, user_id, "DELETE", url),
                           "Accept-Encoding": "identity"}
                async with client.stream("DELETE", url, headers=headers, follow_redirects=False, timeout=20) as response:
                    if response.status_code == 429:
                        delay = _retry_delay(response.headers.get("retry-after", ""))
                        remaining = _rate_limited(origin, math.inf if delay is None else delay)
                        raise RetryLater(math.inf if remaining is None else remaining)
                    elif response.status_code not in (200, 204, 405):
                        raise ProtocolError("MCP session termination failed", status_code=response.status_code)
            except Exception as exc:
                if prior_error is None:
                    if isinstance(exc, RetryLater):
                        raise
                    raise ProtocolError("MCP session termination failed") from exc
                if hasattr(prior_error, "add_note"):
                    prior_error.add_note("MCP session termination failed")
    return result
