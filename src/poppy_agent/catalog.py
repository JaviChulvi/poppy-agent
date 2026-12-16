"""A narrowly negotiated, signed-out UCP catalog search."""
from __future__ import annotations

import asyncio
import concurrent.futures
import base64
import hashlib
import json
import math
import posixpath
import re
import secrets
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
import threading
from typing import Any
import uuid
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

import httpx
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

from . import (_assert_safe_url, _authorize_url, _fetch, _is_https_url,
               _rate_limited, _retry_delay, _safe_client, _ucp_profile)
from ._ask_coverage import check_ask_coverage
from .conversation import ProtocolError, RetryLater, Signer, _json
from .session import SignedOutSession, _OperatorSignatureError, _iter_sse_payloads, _sign_operator_request

VERSION = "2026-08-25"
CAPABILITY = "dev.ucp.shopping.catalog.search"
SCHEMA = f"https://ucp.dev/{VERSION}/schemas/shopping/catalog_search.json"
SPEC = f"https://ucp.dev/{VERSION}/specification/shopping/catalog"
EXTENSION = "dev.shopify.catalog"
EXTENSION_SPEC = "https://shopify.dev/docs/agents/catalog/storefront-catalog"
EXTENSION_SCHEMA = f"https://shopify.dev/ucp/schemas/{VERSION}/shopify_catalog.json"
SERVICE_SCHEMA = f"https://ucp.dev/{VERSION}/services/shopping/mcp.openrpc.json"
_MCP_PROTOCOL_VERSION = "2025-11-25"
_MODERN_MCP_VERSIONS = ("2025-11-25", "2025-06-18")
_ALL_MCP_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")


def _entry(profile, name, *, extension=False):
    ucp = profile.get("ucp", {})
    entries = ucp.get("capabilities", {}).get(name, []) if isinstance(ucp, dict) and isinstance(ucp.get("capabilities"), dict) else []
    return [x for x in entries if isinstance(x, dict) and x.get("version") == VERSION and (("extends" in x) == extension)] if isinstance(entries, list) else []


async def _select_ucp_version(client, profile, company_host, *, fetch=_fetch):
    ucp = profile.get("ucp")
    if not isinstance(ucp, dict):
        raise ProtocolError("Unsupported UCP version")
    if ucp.get("version") == VERSION:
        return profile
    supported = ucp.get("supported_versions")
    if not isinstance(supported, dict) or not isinstance(supported.get(VERSION), str):
        raise ProtocolError("Unsupported UCP version")
    target_url = supported[VERSION]
    if not _is_https_url(target_url) or any(ord(c) < 0x21 or ord(c) >= 0x7f for c in target_url):
        raise ProtocolError("Invalid UCP version profile URL")
    parsed = urlsplit(target_url)
    if (parsed.hostname.lower() != company_host or "%" in parsed.path
            or any(segment in (".", "..") for segment in parsed.path.split("/"))):
        raise ProtocolError("UCP version profile must be on the company domain")
    selected, _ = await fetch(client, target_url, None)
    selected_ucp = selected.get("ucp")
    if (not isinstance(selected_ucp, dict) or selected_ucp.get("version") != VERSION
            or "supported_versions" in selected_ucp):
        raise ProtocolError("Unsupported UCP version")
    return selected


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


def _norm_path(path):
    return posixpath.normpath("/" + path.lstrip("/")).rstrip("/") or "/"


def _decode_path(path):
    decoded = path
    for _ in range(4):
        step = unquote(decoded)
        if step == decoded:
            break
        decoded = step
    return decoded


def _is_listed_mcp_endpoint(url, company):
    target = urlsplit(str(httpx.URL(url)))
    target_paths = {_norm_path(target.path), _norm_path(_decode_path(target.path))}
    apis = company.document.get("apis", [])
    if not isinstance(apis, list):
        return False
    for api in apis:
        if isinstance(api, dict) and api.get("type") == "mcp" and isinstance(api.get("url"), str):
            try:
                listed = urlsplit(str(httpx.URL(api["url"])))
            except (httpx.InvalidURL, ValueError):
                continue
            same_origin = (listed.scheme.lower(), listed.hostname, listed.port or 443) == (target.scheme.lower(), target.hostname, target.port or 443)
            if not same_origin:
                continue
            decoded = _decode_path(listed.path)
            if "%" in decoded or "\\" in decoded:
                return True
            candidates = (listed.path, decoded, re.split(r"[?#]", decoded, maxsplit=1)[0])
            if any(_norm_path(candidate) in target_paths for candidate in candidates):
                return True
    return False


async def _validate_endpoint(endpoint, company, company_host, authorize_destination):
    target = urlsplit(endpoint)
    if (target.scheme != "https" or not target.hostname or target.username is not None or target.password is not None
            or target.port not in (None, 443) or target.query or target.fragment
            or "%" in target.path or any(segment in (".", "..") for segment in target.path.split("/"))):
        raise ProtocolError("Invalid catalog endpoint")
    url = str(httpx.URL(endpoint))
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
    operator_signer: Callable[[str, str, dict[str, str], bytes], Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Search one business using its advertised 2026-08-25 UCP MCP catalog capability.

    The host publishes a profile with catalog search (and optionally the Shopify extension or Ask),
    and supplies its Poppy identity. Product data and messages are untrusted company content.
    Authentication challenges are returned as errors; this function never signs a user in or creates a checkout.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("A nonempty query of at most 200 characters is required")
    _validate_platform_url(platform_profile_url)
    async with SignedOutSession(
        domain,
        client_id=client_id,
        pairwise_user_id=pairwise_user_id,
        signer=signer,
        authorize_destination=authorize_destination,
        allow_legacy_openapi=True,
        extensions='"ucp";v="1"',
        operator_signer=operator_signer,
    ) as session:
        company = session.company
        poppy_version = "0.4" if session.selected_version == "0.4" else "1.0"
        profile = await _ucp_profile(company, None, None)
        async with _safe_client() as client:
            profile = await _select_ucp_version(client, profile, session.company_host)
            platform, _ = await _fetch(client, platform_profile_url, None)
            business_ucp, platform_ucp = profile.get("ucp", {}), platform.get("ucp", {})
            if not isinstance(business_ucp, dict) or not isinstance(platform_ucp, dict) or business_ucp.get("version") != VERSION or platform_ucp.get("version") != VERSION:
                raise ProtocolError("Unsupported UCP version")
            platform_caps = platform_ucp.get("capabilities")
            platform_entries = _entry(platform, CAPABILITY)
            ask_name = "dev.ucp.common.ask"
            if (not isinstance(platform_caps, dict) or CAPABILITY not in platform_caps
                    or not set(platform_caps) <= {CAPABILITY, EXTENSION, ask_name}
                    or len(platform_entries) != 1 or platform_caps[CAPABILITY] != platform_entries
                    or platform_entries[0].get("spec") not in (SPEC, SPEC + "/")
                    or platform_entries[0].get("schema") != SCHEMA):
                raise ProtocolError("Platform profile must advertise catalog search and optionally its Shopify extension or Ask")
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
            if len(entries) != 1 or entries[0].get("spec", SPEC) not in (SPEC, SPEC + "/") or entries[0].get("schema") != SCHEMA:
                raise ProtocolError("Catalog search capability is not supported")
            use_shopify_ext = False
            if EXTENSION in platform_caps:
                platform_ext = _entry(platform, EXTENSION, extension=True)
                if (len(platform_ext) != 1 or len(platform_caps[EXTENSION]) != 1
                        or platform_ext[0].get("spec") not in (EXTENSION_SPEC, EXTENSION_SPEC + "/")
                        or platform_ext[0].get("schema") != EXTENSION_SCHEMA
                        or CAPABILITY not in platform_ext[0].get("extends", [])):
                    raise ProtocolError("Invalid Shopify catalog extension")
                business_ext = _entry(profile, EXTENSION, extension=True)
                if business_ext:
                    if (len(business_ext) != 1
                            or business_ext[0].get("spec", EXTENSION_SPEC) not in (EXTENSION_SPEC, EXTENSION_SPEC + "/")
                            or business_ext[0].get("schema") != EXTENSION_SCHEMA
                            or CAPABILITY not in business_ext[0].get("extends", [])):
                        raise ProtocolError("Shopify catalog extension is not supported")
                    use_shopify_ext = True
            services = business_ucp.get("services", {})
            services = services.get("dev.ucp.shopping", []) if isinstance(services, dict) else []
            services = [s for s in services if isinstance(s, dict) and s.get("transport") == "mcp" and s.get("version") == VERSION and s.get("schema", SERVICE_SCHEMA) == SERVICE_SCHEMA] if isinstance(services, list) else []
            if len(services) != 1 or not isinstance(services[0].get("endpoint"), str):
                raise ProtocolError("Catalog MCP service is not supported")
            url = await _validate_endpoint(services[0]["endpoint"], company, session.company_host, authorize_destination)
            roots = [SCHEMA, EXTENSION_SCHEMA] if use_shopify_ext else [SCHEMA]
            try:
                registry, _ = await asyncio.wait_for(_cached_schema_registry(client, roots), timeout=30)
            except asyncio.TimeoutError as exc:
                raise ProtocolError("Catalog schemas timed out") from exc
            try:
                for value, kind in ((business_ucp, "business_schema"), (platform_ucp, "platform_schema")):
                    Draft202012Validator({"$ref": f"https://ucp.dev/{VERSION}/schemas/ucp.json#/$defs/{kind}"}, registry=registry).validate(value)
            except ValidationError as exc:
                raise ProtocolError("Invalid UCP profile") from exc
            request_ref = (EXTENSION_SCHEMA + "#/$defs/dev.ucp.shopping.catalog.search/$defs/search_request"
                           if use_shopify_ext else SCHEMA + "#/$defs/search_request")
            response_ref = (EXTENSION_SCHEMA + "#/$defs/dev.ucp.shopping.catalog.search/$defs/search_response"
                            if use_shopify_ext else SCHEMA + "#/$defs/search_response")
            body = {"query": query}
            Draft202012Validator({"$ref": request_ref}, registry=registry).validate(body)
            await _assert_safe_url(url)
            if not company.identifier:
                raise ProtocolError("Missing company identifier")
            coverage_sid = await check_ask_coverage(session)
            if coverage_sid != session.sid:
                raise ProtocolError("Task coverage changed", code="coverage_required")
            async with session._lock:
                if coverage_sid != session.sid or session._coverage_sid != session.sid:
                    raise ProtocolError("Task coverage changed", code="coverage_required")
                result = await _mcp_call(
                    client, url=url, poppy_version=poppy_version, delegation=session.delegation,
                    client_id=client_id, company=company, sid=session.sid, user_id=session.user_id,
                    platform_profile_url=platform_profile_url, tool="search_catalog",
                    arguments={"meta": {"ucp-agent": {"profile": platform_profile_url}}, "catalog": body},
                    validate=lambda value: Draft202012Validator({"$ref": response_ref}, registry=registry).validate(value),
                    retry_session="tasks" not in company.document,
                    require_modern_mcp=_is_listed_mcp_endpoint(url, company),
                    operator_signer=operator_signer,
                )
            active = result.get("ucp", {})
            active_caps = active.get("capabilities") if isinstance(active, dict) else None
            expected_base = {CAPABILITY, EXTENSION} if use_shopify_ext else {CAPABILITY}
            allowed_active = (expected_base, expected_base | {ask_name})
            if (not isinstance(active, dict) or active.get("version") != VERSION
                    or not isinstance(active_caps, dict) or set(active_caps) not in allowed_active
                    or len(_entry(result, CAPABILITY)) != 1 or active_caps[CAPABILITY] != _entry(result, CAPABILITY)):
                raise ProtocolError("Catalog capability was not negotiated")
            if use_shopify_ext:
                active_ext = active_caps.get(EXTENSION)
                if (not isinstance(active_ext, list) or len(active_ext) != 1
                        or not isinstance(active_ext[0], dict) or active_ext[0].get("version") != VERSION):
                    raise ProtocolError("Catalog capability was not negotiated")
            if ask_name in active_caps:
                business_ask = _entry(profile, ask_name)
                active_ask = active_caps[ask_name]
                if (ask_name not in platform_caps or len(business_ask) != 1
                        or ("spec" in business_ask[0] and business_ask[0]["spec"] not in (f"https://ucp.dev/{VERSION}/specification/common/ask", f"https://ucp.dev/{VERSION}/specification/common/ask/"))
                        or business_ask[0].get("schema") != f"https://ucp.dev/{VERSION}/schemas/common/ask.json"
                        or not isinstance(active_ask, list) or len(active_ask) != 1
                        or not isinstance(active_ask[0], dict) or active_ask[0].get("version") != VERSION):
                    raise ProtocolError("Unexpected negotiated Ask capability")
            return result


async def _mcp_call(client, *, url, poppy_version, delegation, client_id, company, sid, user_id,
                    platform_profile_url, tool, arguments, validate, retry_session=True,
                    require_modern_mcp=False, operator_signer=None, operation="Catalog"):
    mcp_session = None
    protocol_version = None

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
        if mcp_session and message.get("method") != "initialize":
            headers["Mcp-Session-Id"] = mcp_session
        if message.get("method") != "initialize":
            headers["MCP-Protocol-Version"] = protocol_version
        _sign_operator_request(operator_signer, "POST", url, headers, body_bytes)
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
                event_stream = response.headers.get("content-type", "").split(";")[0].strip().lower() == "text/event-stream"
                request_id = message.get("id")
                if event_stream and request_id is not None:
                    async for payload in _iter_sse_payloads(response, too_large_message=f"{operation} response too large"):
                        parsed = parse(payload)
                        if isinstance(parsed, dict) and parsed.get("id") == request_id:
                            return payload
                    raise ProtocolError("MCP response stream ended without a result")
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > 1024 * 1024:
                        raise ProtocolError(f"{operation} response too large")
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

    def _error_code(payload, *, request_id=None, require_rpc=False):
        try:
            parsed = parse(payload)
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(parsed, dict):
            return None
        if require_rpc and (parsed.get("jsonrpc") != "2.0" or parsed.get("id") != request_id):
            return None
        error = parsed.get("error")
        if not require_rpc and isinstance(error, str):
            return error
        if isinstance(error, dict) and isinstance(error.get("data"), dict):
            code = error["data"].get("code")
            if isinstance(code, str):
                return code
        return None

    next_id = 0

    async def terminate_session(session_id, session_sid, *, best_effort=False):
        remaining = _rate_limited(origin)
        if remaining is None or remaining > 0:
            raise RetryLater(math.inf if remaining is None else remaining)
        await _assert_safe_url(url)
        headers = {"Mcp-Session-Id": session_id, "MCP-Protocol-Version": protocol_version or _MCP_PROTOCOL_VERSION,
                   "Poppy-Version": poppy_version, "Poppy-Extensions": '"ucp";v="1"',
                   "Poppy-Session": delegation.session(client_id, company.identifier, session_sid, user_id, "DELETE", url),
                   "Accept-Encoding": "identity"}
        _sign_operator_request(operator_signer, "DELETE", url, headers)
        try:
            async with client.stream("DELETE", url, headers=headers, follow_redirects=False, timeout=20) as response:
                if response.status_code == 429:
                    delay = _retry_delay(response.headers.get("retry-after", ""))
                    remaining = _rate_limited(origin, math.inf if delay is None else delay)
                    raise RetryLater(math.inf if remaining is None else remaining)
                if response.status_code not in (200, 204, 405):
                    raise ProtocolError("MCP session termination failed", status_code=response.status_code)
        except RetryLater:
            raise
        except Exception:
            if not best_effort:
                raise

    async def call(message, *, expect_id=False):
        nonlocal sid, mcp_session, next_id
        for attempt in range(2):
            outgoing = dict(message)
            sent_id = None
            if expect_id:
                next_id += 1
                sent_id = next_id
                outgoing["id"] = sent_id
            status, headers, data = await call_once(outgoing)
            code = None
            if status == 400:
                code = _error_code(data)
            elif status == 200 and sent_id is not None:
                candidate = _error_code(data, request_id=sent_id, require_rpc=True)
                if candidate in ("session_ended", "invalid_session"):
                    code = candidate
            if code is not None or status == 400:
                if code == "session_ended" and not attempt and retry_session:
                    if outgoing.get("method") == "initialize" and mcp_session:
                        stale_session = mcp_session
                        mcp_session = None
                        await terminate_session(stale_session, sid, best_effort=True)
                    sid = secrets.token_urlsafe(24)
                    continue
                raise ProtocolError(f"{operation} request rejected", status_code=status, code=code or "protocol_error")
            return status, headers, data, sent_id
        raise ProtocolError(f"{operation} request rejected")

    try:
        status, headers, data, init_id = await call({"jsonrpc": "2.0", "method": "initialize", "params": {
            "protocolVersion": _MCP_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "poppy-agent", "version": "0.1"}}}, expect_id=True)
        initialized = parse(data)
        if status != 200 or not isinstance(initialized, dict) or initialized.get("jsonrpc") != "2.0" or initialized.get("id") != init_id or not isinstance(initialized.get("result"), dict):
            raise ProtocolError("Unsupported MCP initialization")
        server_version = initialized["result"].get("protocolVersion")
        if require_modern_mcp:
            if server_version == "2025-03-26":
                raise ProtocolError("Poppy-listed MCP endpoints require MCP 2025-06-18 or later", code="unsupported_mcp_version")
            if server_version not in _MODERN_MCP_VERSIONS:
                raise ProtocolError("Unsupported MCP initialization")
        elif server_version not in _ALL_MCP_VERSIONS:
            raise ProtocolError("Unsupported MCP initialization")
        protocol_version = server_version
        status, _, _, _ = await call({"jsonrpc": "2.0", "method": "notifications/initialized"})
        if status not in (200, 202):
            raise ProtocolError("MCP initialization notification failed")
        status, _, data, call_id = await call({"jsonrpc": "2.0", "method": "tools/call", "params": {
            "name": tool, "arguments": arguments}}, expect_id=True)
        rpc = parse(data)
        if status != 200 or not isinstance(rpc, dict) or rpc.get("jsonrpc") != "2.0" or rpc.get("id") != call_id or not isinstance(rpc.get("result"), dict) or rpc["result"].get("isError"):
            raise ProtocolError(f"{operation} request failed")
        result = rpc["result"].get("structuredContent")
        validate(result)
    except _OperatorSignatureError:
        raise
    except (httpx.HTTPError, ValueError, ValidationError, asyncio.TimeoutError) as exc:
        raise ProtocolError(f"Invalid {operation.lower()} response") from exc
    finally:
        if mcp_session:
            prior_error = sys.exc_info()[1]
            try:
                await terminate_session(mcp_session, sid)
            except Exception as exc:
                if prior_error is None:
                    if isinstance(exc, (RetryLater, ProtocolError)):
                        raise
                    raise ProtocolError("MCP session termination failed") from exc
                if hasattr(prior_error, "add_note"):
                    prior_error.add_note("MCP session termination failed")
    return result
