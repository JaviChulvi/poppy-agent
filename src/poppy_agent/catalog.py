"""A narrowly negotiated, signed-out UCP catalog search."""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import posixpath
import re
import secrets
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urldefrag, urljoin, urlsplit

import httpx
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

from . import (
    __version__,
    _assert_identity_encoding,
    _assert_safe_url,
    _authorize_cross_host,
    _decode_path,
    _fetch,
    _is_https_url,
    _parse_json_strict,
    _rate_limited,
    _read_bounded_bytes,
    _safe_client,
    _ucp_profile,
)
from ._core import ProtocolError, RetryLater, Signer, _json
from ._mcp_headers import _MCP_SESSION_ID
from .session import (
    SignedOutSession,
    _build_signed_headers,
    _check_rate_limit,
    _extract_auth_challenge,
    _OperatorSignatureError,
    _raise_if_extension_required,
    _raise_rate_limit,
    _read_sse_jsonrpc,
)

__all__ = [
    "CAPABILITY",
    "EXTENSION",
    "EXTENSION_SCHEMA",
    "EXTENSION_SPEC",
    "SCHEMA",
    "SERVICE_SCHEMA",
    "SPEC",
    "VERSION",
    "search_catalog",
]

VERSION = "2026-08-25"
_UCP_VERSION_RE = re.compile(r"^20\d{2}-\d{2}-\d{2}$")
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


def _entry(profile, name, *, extension=False, version=VERSION):
    ucp = profile.get("ucp", {})
    entries = ucp.get("capabilities", {}).get(name, []) if isinstance(ucp, dict) and isinstance(ucp.get("capabilities"), dict) else []
    return [x for x in entries if isinstance(x, dict) and x.get("version") == version and (("extends" in x) == extension)] if isinstance(entries, list) else []


def _require_ucp_capability(profile: Mapping[str, Any], name: str, *, version: str, spec: str, schema: str,
    business: bool, error_message: str, extension: bool = False, extends: str | None = None,
    require_exact_list: bool = False) -> dict[str, Any]:
    ucp = profile.get("ucp", {})
    caps = ucp.get("capabilities") if isinstance(ucp, Mapping) else None
    entries = _entry(profile, name, extension=extension, version=version)
    raw_extends = entries[0].get("extends") if entries else None
    if (not isinstance(caps, Mapping) or len(entries) != 1 or (require_exact_list and caps.get(name) != entries)
        or entries[0].get("spec", spec if business else None) not in (spec, spec + "/")
        or entries[0].get("schema") != schema
        or (extends is not None and (not isinstance(raw_extends, list) or extends not in raw_extends))):
        raise ProtocolError(error_message)
    return entries[0]


async def _check_ask_coverage(session: Any) -> str:
    """Check coverage in this Session and return its ID for request-time binding."""
    sid = session.sid
    document = session.company.document
    if 'excluded_tasks' in document:
        raise ProtocolError('Unsupported task coverage declaration', code='coverage_required')
    coverage = await session.task_coverage()
    if session.sid != sid or session._coverage_sid != sid:
        raise ProtocolError('Session changed; check task coverage again', code='coverage_required')
    if coverage is None:
        if 'tasks' in document:
            raise ProtocolError('Task coverage is indeterminate', code='coverage_required')
    elif (not isinstance(coverage, dict)
          or not isinstance(coverage.get('excluded_tasks', []), list)
          or coverage.get('excluded_tasks', [])):
        raise ProtocolError('Task coverage requires review', code='coverage_required')
    return sid


def _has_capability_version(profile, name, version):
    ucp = profile.get("ucp")
    caps = ucp.get("capabilities") if isinstance(ucp, dict) else None
    entries = caps.get(name) if isinstance(caps, dict) else None
    return isinstance(entries, list) and any(isinstance(item, dict) and item.get("version") == version for item in entries)


def _mcp_services(profile: Mapping[str, Any], service_name: str, *, version: str = VERSION, service_schema: str,
    allow_omitted_schema: bool = False) -> list[dict[str, Any]]:
    ucp = profile.get("ucp")
    services = ucp.get("services") if isinstance(ucp, Mapping) else None
    entries = services.get(service_name, []) if isinstance(services, Mapping) else []
    if not isinstance(entries, list):
        return []
    default_schema = service_schema if allow_omitted_schema else None
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("transport") == "mcp"
        and entry.get("version") == version and entry.get("schema", default_schema) == service_schema]


def _validate_negotiated_capabilities(result: Any, business: Mapping[str, Any], platform: Mapping[str, Any], *,
    capability: str, version: str, invalid_message: str, unexpected_message: str | None = None,
    require_exact_entry: bool = False, require_extension: str | None = None,
    forbid_extension: str | None = None) -> None:
    active = result.get("ucp") if isinstance(result, Mapping) else None
    active_caps = active.get("capabilities") if isinstance(active, Mapping) else None
    if not isinstance(active, Mapping) or active.get("version") != version or not isinstance(active_caps, Mapping):
        raise ProtocolError(invalid_message)
    if require_exact_entry:
        matched = _entry(result, capability, version=version)
        if len(matched) != 1 or active_caps.get(capability) != matched:
            raise ProtocolError(invalid_message)
    else:
        cap_val = active_caps.get(capability)
        if not isinstance(cap_val, list) or len(cap_val) != 1 or not isinstance(cap_val[0], dict) or cap_val[0].get("version") != version:
            raise ProtocolError(invalid_message)
    if require_extension is not None and require_extension not in active_caps:
        raise ProtocolError(invalid_message)
    if forbid_extension is not None and forbid_extension in active_caps:
        raise ProtocolError(invalid_message)
    err_msg = unexpected_message or invalid_message
    for cap_name, cap_entries in active_caps.items():
        if (not _has_capability_version(business, cap_name, version)
                or not _has_capability_version(platform, cap_name, version)
                or not isinstance(cap_entries, list) or len(cap_entries) != 1
                or not isinstance(cap_entries[0], dict) or cap_entries[0].get("version") != version):
            raise ProtocolError(err_msg)


async def _select_ucp_version(client, profile, company_host, *, fetch=_fetch, version=VERSION):
    ucp = profile.get("ucp")
    if not isinstance(ucp, dict):
        raise ProtocolError("Unsupported UCP version")
    if ucp.get("version") == version:
        return profile
    supported = ucp.get("supported_versions")
    if not isinstance(supported, dict) or not isinstance(supported.get(version), str):
        raise ProtocolError("Unsupported UCP version")
    target_url = supported[version]
    if not _is_https_url(target_url) or not target_url.isascii():
        raise ProtocolError("Invalid UCP version profile URL")
    parsed = urlsplit(target_url)
    if (not parsed.hostname or parsed.hostname.lower() != company_host or "%" in parsed.path
            or any(segment in (".", "..") for segment in parsed.path.split("/"))):
        raise ProtocolError("UCP version profile must be on the company domain")
    selected, _ = await fetch(client, target_url, None)
    selected_ucp = selected.get("ucp")
    if (not isinstance(selected_ucp, dict) or selected_ucp.get("version") != version
            or "supported_versions" in selected_ucp):
        raise ProtocolError("Unsupported UCP version")
    return selected


async def _schema_registry(client, roots):
    allowed_versions = {VERSION}
    for root in roots:
        p = urlsplit(root)
        if p.netloc == "ucp.dev":
            parts = p.path.strip("/").split("/")
            if len(parts) >= 2 and parts[1] == "schemas" and _UCP_VERSION_RE.fullmatch(parts[0]):
                allowed_versions.add(parts[0])
        elif p.netloc == "shopify.dev":
            parts = p.path.strip("/").split("/")
            if len(parts) >= 3 and parts[:2] == ["ucp", "schemas"] and _UCP_VERSION_RE.fullmatch(parts[2]):
                allowed_versions.add(parts[2])
    registry = Registry()
    seen: dict[str, dict[str, Any]] = {}
    pending = list(roots)
    while pending:
        url = pending.pop()
        if url in seen:
            continue
        parsed = urlsplit(url)
        valid_root = any((parsed.netloc == "ucp.dev" and parsed.path.startswith(f"/{ver}/schemas/"))
            or (parsed.netloc == "shopify.dev" and parsed.path.startswith(f"/ucp/schemas/{ver}/"))
            for ver in allowed_versions)
        if parsed.scheme != "https" or parsed.query or len(seen) >= 100 or not valid_root:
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


class _OwnerCancelled(Exception):
    pass


async def _cached_schema_registry(client, roots):
    key = tuple(sorted(roots))
    while True:
        with _registry_guard:
            cached = _registry_cache.get(key)
            if cached and cached[0] > time.monotonic():
                return cached[1]
            owner = key not in _registry_pending
            if owner:
                _registry_pending[key] = concurrent.futures.Future()
            pending = _registry_pending[key]
        if not owner:
            wrapped = asyncio.wrap_future(pending)
            wrapped.add_done_callback(lambda fut: None if fut.cancelled() else fut.exception())
            try:
                return await asyncio.shield(wrapped)
            except _OwnerCancelled:
                continue
        outcome: tuple[bool, Any] = (False, None)
        try:
            result = await _schema_registry(client, key)
            with _registry_guard:
                _registry_cache[key] = (time.monotonic() + 3600, result)
            outcome = (True, result)
            return result
        except asyncio.CancelledError:
            outcome = (False, _OwnerCancelled())
            raise
        except BaseException as exc:
            outcome = (False, exc)
            raise
        finally:
            with _registry_guard:
                if _registry_pending.get(key) is pending:
                    del _registry_pending[key]
            if not pending.done():
                if outcome[0]:
                    pending.set_result(outcome[1])
                else:
                    pending.set_exception(outcome[1])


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


async def _validate_endpoint(endpoint, company_host, authorize_destination):
    target = urlsplit(endpoint)
    if (target.scheme != "https" or not target.hostname or target.username is not None or target.password is not None
            or target.port not in (None, 443) or target.query or target.fragment
            or "%" in target.path or any(segment in (".", "..") for segment in target.path.split("/"))):
        raise ProtocolError("Invalid catalog endpoint")
    url = str(httpx.URL(endpoint))
    await _authorize_cross_host(url, company_host, authorize_destination,
        ProtocolError("Catalog endpoint is not on the company domain"), target_host=target.hostname)
    return url


async def _prepare_ucp_profiles(client: Any, business_profile: dict[str, Any], platform_profile_url: str,
    company_host: str, *,
    fetch: Callable[..., Awaitable[tuple[Any, str]]] = _fetch) -> tuple[dict[str, Any], dict[str, Any], str]:
    platform, _ = await fetch(client, platform_profile_url, None)
    platform_ucp = platform.get("ucp")
    target_version = platform_ucp.get("version") if isinstance(platform_ucp, dict) else None
    if not isinstance(target_version, str) or not _UCP_VERSION_RE.fullmatch(target_version):
        raise ProtocolError("Unsupported UCP version")
    selected = await _select_ucp_version(client, business_profile, company_host, fetch=fetch, version=target_version)
    business_ucp = selected.get("ucp")
    if not isinstance(business_ucp, dict) or business_ucp.get("version") != target_version:
        raise ProtocolError("Unsupported UCP version")
    return selected, platform, target_version


async def _load_and_validate_ucp_profiles(client: Any, roots: list[str], business_ucp: dict[str, Any],
    platform_ucp: dict[str, Any], target_version: str, *,
    cached_schema_registry: Callable[..., Awaitable[tuple[Registry, Any]]] = _cached_schema_registry,
    timeout_message: str = "Catalog schemas timed out", invalid_message: str = "Invalid UCP profile") -> Registry:
    try:
        registry, _ = await asyncio.wait_for(cached_schema_registry(client, roots), timeout=30)
    except asyncio.TimeoutError as exc:
        raise ProtocolError(timeout_message) from exc
    try:
        for value, kind in ((business_ucp, "business_schema"), (platform_ucp, "platform_schema")):
            Draft202012Validator({"$ref": f"https://ucp.dev/{target_version}/schemas/ucp.json#/$defs/{kind}"},
                registry=registry).validate(value)
    except ValidationError as exc:
        raise ProtocolError(invalid_message) from exc
    return registry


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
    async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise_user_id, signer=signer,
        authorize_destination=authorize_destination, allow_legacy_openapi=True, extensions='"ucp";v="1"',
        operator_signer=operator_signer) as session:
        company = session.company
        poppy_version = "0.4" if session.selected_version == "0.4" else "1.0"
        raw_profile = await _ucp_profile(company, None, None)
        async with _safe_client() as client:
            profile, platform, target_version = await _prepare_ucp_profiles(
                client, raw_profile, platform_profile_url, session.company_host, fetch=_fetch,)
            business_ucp = profile["ucp"]
            platform_ucp = platform["ucp"]
            schema_url = f"https://ucp.dev/{target_version}/schemas/shopping/catalog_search.json"
            spec_url = f"https://ucp.dev/{target_version}/specification/shopping/catalog"
            ext_schema_url = f"https://shopify.dev/ucp/schemas/{target_version}/shopify_catalog.json"
            service_schema_url = f"https://ucp.dev/{target_version}/services/shopping/mcp.openrpc.json"
            _require_ucp_capability(platform, CAPABILITY, version=target_version, spec=spec_url, schema=schema_url,
                business=False, error_message="Platform profile must advertise catalog search",
                require_exact_list=True)
            if not _mcp_services(platform, "dev.ucp.shopping", version=target_version, service_schema=service_schema_url):
                raise ProtocolError("Platform profile does not advertise the shopping MCP service")
            _require_ucp_capability(profile, CAPABILITY, version=target_version, spec=spec_url, schema=schema_url,
                business=True, error_message="Catalog search capability is not supported")
            platform_caps = platform_ucp["capabilities"]
            use_shopify_ext = False
            if EXTENSION in platform_caps:
                _require_ucp_capability(
                    platform, EXTENSION, version=target_version, spec=EXTENSION_SPEC, schema=ext_schema_url,
                    business=False, extension=True, extends=CAPABILITY,
                    error_message="Invalid Shopify catalog extension", require_exact_list=True)
                if _entry(profile, EXTENSION, extension=True, version=target_version):
                    _require_ucp_capability(
                        profile, EXTENSION, version=target_version, spec=EXTENSION_SPEC, schema=ext_schema_url,
                        business=True, extension=True, extends=CAPABILITY,
                        error_message="Shopify catalog extension is not supported")
                    use_shopify_ext = True
            services = _mcp_services(profile, "dev.ucp.shopping", version=target_version, service_schema=service_schema_url, allow_omitted_schema=True)
            if len(services) != 1 or not isinstance(services[0].get("endpoint"), str):
                raise ProtocolError("Catalog MCP service is not supported")
            url = await _validate_endpoint(services[0]["endpoint"], session.company_host, authorize_destination)
            roots = [schema_url, ext_schema_url] if use_shopify_ext else [schema_url]
            registry = await _load_and_validate_ucp_profiles(
                client, roots, business_ucp, platform_ucp, target_version,
                cached_schema_registry=_cached_schema_registry)
            request_ref = (ext_schema_url + "#/$defs/dev.ucp.shopping.catalog.search/$defs/search_request"
                           if use_shopify_ext else schema_url + "#/$defs/search_request")
            response_ref = (ext_schema_url + "#/$defs/dev.ucp.shopping.catalog.search/$defs/search_response"
                            if use_shopify_ext else schema_url + "#/$defs/search_response")
            body = {"query": query}
            Draft202012Validator({"$ref": request_ref}, registry=registry).validate(body)
            await _assert_safe_url(url)
            coverage_sid = await _check_ask_coverage(session)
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
                    require_modern_mcp=_is_listed_mcp_endpoint(url, company), operator_signer=operator_signer,
                    session=session)
            _validate_negotiated_capabilities(result, profile, platform, capability=CAPABILITY,
                version=target_version, invalid_message="Catalog capability was not negotiated",
                require_exact_entry=True, require_extension=EXTENSION if use_shopify_ext else None,
                forbid_extension=None if use_shopify_ext else EXTENSION)
            return result


class _UCPSessionView:
    def __init__(self, *, session: Any, delegation: Any, client_id: str, sid: str, user_id: str, operator_signer: Any) -> None:
        self._session = session
        self.delegation = delegation
        self.signer = getattr(session, "signer", None)
        self.client_id = client_id
        self.sid = sid
        self.user_id = user_id
        self.extensions = '"ucp";v="1"'
        self.operator_signer = operator_signer

    def build_headers(self, *, method: str, url: str, issuer: str | None, poppy_version: str,
                      body_bytes: bytes = b"", has_body: bool = False, extra_headers: Mapping[str, str] | None = None,
                      sid: str | None = None) -> dict[str, str]:
        headers = _build_signed_headers(self, method=method, url=url, issuer=issuer, poppy_version=poppy_version,
            body_bytes=body_bytes, has_body=has_body, extra_headers=extra_headers,
            refresh_delegation=self.signer is not None, sid=sid)
        if self._session is not None:
            self._session.delegation = self.delegation
        return headers


async def _mcp_call(client, *, url, poppy_version, delegation, client_id, company, sid, user_id,
                    platform_profile_url, tool, arguments, validate, retry_session=True,
                    require_modern_mcp=False, operator_signer=None, operation="Catalog", session=None):
    mcp_session = None
    protocol_version = None
    origin = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
    view = _UCPSessionView(session=session, delegation=delegation, client_id=client_id,
        sid=sid, user_id=user_id, operator_signer=operator_signer)

    def parse(data):
        return _parse_json_strict(data, reject_duplicates=True)

    async def call_once(message):
        nonlocal mcp_session
        _check_rate_limit(origin, rate_limited=_rate_limited)
        body_bytes = _json(message)
        digest = base64.b64encode(hashlib.sha256(body_bytes).digest()).decode("ascii")
        extra_headers: dict[str, str] = {"Accept": "application/json, text/event-stream",
            "Content-Digest": f"sha-256=:{digest}:", "Request-Id": str(uuid.uuid4()),
            "UCP-Agent": f'profile="{platform_profile_url}"'}
        if mcp_session and message.get("method") != "initialize":
            extra_headers["Mcp-Session-Id"] = mcp_session
        if message.get("method") != "initialize" and protocol_version is not None:
            extra_headers["MCP-Protocol-Version"] = protocol_version
        headers = view.build_headers(
            method="POST", url=url, issuer=company.identifier, poppy_version=poppy_version,
            body_bytes=body_bytes, has_body=True, extra_headers=extra_headers)
        async with client.stream("POST", url, content=body_bytes, headers=headers, follow_redirects=False, timeout=20) as response:
            if message.get("method") == "initialize" and response.status_code == 200:
                session_id = response.headers.get("mcp-session-id")
                if session_id is not None and not _MCP_SESSION_ID.fullmatch(session_id):
                    raise ProtocolError("Invalid MCP session ID")
                mcp_session = session_id
            if response.status_code == 429:
                _raise_rate_limit(origin, response, rate_limited=_rate_limited)
            if response.status_code in (401, 403):
                auth_error, required_scope, resource_metadata = _extract_auth_challenge(response.headers)
                if response.status_code == 403 and response.headers.get("content-encoding", "identity").lower() == "identity":
                    try:
                        err_bytes = bytes(await asyncio.wait_for(
                            _read_bounded_bytes(response, 65536, ProtocolError("Response too large")), timeout=20))
                        err_doc = parse(err_bytes) if err_bytes else None
                    except (ValueError, UnicodeDecodeError, ProtocolError, asyncio.TimeoutError):
                        err_doc = None
                    _raise_if_extension_required(response.status_code, err_doc, message=f"{operation} request requires an extension")
                if auth_error or required_scope or resource_metadata:
                    raise ProtocolError(f"{operation} request rejected", status_code=response.status_code,
                                        code=auth_error or ("insufficient_scope" if response.status_code == 401 else "protocol_error"),
                                        required_scope=required_scope, resource_metadata=resource_metadata)
                raise ProtocolError(f"{operation} request rejected", status_code=response.status_code)
            if response.status_code not in (200, 202, 400):
                raise ProtocolError(f"{operation} request rejected", status_code=response.status_code)
            _assert_identity_encoding(response, ProtocolError(f"Compressed {operation.lower()} response is not supported"), strip=False)

            async def read_body():
                event_stream = response.headers.get("content-type", "").split(";")[0].strip().lower() == "text/event-stream"
                request_id = message.get("id")
                if event_stream and request_id is not None:
                    payload, _ = await _read_sse_jsonrpc(response, request_id,
                        too_large_message=f"{operation} response too large",
                        empty_message="MCP response stream ended without a result",
                        parse=parse, require_result_or_error=False)
                    return payload
                return bytes(await _read_bounded_bytes(response, 1024 * 1024, ProtocolError(f"{operation} response too large")))
            data = await asyncio.wait_for(read_body(), timeout=20)
            return response.status_code, response.headers, data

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
        _check_rate_limit(origin, rate_limited=_rate_limited)
        await _assert_safe_url(url)
        headers = view.build_headers(
            method="DELETE", url=url, issuer=company.identifier, poppy_version=poppy_version,
            sid=session_sid,
            extra_headers={"Mcp-Session-Id": session_id,
                "MCP-Protocol-Version": protocol_version or _MCP_PROTOCOL_VERSION,
                "UCP-Agent": f'profile="{platform_profile_url}"'},
        )
        try:
            async with client.stream("DELETE", url, headers=headers, follow_redirects=False, timeout=20) as response:
                if response.status_code == 429:
                    _raise_rate_limit(origin, response, rate_limited=_rate_limited)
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
                    sid = view.sid = secrets.token_urlsafe(24)
                    continue
                raise ProtocolError(f"{operation} request rejected", status_code=status, code=code or "protocol_error")
            return status, headers, data, sent_id
        raise ProtocolError(f"{operation} request rejected")

    try:
        status, _, data, init_id = await call({"jsonrpc": "2.0", "method": "initialize", "params": {
            "protocolVersion": _MCP_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "poppy-agent", "version": __version__}}}, expect_id=True)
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
