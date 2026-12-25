"""Discover companies through the Personal Agent Protocol."""

import asyncio
import contextlib
import copy
import importlib.metadata
import ipaddress
import json
import math
import posixpath
import re
import socket
import ssl
import threading
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal, TypedDict
from urllib.parse import unquote, urljoin, urlsplit

import httpcore
import httpx

try:
    __version__ = importlib.metadata.version("poppy-agent")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "DiscoveryError",
    "DiscoveryResult",
    "DiscoveryResultDict",
    "FeedbackNotSent",
    "FeedbackOutcomeUnknown",
    "OrganizationInfo",
    "OutcomeUnknownError",
    "PoppyError",
    "__version__",
    "discover",
    "discover_async",
    "discover_ucp_async",
    "supports_signed_out_conversation",
    "tasks_endpoint_status",
    "validate_domain",
    "validate_public_https_url",
]


class PoppyError(Exception):
    """Base class for all Poppy SDK errors."""


class OutcomeUnknownError(PoppyError):
    """Base class for errors where a remote action's delivery outcome is unknown."""


class DiscoveryError(PoppyError):
    """A safe error from discovery; ``code`` is suitable for programmatic use."""

    def __init__(self, code: str, message: str, *, status_code: int | None = None, retry_after: int | None = None, rate_limit_url: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after
        self.rate_limit_url = rate_limit_url


class FeedbackOutcomeUnknown(OutcomeUnknownError):
    """A feedback report may have reached the company; do not automatically resend it."""


class FeedbackNotSent(PoppyError):
    """Feedback was not dispatched, including after an approval callback ran."""


class _OrganizationInfoRequired(TypedDict):
    name: str
    domain: str


class OrganizationInfo(_OrganizationInfoRequired, total=False):
    logo_uri: str


class DiscoveryResultDict(TypedDict):
    input_domain: str
    source_url: str
    protocol_version: str
    organization: dict[str, Any]
    interfaces: dict[str, Any]
    document: dict[str, Any]
    document_source_url: str | None
    identifier: str | None
    issuer_metadata: dict[str, Any] | None
    protected_resource_metadata: dict[str, Any] | None


class _AddressLookupFailed(DiscoveryError):
    """The resolver did not return address records."""


_rate_limits: dict[str, float] = {}
_rate_lock = threading.Lock()
_rate_checks = 0
_MAX_RETRY_AFTER = 86400
_MAX_JSON_DEPTH = 64
_RFC3339_RE = re.compile(
    r"^([0-9]{4})-([0-9]{2})-([0-9]{2})[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]+))?([Zz]|[+-][0-9]{2}:[0-9]{2})$",
    re.ASCII,
)
_DOMAIN_RE = re.compile(
    r"(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\Z",
    re.ASCII)


def validate_domain(domain: Any) -> str:
    """Validate and normalize a DNS hostname (lowercase, at most one trailing dot stripped)."""
    if not isinstance(domain, str) or not domain or not domain.isascii():
        raise ValueError("Domain must be a valid hostname")
    candidate = domain[:-1] if domain.endswith(".") else domain
    normalized = candidate.lower()
    if not _DOMAIN_RE.fullmatch(normalized):
        raise ValueError("Domain must be a valid hostname")
    return normalized


def _validate_domain_for_discovery(domain: Any) -> str:
    try:
        return validate_domain(domain)
    except ValueError as exc:
        raise DiscoveryError("invalid_domain", "Domain must be a hostname") from exc


def _decode_path(path: str) -> str:
    decoded = path
    for _ in range(4):
        step = unquote(decoded)
        if step == decoded:
            break
        decoded = step
    return decoded


def _norm_path(path: str) -> str:
    normalized = posixpath.normpath(_decode_path(path) or "/")
    return normalized if normalized.startswith("/") else "/" + normalized


def _has_extension(document: Any, name: str, version: str) -> bool:
    extensions = document.get("extensions") if isinstance(document, dict) else None
    versions = extensions.get(name) if isinstance(extensions, dict) else None
    return isinstance(versions, list) and any(isinstance(item, dict) and item.get("version") == version for item in versions)


def _same_host(url: Any, host: str) -> bool:
    try:
        return isinstance(url, str) and urlsplit(url).hostname == host
    except ValueError:
        return False


def _extract_interfaces(document: dict[str, Any]) -> dict[str, Any]:
    return {key: document[key] for key in ("agent", "apis", "web") if key in document}


def _validate_supported_versions(document: dict[str, Any]) -> dict[str, str]:
    versions = document.get("supported_versions", {})
    if not isinstance(versions, dict) or any(not isinstance(url, str) for url in versions.values()):
        raise DiscoveryError("invalid_document", "Invalid supported versions")
    return versions


def tasks_endpoint_status(
    company: Any,
) -> Literal["available", "coverage_not_advertised", "invalid_tasks_endpoint", "unsupported_protocol"]:
    """Report whether *company* advertises a valid Poppy 1.x task-coverage endpoint."""
    version = getattr(company, "protocol_version", None)
    if not isinstance(version, str) or not version.startswith("1."):
        return "unsupported_protocol"
    document = getattr(company, "document", None)
    if not isinstance(document, dict) or "tasks" not in document:
        return "coverage_not_advertised"
    tasks = document["tasks"]
    endpoint = tasks.get("endpoint") if isinstance(tasks, dict) else None
    return "available" if _is_https_url(endpoint) else "invalid_tasks_endpoint"


def supports_signed_out_conversation(company: Any) -> bool:
    """Return True if *company* advertises any Poppy 1.x conversation usable without sign-in."""
    version = getattr(company, "protocol_version", None)
    if not isinstance(version, str) or not version.startswith("1."):
        return False
    interfaces = getattr(company, "interfaces", None)
    if isinstance(interfaces, dict):
        agent = interfaces.get("agent")
    else:
        document = getattr(company, "document", None)
        agent = document.get("agent") if isinstance(document, dict) else None
    protocols = agent.get("protocols", []) if isinstance(agent, dict) else []
    if not isinstance(protocols, list):
        return False
    return any(
        isinstance(item, dict) and item.get("type") == "poppy" and item.get("access") != "signed_in"
        for item in protocols
    )


def _parse_rfc3339(value: Any) -> datetime:
    """Parse a strict RFC 3339 timestamp with explicit timezone across Python 3.10–3.14."""
    if not isinstance(value, str):
        raise ValueError("Invalid RFC 3339 timestamp")
    match = _RFC3339_RE.fullmatch(value)
    if match is None:
        raise ValueError("Invalid RFC 3339 timestamp")
    year, month, day, hour, minute, second = (int(match.group(i)) for i in range(1, 7))
    frac = match.group(7)
    microsecond = int(frac[:6].ljust(6, "0")) if frac else 0
    tz_raw = match.group(8)
    if tz_raw in ("Z", "z"):
        tz = timezone.utc
    else:
        sign = 1 if tz_raw[0] == "+" else -1
        tz_h, tz_m = int(tz_raw[1:3]), int(tz_raw[4:6])
        if tz_h > 23 or tz_m > 59:
            raise ValueError("Invalid RFC 3339 timezone offset")
        tz = timezone(timedelta(hours=sign * tz_h, minutes=sign * tz_m))
    return datetime(year, month, day, hour, minute, second, microsecond, tzinfo=tz)


def _rate_limited(url: str, retry_after: float | None = None) -> int:
    global _rate_checks
    with _rate_lock:
        now = time.monotonic()
        _rate_checks += 1
        if _rate_checks % 256 == 0:
            for key, deadline in list(_rate_limits.items()):
                if deadline <= now:
                    del _rate_limits[key]
        if _rate_limits.get(url, now) <= now:
            _rate_limits.pop(url, None)
        if retry_after is not None:
            delay = float(_MAX_RETRY_AFTER) if not math.isfinite(retry_after) else max(0.0, min(float(retry_after), float(_MAX_RETRY_AFTER)))
            existing = _rate_limits.get(url, 0.0)
            if delay > 0.0 and now + delay > existing:
                _rate_limits[url] = now + delay
                return math.ceil(delay)
        deadline = _rate_limits.get(url, now)
    remaining = min(max(0.0, deadline - now), float(_MAX_RETRY_AFTER))
    if remaining <= 0.0:
        return 0
    return max(1, math.ceil(remaining - math.ulp(deadline)))


def _retry_delay(value):
    try:
        if re.fullmatch(r'[0-9]+', value):
            digits = value.lstrip('0') or '0'
            return min(int(digits), _MAX_RETRY_AFTER) if len(digits) <= 10 else _MAX_RETRY_AFTER
        when = parsedate_to_datetime(value)
        return min(float(_MAX_RETRY_AFTER), max(0.0, (when - datetime.now(timezone.utc)).total_seconds()))
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass
class DiscoveryResult:
    input_domain: str
    source_url: str
    protocol_version: str
    organization: dict[str, Any]
    interfaces: dict[str, Any]
    document: dict[str, Any]
    document_source_url: str | None = None
    identifier: str | None = None
    issuer_metadata: dict[str, Any] | None = None
    protected_resource_metadata: dict[str, Any] | None = None

    def to_dict(self) -> DiscoveryResultDict:
        return asdict(self)  # type: ignore[return-value]


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def _resolve_addresses(host: str) -> list[str]:
    try:
        records = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(str(record[4][0]) for record in records))
        if not addresses or any(not _is_public_address(address) for address in addresses):
            raise DiscoveryError("unsafe_address", "URL resolves to a non-public address")
        return addresses
    except OSError as exc:
        raise _AddressLookupFailed("unsafe_address", "Could not resolve a public address") from exc
    except ValueError as exc:
        raise DiscoveryError("unsafe_address", "Could not resolve a public address") from exc


async def _assert_safe_url(url: str, authorize_url: Callable[[str], bool] | None = None):
    if not _is_https_url(url):
        raise DiscoveryError("invalid_url", "Expected a public HTTPS URL")
    host = urlsplit(url).hostname
    if not host:
        raise DiscoveryError("invalid_url", "Expected a public HTTPS URL")
    await _resolve_addresses(host)
    await _authorize_url(url, authorize_url)


async def validate_public_https_url(url: str, *, authorize_url: Callable[[str], bool] | None = None) -> None:
    """Validate that *url* is a public HTTPS URL and passes *authorize_url*."""
    await _assert_safe_url(url, authorize_url=authorize_url)


async def _authorize_url(url, authorize_url):
    if authorize_url is not None:
        try:
            allowed = await asyncio.to_thread(authorize_url, url)
        except Exception as exc:
            raise DiscoveryError("url_not_authorized", "URL authorization failed") from exc
        if allowed is not True:
            raise DiscoveryError("url_not_authorized", "URL was not authorized")


async def _authorize_cross_host(url: str | Callable[[], str], expected_host: str,
    authorize_destination: Callable[[str], bool] | None, error: Exception, *, target_host: str | None = None,
    strip_trailing_dot: bool = False) -> None:
    """Authorize *url* if its host differs from *expected_host*, raising *error* when no policy is provided."""
    resolved_url: str | None = None
    if target_host is not None:
        host: str | None = target_host
    else:
        resolved_url = url() if callable(url) else url
        host = urlsplit(resolved_url).hostname
    if not host:
        same_host = False
    elif strip_trailing_dot:
        same_host = host.lower().rstrip(".") == expected_host.lower().rstrip(".")
    else:
        same_host = host.lower() == expected_host.lower()
    if not same_host:
        if authorize_destination is None:
            raise error
        if resolved_url is None:
            resolved_url = url() if callable(url) else url
        await _authorize_url(resolved_url, authorize_destination)


def _resolve_verified_issuer(metadata: Any, *, resource: str, doc_issuer: str | None,
    initial_issuer: str | None) -> tuple[str | None, str | None]:
    if metadata is None:
        if doc_issuer is not None:
            raise DiscoveryError("invalid_metadata", "Issuer is not verified")
        return None, None
    if not isinstance(metadata, dict):
        raise DiscoveryError("invalid_metadata", "Invalid protected resource metadata")
    servers = metadata.get("authorization_servers", [])
    if metadata.get("resource") != resource or not isinstance(servers, list) or any(not isinstance(x, str) for x in servers):
        raise DiscoveryError("invalid_metadata", "Invalid protected resource metadata")
    for server in servers:
        if not _is_https_url(server, allow_query=False):
            raise DiscoveryError("invalid_metadata", "Invalid issuer")
    if len(servers) > 1 and initial_issuer is None:
        raise DiscoveryError("invalid_metadata", "Initial document must select an issuer")
    issuer = servers[0] if len(servers) == 1 and doc_issuer is None else doc_issuer
    if (servers and issuer not in servers) or (not servers and issuer is not None):
        raise DiscoveryError("invalid_metadata", "Issuer is not verified")
    if not issuer:
        return None, None
    try:
        issuer_url = _well_known_url(issuer, "oauth-authorization-server")
    except ValueError as exc:
        raise DiscoveryError("invalid_metadata", "Invalid issuer") from exc
    return issuer, issuer_url


def _validate_issuer_metadata(issuer_metadata: Any, *, issuer: str, resource: str) -> None:
    if not isinstance(issuer_metadata, dict):
        raise DiscoveryError("invalid_metadata", "Issuer is not verified")
    resources = issuer_metadata.get("protected_resources")
    grants = issuer_metadata.get("grant_types_supported")

    def matches_resource(value: Any) -> bool:
        if not isinstance(value, str):
            return False
        try:
            return httpx.URL(value) == httpx.URL(resource)
        except (httpx.InvalidURL, ValueError):
            return False

    if (issuer_metadata.get("issuer") != issuer or not isinstance(resources, list)
            or not any(matches_resource(value) for value in resources) or not isinstance(grants, list)
            or "refresh_token" not in grants):
        raise DiscoveryError("invalid_metadata", "Issuer is not verified")
    required = ["token_endpoint", "revocation_endpoint"]
    if "authorization_code" in grants:
        required.append("authorization_endpoint")
    if "urn:ietf:params:oauth:grant-type:device_code" in grants:
        required.append("device_authorization_endpoint")
    for field in required:
        if not _is_https_url(issuer_metadata.get(field)):
            raise DiscoveryError("invalid_metadata", "Invalid issuer metadata")


def _validate_signed_in_protocols(document: dict[str, Any], *, issuer: str | None) -> None:
    auth = document.get("auth", {})
    for protocol in document.get("agent", {}).get("protocols", []):
        if protocol.get("access") == "signed_in" and (not issuer or auth.get("disabled") is True):
            raise DiscoveryError("invalid_document", "Sign-in requires an enabled issuer")


def _validate_discovery_result(company: DiscoveryResult, domain: str) -> DiscoveryResult | None:
    """Validate and snapshot a caller-supplied ``DiscoveryResult`` before reusing it in a session.

    Returns ``None`` when a structurally valid snapshot advertises multiple authorization servers,
    signaling the caller to run fresh discovery so root-document issuer selection is verified.
    """
    normalized_domain = _validate_domain_for_discovery(domain)
    if not isinstance(company, DiscoveryResult):
        raise TypeError("company must be a DiscoveryResult")
    snapshot = copy.deepcopy(company)
    if not isinstance(snapshot.input_domain, str) or snapshot.input_domain.lower().rstrip(".") != normalized_domain:
        raise ValueError("DiscoveryResult domain does not match requested domain")
    if not _is_https_url(snapshot.source_url, allow_query=False):
        raise DiscoveryError("invalid_url", "Expected a public HTTPS discovery URL")
    parsed = urlsplit(snapshot.source_url)
    host = parsed.hostname
    if parsed.path != "/.well-known/poppy.json" or not host:
        raise DiscoveryError("invalid_redirect", "Discovery must end at the well-known path")
    if not isinstance(snapshot.document, dict):
        raise DiscoveryError("invalid_document", "Invalid discovery document")
    if not _is_compatible_version(snapshot.protocol_version):
        raise DiscoveryError("version_unsupported", "No compatible protocol version")
    _validate_document(snapshot.document, host)
    if snapshot.document.get("protocol_version") != snapshot.protocol_version:
        raise DiscoveryError("invalid_document", "Protocol version does not match document")
    if snapshot.organization != snapshot.document.get("organization"):
        raise DiscoveryError("invalid_document", "Organization does not match document")
    if snapshot.interfaces != _extract_interfaces(snapshot.document):
        raise DiscoveryError("invalid_document", "Interfaces do not match document")
    doc_source = snapshot.document_source_url
    if not isinstance(doc_source, str) or not _is_https_url(doc_source):
        raise DiscoveryError("invalid_document", "Invalid document source URL")
    from_version_doc = doc_source != snapshot.source_url
    if not from_version_doc:
        versions = _validate_supported_versions(snapshot.document)
        selected_ver = _version(snapshot.protocol_version)
        for version in versions:
            if _is_compatible_version(version) and _version(version) > selected_ver:
                raise DiscoveryError("invalid_document", "Discovery result did not select highest compatible version")
    else:
        if not _same_host(doc_source, host) or "supported_versions" in snapshot.document:
            raise DiscoveryError("invalid_document", "Version document does not match")
    resource = f"https://{host.lower()}"
    auth = snapshot.document.get("auth", {})
    doc_issuer = auth.get("issuer")
    issuer, _ = _resolve_verified_issuer(snapshot.protected_resource_metadata, resource=resource,
        doc_issuer=doc_issuer, initial_issuer=doc_issuer)
    if issuer:
        _validate_issuer_metadata(snapshot.issuer_metadata, issuer=issuer, resource=resource)
    elif snapshot.issuer_metadata is not None:
        raise DiscoveryError("invalid_metadata", "Issuer is not verified")
    if snapshot.identifier != (issuer or resource):
        raise DiscoveryError("invalid_metadata", "Discovery identifier does not match verified issuer or resource")
    _validate_signed_in_protocols(snapshot.document, issuer=issuer)
    # Multi-issuer protected resources depend on the root document's initial issuer selection;
    # fall back to fresh discovery rather than trusting caller-supplied multi-issuer provenance.
    if (isinstance(snapshot.protected_resource_metadata, dict)
            and len(snapshot.protected_resource_metadata.get("authorization_servers", [])) > 1):
        return None
    return snapshot


def _parse_json_strict(body: bytes | bytearray | str, *, reject_duplicates: bool = False) -> Any:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def finite_float(raw: str) -> float:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        return value

    kwargs: dict[str, Any] = {"parse_constant": lambda value: (_ for _ in ()).throw(ValueError(value)),
        "parse_float": finite_float}
    if reject_duplicates:
        kwargs["object_pairs_hook"] = unique_pairs
    try:
        data = json.loads(body, **kwargs)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    if isinstance(data, (dict, list)):
        stack: list[tuple[Any, int]] = [(data, 1)]
        while stack:
            current, depth = stack.pop()
            if depth > _MAX_JSON_DEPTH:
                raise ValueError("JSON nesting too deep")
            if isinstance(current, dict):
                for value in current.values():
                    if isinstance(value, (dict, list)):
                        stack.append((value, depth + 1))
            elif isinstance(current, list):
                for value in current:
                    if isinstance(value, (dict, list)):
                        stack.append((value, depth + 1))
    return data


def _parse_json_object(body: bytes | bytearray) -> dict[str, Any]:
    data = _parse_json_strict(body, reject_duplicates=True)
    if not isinstance(data, dict):
        raise ValueError("JSON root must be an object")
    return data


def _interleave_addresses(addresses: list[str]) -> list[str]:
    if len(addresses) <= 2:
        return addresses
    v6 = [addr for addr in addresses if ":" in addr]
    v4 = [addr for addr in addresses if ":" not in addr]
    if not v6 or not v4:
        return addresses
    first, second = (v6, v4) if ":" in addresses[0] else (v4, v6)
    ordered: list[str] = []
    for i in range(max(len(first), len(second))):
        if i < len(first):
            ordered.append(first[i])
        if i < len(second):
            ordered.append(second[i])
    return ordered


class _PublicBackend(httpcore.AsyncNetworkBackend):
    def __init__(self):
        self.backend = httpcore.AnyIOBackend()

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        try:
            addresses = _interleave_addresses(await asyncio.wait_for(_resolve_addresses(host), timeout=timeout))
        except asyncio.TimeoutError as exc:
            raise httpcore.ConnectTimeout() from exc
        pending: set[asyncio.Task[Any]] = set()
        tasks: set[asyncio.Task[Any]] = set()
        winner: Any = None
        succeeded = False
        last_error: BaseException | None = None
        next_address = iter(addresses)
        delay = min(0.25, timeout / 2) if timeout is not None else 0.25
        try:
            while True:
                remaining = max(0, deadline - time.monotonic()) if deadline is not None else None
                if remaining == 0:
                    raise httpcore.ConnectTimeout()
                address = next(next_address, None)
                if address is not None:
                    task = asyncio.create_task(self.backend.connect_tcp(
                        address, port, remaining, local_address, socket_options))
                    pending.add(task)
                    tasks.add(task)
                if not pending:
                    raise last_error if last_error is not None else httpcore.ConnectError("Connection failed")
                wait = min(delay, remaining) if address is not None and remaining is not None else delay if address is not None else remaining
                done, pending = await asyncio.wait(pending, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    try:
                        stream = task.result()
                    except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                        last_error = exc
                    else:
                        if winner is None:
                            winner = stream
                if winner is not None:
                    succeeded = True
                    return winner
        finally:
            for task in pending:
                task.cancel()
            async def cleanup():
                results = await asyncio.gather(*tasks, return_exceptions=True)
                streams = [result for result in results if not isinstance(result, BaseException)
                           and (not succeeded or result is not winner)]
                errors = await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)
                for error in errors:
                    if isinstance(error, BaseException):
                        raise error

            cleanup_task = asyncio.create_task(cleanup())
            try:
                await asyncio.shield(cleanup_task)
            except BaseException:
                try:
                    await cleanup_task
                finally:
                    if succeeded and winner is not None:
                        await winner.aclose()
                raise

    async def connect_unix_socket(self, *args, **kwargs):
        raise DiscoveryError("invalid_url", "Unix sockets are not supported")

    async def sleep(self, seconds):
        await self.backend.sleep(seconds)


_HTTPCORE_EXCEPTIONS: tuple[tuple[type[BaseException], type[httpx.HTTPError]], ...] = (
    (httpcore.ConnectTimeout, httpx.ConnectTimeout),
    (httpcore.ReadTimeout, httpx.ReadTimeout),
    (httpcore.WriteTimeout, httpx.WriteTimeout),
    (httpcore.PoolTimeout, httpx.PoolTimeout),
    (httpcore.TimeoutException, httpx.TimeoutException),
    (httpcore.ConnectError, httpx.ConnectError),
    (httpcore.ReadError, httpx.ReadError),
    (httpcore.WriteError, httpx.WriteError),
    (httpcore.NetworkError, httpx.NetworkError),
    (httpcore.LocalProtocolError, httpx.LocalProtocolError),
    (httpcore.RemoteProtocolError, httpx.RemoteProtocolError),
    (httpcore.ProtocolError, httpx.ProtocolError),
    (httpcore.ProxyError, httpx.ProxyError),
    (httpcore.UnsupportedProtocol, httpx.UnsupportedProtocol),
)


@contextlib.contextmanager
def _map_httpcore_exceptions():
    try:
        yield
    except Exception as exc:
        for source_exc, target_exc in _HTTPCORE_EXCEPTIONS:
            if isinstance(exc, source_exc):
                raise target_exc(str(exc)) from exc
        raise


class _PublicResponseStream(httpx.AsyncByteStream):
    def __init__(self, stream: Any) -> None:
        self.stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _map_httpcore_exceptions():
            async for chunk in self.stream:
                yield chunk

    async def aclose(self) -> None:
        aclose = getattr(self.stream, "aclose", None)
        if callable(aclose):
            with _map_httpcore_exceptions():
                await aclose()


class _PublicTransport(httpx.AsyncBaseTransport):
    def __init__(self, *, backend: httpcore.AsyncNetworkBackend | None = None,
        ssl_context: ssl.SSLContext | None = None) -> None:
        self.pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context or httpx.create_ssl_context(trust_env=False), max_connections=100,
            max_keepalive_connections=20, keepalive_expiry=5.0, http1=True, http2=False, retries=0,
            network_backend=backend or _PublicBackend())

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not isinstance(request.stream, httpx.AsyncByteStream):
            raise TypeError("Expected an async request stream")
        req = httpcore.Request(
            method=request.method,
            url=httpcore.URL(scheme=request.url.raw_scheme, host=request.url.raw_host, port=request.url.port,
                target=request.url.raw_path),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        with _map_httpcore_exceptions():
            resp = await self.pool.handle_async_request(req)
        return httpx.Response(status_code=resp.status, headers=resp.headers,
            stream=_PublicResponseStream(resp.stream), extensions=resp.extensions)

    async def aclose(self) -> None:
        with _map_httpcore_exceptions():
            await self.pool.aclose()


def _safe_client(*, user_agent: str | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=_PublicTransport(), trust_env=False, follow_redirects=False, timeout=10,
        headers={"User-Agent": user_agent} if user_agent else {})


def _check_discovery_rate_limit(url: str) -> None:
    remaining = _rate_limited(url)
    if remaining > 0:
        raise DiscoveryError("http_error", "Metadata request failed", status_code=429, retry_after=remaining, rate_limit_url=url)


async def _fetch(client, url, authorize_url, *, redirects=False, optional=False):
    for _ in range(6):
        try:
            url = str(httpx.URL(url))
        except (httpx.InvalidURL, ValueError) as exc:
            raise DiscoveryError("invalid_url", "Expected a public HTTPS URL") from exc
        _check_discovery_rate_limit(url)
        try:
            await asyncio.wait_for(_assert_safe_url(url), timeout=15)
        except asyncio.TimeoutError as exc:
            raise DiscoveryError("network_error", "Metadata request timed out") from exc
        await _authorize_url(url, authorize_url)
        try:
            document, location = await asyncio.wait_for(
                _fetch_response(client, url, redirects=redirects, optional=optional), timeout=15)
        except asyncio.TimeoutError as exc:
            raise DiscoveryError("network_error", "Metadata request timed out") from exc
        if location is None:
            return document, url
        url = urljoin(url, location)
    raise DiscoveryError("invalid_redirect", "Too many redirects")


def _assert_identity_encoding(response: httpx.Response, error: Exception, *, strip: bool = True) -> None:
    encoding = response.headers.get("content-encoding", "identity").lower()
    if (encoding.strip() if strip else encoding) != "identity":
        raise error


async def _read_bounded_bytes(response: httpx.Response, max_bytes: int, error: Exception) -> bytearray:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > max_bytes:
            raise error
        body.extend(chunk)
    return body


async def _read_identity_body(response: httpx.Response, max_bytes: int, compressed_error: Exception, too_large_error: Exception, *, strip: bool = True) -> bytearray:
    _assert_identity_encoding(response, compressed_error, strip=strip)
    return await _read_bounded_bytes(response, max_bytes, too_large_error)


def _read_identity_body_sync(response: httpx.Response, max_bytes: int, compressed_error: Exception, too_large_error: Exception, *, strip: bool = True) -> bytearray:
    _assert_identity_encoding(response, compressed_error, strip=strip)
    body = bytearray()
    for chunk in response.iter_bytes():
        if len(body) + len(chunk) > max_bytes:
            raise too_large_error
        body.extend(chunk)
    return body


async def _fetch_response(client, url, *, redirects, optional):
    try:
        _check_discovery_rate_limit(url)
        async with client.stream("GET", url, headers={"Accept-Encoding": "identity", "Cache-Control": "no-cache"}) as response:
            if response.status_code == 429:
                delay = _retry_delay(response.headers.get('retry-after', ''))
                remaining = _rate_limited(url, delay) if delay is not None else None
                raise DiscoveryError("http_error", "Metadata request failed", status_code=429, retry_after=remaining, rate_limit_url=url)
            if response.is_redirect:
                if not redirects or not response.headers.get("location"):
                    raise DiscoveryError("invalid_redirect", "Unexpected redirect")
                return None, response.headers["location"]
            if optional and response.status_code == 404:
                return None, None
            if response.status_code != 200:
                raise DiscoveryError("http_error", "Metadata request failed", status_code=response.status_code)
            body = await _read_identity_body(response, 1024 * 1024,
                DiscoveryError("invalid_document", "Compressed metadata is not supported"),
                DiscoveryError("response_too_large", "Metadata response is too large"), strip=False)
        try:
            document = _parse_json_object(body)
        except (ValueError, UnicodeDecodeError) as exc:
            raise DiscoveryError("invalid_document", "Metadata is not valid JSON") from exc
        return document, None
    except httpx.HTTPError as exc:
        raise DiscoveryError("network_error", "Metadata request failed") from exc


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", value):
        raise DiscoveryError("invalid_document", "Invalid protocol version")
    if any(len(part) > 4300 for part in value.split(".")):
        raise DiscoveryError("invalid_document", "Invalid protocol version")
    try:
        return tuple(map(int, value.split(".")))
    except ValueError as exc:
        raise DiscoveryError("invalid_document", "Invalid protocol version") from exc


def _is_https_url(value: Any, *, allow_query: bool = True) -> bool:
    if not isinstance(value, str) or not 1 <= len(value) <= 4096:
        return False
    if "\\" in value or any(ord(c) < 0x21 or ord(c) == 0x7f for c in value):
        return False
    try:
        parsed = urlsplit(value)
        if not (parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None
                and parsed.password is None and parsed.port in (None, 443) and not parsed.fragment
                and (allow_query or not parsed.query)):
            return False
        httpx.URL(value)
        return True
    except (ValueError, httpx.InvalidURL):
        return False


def _well_known_url(base_url: str, suffix: str) -> str:
    if not _is_https_url(base_url, allow_query=False):
        raise ValueError("Invalid well-known base URL")
    parts = urlsplit(base_url)
    if "\\" in parts.path or "//" in parts.path:
        raise ValueError("Invalid well-known path")
    for segment in parts.path.split("/"):
        decoded = unquote(segment)
        if (segment in (".", "..") or decoded in (".", "..") or "/" in decoded or "\\" in decoded
                or "%" in decoded or any(ord(c) < 0x21 or ord(c) == 0x7f for c in decoded)):
            raise ValueError("Invalid well-known path")
    path = parts.path.rstrip("/")
    expected_path = f"/.well-known/{suffix}{path}"
    candidate = f"{parts.scheme}://{parts.netloc}{expected_path}"
    try:
        normalized = str(httpx.URL(candidate))
    except (ValueError, httpx.InvalidURL) as exc:
        raise ValueError("Invalid well-known URL") from exc
    if urlsplit(normalized).path != expected_path:
        raise ValueError("Invalid well-known path")
    return normalized


def _validate_document(document, host):
    _version(document.get("protocol_version"))
    org = document.get("organization")
    if not isinstance(org, dict) or not isinstance(org.get("name"), str) or not isinstance(org.get("domain"), str):
        raise DiscoveryError("invalid_document", "Invalid organization")
    if org["domain"].lower() != host.lower():
        raise DiscoveryError("organization_domain_mismatch", "Organization domain does not match document host")
    if "logo_uri" in org and not _is_https_url(org["logo_uri"]):
        raise DiscoveryError("invalid_document", "Invalid organization logo_uri")
    if not any(key in document for key in ("agent", "apis", "web")):
        raise DiscoveryError("invalid_document", "No interfaces advertised")
    for key, expected in (("agent", dict), ("apis", list), ("web", dict), ("auth", dict)):
        if key in document and not isinstance(document[key], expected):
            raise DiscoveryError("invalid_document", "Invalid discovery field")
    if "tasks" in document:
        tasks = document["tasks"]
        if not isinstance(tasks, dict) or not _is_https_url(tasks.get("endpoint")):
            raise DiscoveryError("invalid_document", "Invalid tasks endpoint")
    if "extensions" in document:
        extensions = document["extensions"]
        if (not isinstance(extensions, dict)
                or any(not isinstance(entries, list)
                       or any(not isinstance(item, dict) or ("endpoint" in item and not _is_https_url(item["endpoint"]))
                              for item in entries)
                       for entries in extensions.values())):
            raise DiscoveryError("invalid_document", "Invalid extensions")

    agent = document.get("agent", {})
    protocols = agent.get("protocols", [])
    if not isinstance(protocols, list):
        raise DiscoveryError("invalid_document", "Invalid conversation protocols")
    for entry in protocols:
        if (not isinstance(entry, dict) or not isinstance(entry.get("type"), str)
                or ("description" in entry and not isinstance(entry["description"], str))
                or not _is_https_url(entry.get("endpoint"))):
            raise DiscoveryError("invalid_document", "Invalid conversation protocol")
    for entry in document.get("apis", []):
        if (not isinstance(entry, dict) or not isinstance(entry.get("type"), str)
                or ("description" in entry and not isinstance(entry["description"], str))
                or not _is_https_url(entry.get("url"))):
            raise DiscoveryError("invalid_document", "Invalid API")
    web = document.get("web", {})
    for field in ("disabled", "unscoped"):
        if field in web and not isinstance(web[field], bool):
            raise DiscoveryError("invalid_document", "Invalid web field")
    if "browser_session_endpoint" in web and not _is_https_url(web["browser_session_endpoint"]):
        raise DiscoveryError("invalid_document", "Invalid browser endpoint")
    if web.get("disabled") is True and ("browser_session_endpoint" in web or not (protocols or document.get("apis"))):
        raise DiscoveryError("invalid_document", "Disabled web requires another interface")
    auth = document.get("auth", {})
    if "issuer" in auth and not _is_https_url(auth["issuer"]):
        raise DiscoveryError("invalid_document", "Invalid issuer")
    if "disabled" in auth and not isinstance(auth["disabled"], bool):
        raise DiscoveryError("invalid_document", "Invalid auth field")


def _is_compatible_version(version: Any) -> bool:
    major, minor = _version(version)
    return major == 1 or (major == 0 and minor == 4)


async def discover_async(domain: str, *, authorize_url: Callable[[str], bool] | None = None, user_agent: str | None = None) -> DiscoveryResult:
    """Discover advertised interfaces; callers must bound their authorization callback.

    Network deadlines do not include the synchronous authorization callback.
    """
    _validate_domain_for_discovery(domain)
    source = f"https://{domain}/.well-known/poppy.json"
    async with _safe_client(user_agent=user_agent) as client:
        document, source = await _fetch(client, source, authorize_url, redirects=True)
        parsed = urlsplit(source)
        if parsed.path != "/.well-known/poppy.json" or parsed.query or not parsed.hostname:
            raise DiscoveryError("invalid_redirect", "Discovery must end at the well-known path")
        host = parsed.hostname
        root_compatible = _is_compatible_version(document.get("protocol_version"))
        if root_compatible:
            _validate_document(document, host)
        versions = _validate_supported_versions(document)
        candidates = [(document["protocol_version"], None)] + list(versions.items())
        compatible = []
        for version, url in candidates:
            if _is_compatible_version(version):
                compatible.append((_version(version), version, url))
        if not compatible:
            raise DiscoveryError("version_unsupported", "No compatible protocol version")
        if not root_compatible:
            org = document.get("organization")
            if not isinstance(org, dict) or not isinstance(org.get("domain"), str):
                raise DiscoveryError("invalid_document", "Missing organization domain")
            if org["domain"].lower() != host.lower():
                raise DiscoveryError("organization_domain_mismatch", "Organization domain does not match document host")
            initial_auth = document.get("auth", {})
            if not isinstance(initial_auth, dict):
                raise DiscoveryError("invalid_document", "Invalid auth field")
            if "issuer" in initial_auth and not _is_https_url(initial_auth["issuer"]):
                raise DiscoveryError("invalid_document", "Invalid issuer")
            initial_issuer = initial_auth.get("issuer")
        else:
            initial_issuer = document.get("auth", {}).get("issuer")
        _, selected, selected_url = max(compatible, key=lambda item: item[0])
        if selected_url is not None:
            if not _same_host(selected_url, host):
                raise DiscoveryError("invalid_document", "Version document must be on the same host")
            document, _ = await _fetch(client, selected_url, authorize_url)
            _validate_document(document, host)
            if (document["protocol_version"] != selected or "supported_versions" in document
                    or (initial_issuer is not None and document.get("auth", {}).get("issuer", initial_issuer) != initial_issuer)):
                raise DiscoveryError("invalid_document", "Version document does not match")
        resource = f"https://{host.lower()}"
        metadata, _ = await _fetch(client, resource + "/.well-known/oauth-protected-resource", authorize_url, optional=True)
        auth = document.get("auth", {})
        issuer, issuer_url = _resolve_verified_issuer(metadata, resource=resource, doc_issuer=auth.get("issuer"),
            initial_issuer=initial_issuer)
        issuer_metadata = None
        if issuer and issuer_url:
            issuer_metadata, _ = await _fetch(client, issuer_url, authorize_url)
            _validate_issuer_metadata(issuer_metadata, issuer=issuer, resource=resource)
        if initial_issuer is not None and initial_issuer != issuer:
            raise DiscoveryError("invalid_metadata", "Version documents select different issuers")
        _validate_signed_in_protocols(document, issuer=issuer)
        return DiscoveryResult(domain, source, document["protocol_version"], document["organization"],
                               _extract_interfaces(document), document,
                               selected_url or source, issuer or resource, issuer_metadata, metadata)


def discover(domain: str, *, authorize_url: Callable[[str], bool] | None = None, user_agent: str | None = None) -> DiscoveryResult:
    """Synchronous discovery; async callers can use :func:`discover_async`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(discover_async(domain, authorize_url=authorize_url, user_agent=user_agent))
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(discover_async(domain, authorize_url=authorize_url, user_agent=user_agent))).result()


async def discover_ucp_async(domain: str, *, authorize_url: Callable[[str], bool] | None = None,
                             user_agent: str | None = None) -> dict[str, Any]:
    """Fetch the advertised UCP profile; its contents remain untrusted and unnegotiated."""
    company = await discover_async(domain, authorize_url=authorize_url, user_agent=user_agent)
    return await _ucp_profile(company, authorize_url, user_agent)


async def _ucp_profile(company, authorize_url, user_agent):
    if not _has_extension(company.document, "ucp", "1"):
        raise DiscoveryError("ucp_not_advertised", "Company does not advertise UCP extension version 1")
    host = urlsplit(company.source_url).hostname
    async with _safe_client(user_agent=user_agent) as client:
        profile, _ = await _fetch(client, f"https://{host}/.well-known/ucp", authorize_url)
    return profile
