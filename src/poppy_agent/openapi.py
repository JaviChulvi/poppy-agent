"""Bounded signed-out GET calls described by a company's advertised OpenAPI document."""
from __future__ import annotations

import datetime
import json
import math
import re
import struct
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any, TypedDict, cast
from urllib.parse import quote, urljoin, urlsplit

import httpx
import jsonschema

from . import PoppyError, _authorize_cross_host, _authorize_url, _fetch, _safe_client
from .oauth import _SCOPE_LIST, OAuthError, Tokens, _resource_for_server

if TYPE_CHECKING:
    from . import DiscoveryResult
    from .session import SessionResponse, SignedOutSession

__all__ = [
    "OpenAPIAccountOperationSummary",
    "OpenAPIError",
    "OpenAPIInspectionResult",
    "OpenAPIOperationSummary",
    "ReadOnlyAPI",
]


class _OpenAPIOperationSummaryRequired(TypedDict):
    operation_id: str
    summary: str
    description: str
    parameters: list[dict[str, Any]]
    challenge_account_read_supported: bool


class OpenAPIOperationSummary(_OpenAPIOperationSummaryRequired, total=False):
    other_auth_options_present: bool


class _OpenAPIAccountOperationSummaryRequired(TypedDict):
    operation_id: str
    summary: str
    description: str
    parameters: list[dict[str, Any]]
    scope_options: list[list[str]]
    account_read_supported: bool


class OpenAPIAccountOperationSummary(_OpenAPIAccountOperationSummaryRequired, total=False):
    other_auth_options_present: bool


class OpenAPIInspectionResult(TypedDict):
    anonymous_operations: list[OpenAPIOperationSummary]
    account_operations: list[OpenAPIAccountOperationSummary]
    truncated: bool

_PRIMITIVE_TYPES = ("string", "integer", "number", "boolean")
_MAX_PARAM_BYTES = 4096
_MAX_OP_PARAM_BYTES = 16384
_MAX_EXPANDED_PARAM_BYTES = 131072
_MAX_INT_BITS = 1024
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", re.ASCII)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_DATETIME_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.[0-9]{1,9})?(?:[Zz]|([+-])([0-9]{2}):([0-9]{2}))",
    re.ASCII,
)
_SUPPORTED_FORMATS = {
    ("integer", "int32"),
    ("integer", "int64"),
    ("number", "float"),
    ("number", "double"),
    ("string", "uuid"),
    ("string", "date"),
    ("string", "date-time"),
}


class OpenAPIError(PoppyError, ValueError):
    """The advertised operation is unavailable or outside the supported subset."""


def _session_scheme(scheme):
    return (isinstance(scheme, dict) and scheme.get("type") == "apiKey"
            and scheme.get("in") == "header" and isinstance(scheme.get("name"), str)
            and scheme["name"].lower() == "poppy-session")


def _security_options(document, security):
    components = document.get("components", {})
    schemes = components.get("securitySchemes", {}) if isinstance(components, dict) else {}
    if not isinstance(schemes, dict):
        schemes = {}
    if security is None or security == []:
        return [None]
    if not isinstance(security, list):
        return []
    options = []
    for option in security:
        if not isinstance(option, dict):
            continue
        oauth: list[list[str]] = []
        for name, scopes in option.items():
            scheme = schemes.get(name)
            if not isinstance(name, str) or not isinstance(scopes, list) or not all(isinstance(scope, str) for scope in scopes) or not isinstance(scheme, dict):
                break
            if _session_scheme(scheme) and not scopes:
                continue
            if scheme.get("type") == "oauth2" and not oauth:
                oauth.append(scopes)
                continue
            break
        else:
            options.append(oauth[0] if oauth else None)
    return options


def _challenge_supported(document, security, *, token_type=None):
    components = document.get('components', {})
    schemes = components.get('securitySchemes', {}) if isinstance(components, dict) else {}
    if not isinstance(security, list) or not isinstance(schemes, dict):
        return False
    allowed = ({token_type.lower()} if isinstance(token_type, str) and token_type.lower() in ('bearer', 'dpop')
               else {'bearer', 'dpop'})
    sessions = {name for name, scheme in schemes.items() if _session_scheme(scheme)}
    bearers = {name for name, scheme in schemes.items() if isinstance(scheme, dict)
               and scheme.get('type') == 'http' and isinstance(scheme.get('scheme'), str)
               and scheme['scheme'].lower() in allowed}
    session_branch = any(isinstance(option, dict) and len(option) == 1
                         and next(iter(option), None) in sessions and next(iter(option.values())) == []
                         for option in security)
    bearer_branch = any(isinstance(option, dict) and len(option) in (1, 2)
                        and all(value == [] and (key in bearers or key in sessions) for key, value in option.items())
                        and sum(key in bearers for key in option) == 1 for option in security)
    return session_branch and bearer_branch


def _is_openapi_30(document):
    return document["openapi"].startswith("3.0.")


def _validator(document):
    return jsonschema.Draft4Validator if _is_openapi_30(document) else jsonschema.Draft202012Validator


def _resolve_local_ref(document, value, section, *, is_30):
    if not isinstance(value, dict) or "$ref" not in value:
        return dict(value) if isinstance(value, dict) else value
    prefix = f"#/components/{section}/"
    seen = set()
    current = value
    description = None
    for _ in range(8):
        ref = current["$ref"]
        extra = set(current) - {"$ref"}
        if not isinstance(ref, str) or not ref.startswith(prefix) or (extra and (is_30 or not extra <= {"description", "summary"})):
            raise OpenAPIError("Unsupported parameter reference")
        for key in extra:
            if not isinstance(current[key], str):
                raise OpenAPIError("Unsupported parameter reference")
        if description is None and "description" in current:
            description = current["description"]
        raw_key = ref[len(prefix):]
        if not raw_key or len(raw_key) > 200 or "/" in raw_key or re.search(r"~(?![01])", raw_key) or ref in seen:
            raise OpenAPIError("Unsupported parameter reference")
        seen.add(ref)
        key = raw_key.replace("~1", "/").replace("~0", "~")
        components = document.get("components")
        definitions = components.get(section) if isinstance(components, dict) else None
        target = definitions.get(key) if isinstance(definitions, dict) else None
        if not isinstance(target, dict):
            raise OpenAPIError("Unsupported parameter reference")
        current = target
        if "$ref" not in current:
            resolved = dict(current)
            if description is not None:
                resolved["description"] = description
            return resolved
    raise OpenAPIError("Unsupported parameter reference")


def _schema_type(schema, *, is_30):
    raw_type = schema.get("type")
    if raw_type in _PRIMITIVE_TYPES:
        nullable = False
        if "nullable" in schema:
            if not is_30 or not isinstance(schema["nullable"], bool):
                raise OpenAPIError("Unsupported parameter constraint")
            nullable = schema["nullable"]
        return raw_type, nullable
    if not is_30 and isinstance(raw_type, list) and len(raw_type) == 2 and "null" in raw_type:
        others = [item for item in raw_type if item != "null"]
        if len(others) == 1 and others[0] in _PRIMITIVE_TYPES:
            return others[0], True
    raise OpenAPIError("Unsupported parameter")


def _check_format(kind, fmt, value):
    if kind == "integer" and fmt == "int32":
        return -(2**31) <= value <= 2**31 - 1
    if kind == "integer" and fmt == "int64":
        return -(2**63) <= value <= 2**63 - 1
    if kind == "number" and fmt in ("float", "double"):
        try:
            packed = float(value)
            if not math.isfinite(packed):
                return False
            raw = struct.pack("!f" if fmt == "float" else "!d", packed)
            if fmt == "float" and packed != 0.0 and struct.unpack("!f", raw)[0] == 0.0:
                return False
            return True
        except OverflowError:
            return False
    if kind == "string" and fmt == "uuid":
        return bool(_UUID_RE.fullmatch(value))
    if kind == "string" and fmt == "date":
        if not _DATE_RE.fullmatch(value):
            return False
        try:
            datetime.date.fromisoformat(value)
            return True
        except ValueError:
            return False
    if kind == "string" and fmt == "date-time":
        match = _DATETIME_RE.fullmatch(value)
        if match is None:
            return False
        try:
            datetime.datetime(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
                int(match.group(4)),
                int(match.group(5)),
                int(match.group(6)),
            )
        except ValueError:
            return False
        if match.group(7) is not None and (int(match.group(8)) > 23 or int(match.group(9)) > 59):
            return False
        return True
    return False


def _valid_path(path, params):
    names = {p["name"] for p in params if p["in"] == "path"}
    plain_path = re.sub(r"\{[A-Za-z0-9_.-]+\}", "x", path)
    return (not ("{" in plain_path or "}" in plain_path)
            and set(re.findall(r"\{([^{}]+)\}", path)) == names
            and not any(part in (".", "..") for part in path.split("/"))
            and "//" not in path)


def _within_size(value, limit):
    total = 0
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            total += len(item) + 2
        elif isinstance(item, dict):
            n = len(item)
            total += 2 + n + max(0, n - 1)
            for k, v in item.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(item, list):
            n = len(item)
            total += 2 + max(0, n - 1)
            stack.extend(item)
        elif isinstance(item, bool):
            total += 4 if item else 5
        elif item is None:
            total += 4
        elif isinstance(item, int):
            if item.bit_length() > _MAX_INT_BITS:
                return False
            total += max(1, (item.bit_length() * 301) // 1000) + (1 if item < 0 else 0)
        elif isinstance(item, float):
            if not math.isfinite(item):
                return False
            total += 3
        else:
            return False
        if total > limit:
            return False
    return True


def _validate_parameter(document, item, *, is_30, allowed):
    if item.get("in") == "header":
        if item["name"].lower() == "poppy-version":
            schema = _resolve_local_ref(document, item.get("schema"), "schemas", is_30=is_30)
            if (not isinstance(schema, dict) or schema.get("type") != "string"
                    or set(schema) - {"type", "pattern", "enum", "minLength", "maxLength", "description", "default", "example"}):
                raise OpenAPIError("Unsupported Poppy-Version constraint")
            if not _within_size(schema, _MAX_PARAM_BYTES) or len(json.dumps(schema, ensure_ascii=True)) > _MAX_PARAM_BYTES:
                raise OpenAPIError("Parameter definition too large")
            try:
                jsonschema.Draft202012Validator.check_schema(schema)
            except (jsonschema.exceptions.SchemaError, re.error, OverflowError, RecursionError) as exc:
                raise OpenAPIError("Unsupported Poppy-Version constraint") from exc
            return ("poppy-version", schema)
        if item.get("required") is True or not re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]{1,100}", item["name"]):
            raise OpenAPIError("Unsupported parameter")
        return ("ignored-header",)
    if item.get("in") not in ("path", "query"):
        raise OpenAPIError("Unsupported parameter")
    name = item["name"]
    schema = _resolve_local_ref(document, item.get("schema"), "schemas", is_30=is_30)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", name) or not isinstance(schema, dict):
        raise OpenAPIError("Unsupported parameter")
    kind, nullable = _schema_type(schema, is_30=is_30)
    if nullable and item["in"] == "path":
        raise OpenAPIError("Unsupported parameter")
    if set(schema) - allowed:
        raise OpenAPIError("Unsupported parameter constraint")
    if "format" in schema and (not isinstance(schema["format"], str) or (kind, schema["format"]) not in _SUPPORTED_FORMATS):
        raise OpenAPIError("Unsupported parameter constraint")
    resolved_item = dict(item)
    resolved_item["schema"] = schema
    if not _within_size(resolved_item, _MAX_PARAM_BYTES):
        raise OpenAPIError("Parameter definition too large")
    encoded_size = len(json.dumps(resolved_item, ensure_ascii=True))
    if encoded_size > _MAX_PARAM_BYTES:
        raise OpenAPIError("Parameter definition too large")
    checkable = {k: v for k, v in schema.items() if k != "nullable"} if is_30 else schema
    try:
        _validator(document).check_schema(checkable)
    except jsonschema.exceptions.SchemaError as exc:
        raise OpenAPIError("Unsupported parameter constraint") from exc
    mult = schema.get("multipleOf")
    if (isinstance(mult, float) and not math.isfinite(mult)) or (isinstance(mult, int) and not isinstance(mult, bool) and mult.bit_length() > _MAX_INT_BITS):
        raise OpenAPIError("Unsupported parameter constraint")
    if item.get("style", "simple" if item["in"] == "path" else "form") != ("simple" if item["in"] == "path" else "form") or item.get("allowReserved", False):
        raise OpenAPIError("Unsupported parameter serialization")
    return ("param", resolved_item, encoded_size)


def _parameters_with_size(document, path, operation, version="1.0"):
    is_30 = _is_openapi_30(document)
    path_items = path.get("parameters", [])
    op_items = operation.get("parameters", [])
    if not isinstance(path_items, list) or not isinstance(op_items, list):
        raise OpenAPIError("Unsupported parameter")
    if len(path_items) > 33 or len(op_items) > 33:
        raise OpenAPIError("Parameters too large")
    allowed = {"type", "enum", "default", "description", "example", "title", "deprecated",
               "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
               "minLength", "maxLength", "format"}
    allowed = allowed | ({"nullable"} if is_30 else {"const", "examples"})
    merged = {}
    non_header_count = 0
    for group in (path_items, op_items):
        seen_in_group = set()
        for raw_item in group:
            item = _resolve_local_ref(document, raw_item, "parameters", is_30=is_30)
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("in"), str):
                raise OpenAPIError("Unsupported parameter")
            location = item["in"]
            key = (location, item["name"].lower() if location == "header" else item["name"])
            if key in seen_in_group:
                raise OpenAPIError("Duplicate parameter")
            seen_in_group.add(key)
            if key not in merged and location != "header":
                if non_header_count >= 32:
                    raise OpenAPIError("Parameters too large")
                non_header_count += 1
            merged[key] = _validate_parameter(document, item, is_30=is_30, allowed=allowed)
    params: list[dict[str, Any]] = []
    op_bytes = 0
    for entry in merged.values():
        if entry[0] == "ignored-header":
            continue
        if entry[0] == "poppy-version":
            try:
                if not jsonschema.Draft202012Validator(entry[1]).is_valid(version):
                    raise OpenAPIError("Unsupported Poppy-Version constraint")
            except (re.error, OverflowError, RecursionError) as exc:
                raise OpenAPIError("Unsupported Poppy-Version constraint") from exc
            continue
        _, resolved_item, encoded_size = entry
        if any(p["name"] == resolved_item["name"] for p in params):
            raise OpenAPIError("Duplicate parameter")
        op_bytes += encoded_size
        if op_bytes > _MAX_OP_PARAM_BYTES:
            raise OpenAPIError("Parameters too large")
        params.append(resolved_item)
    if sum(1 for p in params if p.get("required") or p["in"] == "path") > 30:
        raise OpenAPIError("Too many required parameters")
    return params, op_bytes


def _parameters(document, path, operation, version="1.0"):
    params, _ = _parameters_with_size(document, path, operation, version)
    return params


class ReadOnlyAPI:
    """A selected advertised description; all operation and response data is untrusted."""
    def __init__(
        self,
        session: SignedOutSession | None,
        document: dict[str, Any],
        description_url: str,
        *,
        protocol_version: str | None = None,
    ) -> None:
        self.session, self.document, self.description_url = session, document, description_url
        company_version = protocol_version or getattr(getattr(session, "company", None), "protocol_version", "1.0")
        self.version = "0.4" if company_version == "0.4" else "1.0"
        if not re.fullmatch(r"3\.[01]\.\d+(?:[-+].*)?", str(document.get("openapi", ""))):
            raise OpenAPIError("Only OpenAPI 3.0 and 3.1 are supported")
        if not isinstance(document.get("paths"), dict):
            raise OpenAPIError("Missing paths")

    @staticmethod
    def _description_url(company, api_index):
        apis = [api for api in company.document.get("apis", []) if isinstance(api, dict) and api.get("type") == "openapi"]
        if isinstance(api_index, bool) or not isinstance(api_index, int) or api_index < 0 or api_index >= len(apis):
            raise OpenAPIError("OpenAPI description not advertised")
        url = apis[api_index].get("url")
        if not isinstance(url, str):
            raise OpenAPIError("Invalid description URL")
        return url

    @classmethod
    async def load(
        cls,
        session: SignedOutSession,
        *,
        api_index: int = 0,
        authorize_destination: Callable[[str], bool] | None = None,
    ) -> ReadOnlyAPI:
        url = cls._description_url(session.company, api_index)
        host = urlsplit(session.company.source_url).hostname or ""
        await _authorize_cross_host(
            url,
            host,
            authorize_destination,
            OpenAPIError("Description destination requires operator authorization"),
        )
        async with _safe_client() as client:
            document, _ = await _fetch(client, url, None)
        return cls(session, document, url)

    @classmethod
    async def inspect(
        cls,
        company: DiscoveryResult,
        *,
        api_index: int = 0,
        operation_id: str | None = None,
        authorize_destination: Callable[[str], bool] | None = None,
    ) -> OpenAPIInspectionResult:
        """Inspect a public advertised description, without a Session or operation request."""
        if not isinstance(company.protocol_version, str) or not (company.protocol_version == "0.4" or re.fullmatch(r"1\.(0|[1-9][0-9]*)", company.protocol_version)):
            raise OpenAPIError("OpenAPI inspection requires Poppy 0.4 or 1.x")
        if operation_id is not None and (not isinstance(operation_id, str) or not operation_id or len(operation_id) > 200):
            raise OpenAPIError("Invalid operation ID")
        url = cls._description_url(company, api_index)
        async with _safe_client() as client:
            document, _ = await _fetch(client, url, authorize_destination)
        api = cls(None, document, url, protocol_version=company.protocol_version)
        result: dict[str, Any] = {"anonymous_operations": [], "account_operations": [], "truncated": False}
        operations_by_id = api._operations()

        count = 0
        budget = [0]
        truncated = [False]
        for key, operations in (("anonymous_operations", api._iter_operations(account=False, operation_id=operation_id, budget=budget, truncated=truncated)),
                                ("account_operations", api._iter_operations(account=True, operation_id=operation_id, budget=budget, truncated=truncated))):
            for operation in operations:
                spec = operations_by_id[operation["operation_id"]][2]
                security = spec.get("security", document.get("security"))
                operation["other_auth_options_present"] = (isinstance(security, list)
                    and any(not _security_options(document, [option]) for option in security))
                result[key].append(operation)
                count += 1
                if count > 100 or len(json.dumps(result, ensure_ascii=True)) > 24000:
                    result[key].pop()
                    result["truncated"] = True
                    return cast(OpenAPIInspectionResult, result)
        if truncated[0]:
            result["truncated"] = True
        return cast(OpenAPIInspectionResult, result)

    def _operations(self):
        operations = {}
        for path, entry in self.document["paths"].items():
            if not isinstance(path, str) or not path.startswith("/") or not re.fullmatch(r"/[A-Za-z0-9_./{}:~-]*", path) or not isinstance(entry, dict):
                continue
            operation = entry.get("get")
            if not isinstance(operation, dict) or not isinstance(operation.get("operationId"), str):
                continue
            name = operation["operationId"]
            if name in operations:
                raise OpenAPIError("Duplicate operation ID")
            operations[name] = (path, entry, operation)
        return operations

    def _server(self, entry, spec):
        if "servers" in entry or "servers" in spec or "requestBody" in spec:
            raise OpenAPIError("Operation-specific servers and request bodies are unsupported")
        servers = self.document.get("servers", [{"url": "/"}])
        if not isinstance(servers, list) or not servers or not isinstance(servers[0], dict):
            raise OpenAPIError("Invalid server")
        server = servers[0].get("url")
        if not isinstance(server, str) or "{" in server or "}" in server:
            raise OpenAPIError("Server variables are unsupported")
        server = urljoin(self.description_url, server)
        parsed = urlsplit(server)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.port not in (None, 443) or not re.fullmatch(r"/[A-Za-z0-9_./~-]*|", parsed.path) or any(part in (".", "..") for part in parsed.path.split("/")):
            raise OpenAPIError("Invalid server URL")
        return server

    def _iter_operations(self, *, account, operation_id=None, budget=None, truncated=None):
        budget = [0] if budget is None else budget
        for name, (path, entry, spec) in self._operations().items():
            if operation_id is not None and name != operation_id:
                continue
            try:
                security = spec.get("security", self.document.get("security"))
                if account:
                    if not isinstance(security, list):
                        continue
                    options = [option for option in _security_options(self.document, security) if option is not None]
                    if not options:
                        continue
                elif None not in _security_options(self.document, security):
                    continue
                self._server(entry, spec)
                params, op_bytes = _parameters_with_size(self.document, entry, spec, self.version)
                if not _valid_path(path, params):
                    continue
                if budget[0] + op_bytes > _MAX_EXPANDED_PARAM_BYTES:
                    if truncated is not None:
                        truncated[0] = True
                    break
                budget[0] += op_bytes
                if account:
                    yield {"operation_id": name, "summary": str(spec.get("summary", ""))[:500],
                           "description": str(spec.get("description", ""))[:1000],
                           "parameters": params, "scope_options": options, "account_read_supported": self.version != "0.4"}
                else:
                    yield {"operation_id": name, "summary": str(spec.get("summary", ""))[:500],
                           "description": str(spec.get("description", ""))[:1000],
                           "parameters": params, "challenge_account_read_supported": self.version != "0.4" and _challenge_supported(self.document, security)}
            except OpenAPIError:
                continue

    def operations(self) -> list[OpenAPIOperationSummary]:
        return cast(list[OpenAPIOperationSummary], list(self._iter_operations(account=False)))

    def account_operations(self) -> list[OpenAPIAccountOperationSummary]:
        """List interpretable OAuth GETs, their scope alternatives and runtime support."""
        return cast(list[OpenAPIAccountOperationSummary], list(self._iter_operations(account=True)))

    async def get(
        self,
        operation_id: str,
        parameters: dict[str, Any] | None = None,
        *,
        authorize_destination: Callable[[str], bool] | None = None,
    ) -> SessionResponse:
        return await self._get(operation_id, parameters, authorize_destination=authorize_destination)

    async def signed_in_get(
        self,
        operation_id: str,
        tokens: Tokens,
        parameters: dict[str, Any] | None = None,
        *,
        authorize_account: Callable[[str], bool],
        authorize_destination: Callable[[str], bool] | None = None,
    ) -> SessionResponse:
        """Read one approved OAuth operation using the existing Session and coverage."""
        if authorize_account is None:
            raise OpenAPIError('Account use requires host authorization')
        return await self._get(operation_id, parameters, authorize_destination=authorize_destination,
                               tokens=tokens, authorize_account=authorize_account)

    async def challenge_signed_in_get(
        self,
        operation_id: str,
        tokens: Tokens,
        parameters: dict[str, Any] | None = None,
        *,
        authorize_account: Callable[[str, frozenset[str]], bool],
        authorize_destination: Callable[[str], bool] | None = None,
    ) -> SessionResponse:
        """Probe a declared Bearer alternative and use a token only after host approval."""
        if not callable(authorize_account):
            raise OpenAPIError('Account use requires host authorization')
        return await self._get(operation_id, parameters, authorize_destination=authorize_destination,
                               tokens=tokens, authorize_account=authorize_account, challenge=True)

    async def resource_for(
        self,
        operation_id: str,
        *,
        authorize_destination: Callable[[str], bool] | None = None,
    ) -> str | None:
        """Return the resource argument needed for a token for an advertised GET."""
        if self.session is None:
            raise OpenAPIError('OpenAPI session is required')
        operation = self._operations().get(operation_id)
        if operation is None:
            raise OpenAPIError('Unknown GET operation')
        _, entry, spec = operation
        server = self._server(entry, spec)
        expected_host = urlsplit(self.session.company.source_url).hostname or ""
        await _authorize_cross_host(
            server,
            expected_host,
            authorize_destination,
            OpenAPIError('API destination requires operator authorization'),
        )
        return await self._resource_for_server(server)

    async def _resource_for_server(self, server):
        if self.session is None:
            raise OpenAPIError('OpenAPI session is required')
        try:
            return await _resource_for_server(server, self.session.company_host, self.session.company.identifier)
        except OAuthError as exc:
            message = 'Invalid protected resource metadata' if exc.code == 'invalid_metadata' else 'Resource issuer is not the company issuer'
            raise OpenAPIError(message) from exc

    async def _get(self, operation_id, parameters=None, *, authorize_destination=None, tokens=None, authorize_account=None, challenge=False):
        if self.session is None:
            raise OpenAPIError('OpenAPI session is required')
        operation = self._operations().get(operation_id)
        if operation is None:
            raise OpenAPIError("Unknown GET operation")
        path, entry, spec = operation
        security = spec.get("security", self.document.get("security"))
        if tokens is None and None not in _security_options(self.document, security):
            raise OpenAPIError("Operation requires authentication")
        if tokens is not None:
            if self.version == "0.4":
                raise OpenAPIError("Account reads require Poppy 1.x")
            if not isinstance(tokens, Tokens):
                raise OpenAPIError('Unsupported account authorization')
            options = [set(option) for option in _security_options(self.document, security) if option is not None]
            if not challenge and (not options or not any(option <= tokens.scopes for option in options)):
                raise OpenAPIError('Account scope is insufficient or unsupported')
            if challenge:
                token_scheme = tokens.token_type.lower() if isinstance(tokens.token_type, str) else ''
                if (token_scheme not in ('bearer', 'dpop')
                        or (token_scheme == 'dpop' and tokens.dpop_key is None)
                        or not _challenge_supported(self.document, security, token_type=token_scheme)):
                    raise OpenAPIError('Unsupported Bearer alternative')
                if not tokens.scopes <= tokens.grant_scopes:
                    raise OpenAPIError('Token exceeds its grant')
            from .oauth import _token_binding
            binding = _token_binding(tokens, self.session)
            if (tokens.issuer != self.session.company.identifier or tokens.client_id != self.session.client_id
                    or not tokens.user_id or tokens.user_id != self.session.user_id
                    or tokens.refresh_status != 'ready'):
                raise OpenAPIError('Account is not valid for this session')
        server = self._server(entry, spec)
        values = {} if parameters is None else parameters
        if not isinstance(values, dict) or len(values) > 30:
            raise OpenAPIError("Invalid parameters")
        definitions = _parameters(self.document, entry, spec, self.version)
        if not _valid_path(path, definitions):
            raise OpenAPIError("Invalid operation path")
        if set(values) - {p["name"] for p in definitions}:
            raise OpenAPIError("Unknown parameter")
        is_30 = _is_openapi_30(self.document)
        query = {}
        for param in definitions:
            name, schema = param["name"], param["schema"]
            if name not in values:
                if param.get("required") or param["in"] == "path":
                    raise OpenAPIError("Missing required parameter")
                continue
            value = values[name]
            kind, _ = _schema_type(schema, is_30=is_30)
            try:
                finite_number = kind != "number" or (not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value))
            except OverflowError:
                finite_number = False
            if ((kind == "string" and (not isinstance(value, str) or len(value) > 1000)) or
                (kind == "boolean" and not isinstance(value, bool)) or
                (kind == "integer" and (isinstance(value, bool) or not isinstance(value, int) or value.bit_length() > _MAX_INT_BITS)) or
                (kind == "number" and not finite_number)):
                raise OpenAPIError("Invalid parameter value")
            constraints = {key: val for key, val in schema.items() if key not in ("multipleOf", "nullable", "format")}
            if ("format" in schema and not _check_format(kind, schema["format"], value)) or not _validator(self.document)(constraints).is_valid(value):
                raise OpenAPIError("Invalid parameter value")
            if "multipleOf" in schema and kind in ("integer", "number"):
                numerator = Fraction(value) if isinstance(value, int) else Fraction(str(value))
                mult = schema["multipleOf"]
                denominator = Fraction(mult) if isinstance(mult, int) else Fraction(str(mult))
                if (numerator / denominator).denominator != 1:
                    raise OpenAPIError("Invalid parameter value")
            if param["in"] == "path":
                if str(value) in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.~-]{1,200}", str(value)):
                    raise OpenAPIError("Invalid path parameter")
                path = path.replace("{" + name + "}", quote(str(value), safe=""))
            else:
                query[name] = str(value).lower() if isinstance(value, bool) else value
        if "{" in path or "}" in path or any(part in (".", "..") for part in path.split("/")) or "\\" in path or "//" in path:
            raise OpenAPIError("Invalid operation path")
        url = server.rstrip("/") + path
        expected_host = urlsplit(self.session.company.source_url).hostname or ""
        await _authorize_cross_host(
            url,
            expected_host,
            authorize_destination,
            OpenAPIError("API destination requires operator authorization"),
        )
        target = str(httpx.URL(url).copy_merge_params(query))
        if tokens is not None:
            if challenge:
                from .session import _parse_auth_challenges
                response = await self.session._request('GET', url, params=query,
                    authorize_url=lambda candidate: candidate == target, capture_challenge=True)
                header = response.headers.get('www-authenticate', '') if response.headers else ''
                parsed = _parse_auth_challenges(header, detect_duplicates=True) if (
                    response.status_code == 401 and isinstance(header, str) and 0 < len(header) <= 2048
                ) else []
                scopes: list[str] = []
                if parsed:
                    preferred = tokens.token_type.lower()
                    matching = [(scheme, cparams, dups) for scheme, cparams, dups in parsed if scheme == preferred]
                    if len(matching) == 1:
                        _, cparams, dups = matching[0]
                        raw_scope = cparams.get('scope') if 'scope' not in dups else None
                        if isinstance(raw_scope, str) and _SCOPE_LIST.fullmatch(raw_scope):
                            scopes = raw_scope.split(' ')
                if not scopes or len(scopes) != len(set(scopes)) or set(scopes) != tokens.scopes:
                    raise OpenAPIError('Bearer challenge or token scope is unsupported')
                await _authorize_url(target, lambda candidate: authorize_account(candidate, frozenset(scopes)))
            else:
                await _authorize_url(target, authorize_account)
            resource = await self._resource_for_server(server)
            if tokens.resource != resource:
                raise OpenAPIError('Account token is for a different resource')
            def validate_binding():
                if binding != _token_binding(tokens, self.session):
                    raise OpenAPIError('Account token changed during authorization')
            async with tokens._refresh_lock:
                validate_binding()
                return await self.session._request('GET', url, params=query,
                    authorize_url=lambda candidate: candidate == target, tokens=tokens, validate_binding=validate_binding)
        if self.version == "0.4":
            return await self.session._request("GET", url, params=query, authorize_url=lambda candidate: candidate == target, legacy_openapi=True)
        return await self.session.request("GET", url, params=query, authorize_url=lambda candidate: candidate == target)
