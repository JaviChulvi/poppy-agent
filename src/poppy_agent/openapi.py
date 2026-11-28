"""Bounded signed-out GET calls described by a company's advertised OpenAPI document."""
import math
import re
import httpx
from urllib.parse import quote, urljoin, urlsplit

from . import _authorize_url, _fetch, _safe_client


class OpenAPIError(ValueError):
    """The advertised operation is unavailable or outside the supported subset."""


def _anonymous(security):
    return security is None or security == [] or (isinstance(security, list) and all(isinstance(item, dict) and all(isinstance(k, str) and isinstance(v, list) and all(isinstance(scope, str) for scope in v) for k, v in item.items()) for item in security) and any(item == {} for item in security))


def _parameters(path, operation):
    params = []
    for item in path.get("parameters", []) + operation.get("parameters", []):
        if not isinstance(item, dict) or "$ref" in item or item.get("in") not in ("path", "query"):
            raise OpenAPIError("Unsupported parameter")
        name, schema = item.get("name"), item.get("schema")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", name) or not isinstance(schema, dict) or schema.get("type") not in ("string", "integer", "number", "boolean") or any(k in schema for k in ("pattern", "$ref", "oneOf", "anyOf", "allOf")):
            raise OpenAPIError("Unsupported parameter")
        if item.get("style", "simple" if item["in"] == "path" else "form") != ("simple" if item["in"] == "path" else "form") or item.get("allowReserved", False):
            raise OpenAPIError("Unsupported parameter serialization")
        if any(p["name"] == name for p in params):
            raise OpenAPIError("Duplicate parameter")
        params.append(item)
    return params


class ReadOnlyAPI:
    """A selected advertised description; all operation and response data is untrusted."""
    def __init__(self, session, document, description_url):
        self.session, self.document, self.description_url = session, document, description_url
        if not re.fullmatch(r"3\.[01]\.\d+(?:[-+].*)?", str(document.get("openapi", ""))):
            raise OpenAPIError("Only OpenAPI 3.0 and 3.1 are supported")
        if not isinstance(document.get("paths"), dict):
            raise OpenAPIError("Missing paths")

    @classmethod
    async def load(cls, session, *, api_index=0, authorize_destination=None):
        apis = [api for api in session.company.document.get("apis", []) if isinstance(api, dict) and api.get("type") == "openapi"]
        if isinstance(api_index, bool) or not isinstance(api_index, int) or api_index < 0 or api_index >= len(apis):
            raise OpenAPIError("OpenAPI description not advertised")
        url = apis[api_index].get("url")
        if not isinstance(url, str):
            raise OpenAPIError("Invalid description URL")
        host = urlsplit(session.company.source_url).hostname
        if urlsplit(url).hostname != host:
            if authorize_destination is None:
                raise OpenAPIError("Description destination requires operator authorization")
            await _authorize_url(url, authorize_destination)
        async with _safe_client() as client:
            document, _ = await _fetch(client, url, None)
        return cls(session, document, url)

    def _operations(self):
        operations = {}
        for path, entry in self.document["paths"].items():
            if not isinstance(path, str) or not path.startswith("/") or not re.fullmatch(r"/[A-Za-z0-9_./{}~-]*", path) or not isinstance(entry, dict):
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

    def operations(self):
        result = []
        for name, (path, entry, operation) in self._operations().items():
            try:
                if not _anonymous(operation.get("security", self.document.get("security"))):
                    continue
                self._server(entry, operation)
                params = _parameters(entry, operation)
                names = {p["name"] for p in params if p["in"] == "path"}
                plain_path = re.sub(r"\{[A-Za-z0-9_.-]+\}", "x", path)
                if "{" in plain_path or "}" in plain_path or set(re.findall(r"\{([^{}]+)\}", path)) != names or any(part in (".", "..") for part in path.split("/")) or path.startswith("//"):
                    continue
                result.append({"operation_id": name, "summary": str(operation.get("summary", ""))[:500], "description": str(operation.get("description", ""))[:1000], "parameters": params})
            except OpenAPIError:
                continue
        return result

    async def get(self, operation_id, parameters=None, *, authorize_destination=None):
        operation = self._operations().get(operation_id)
        if operation is None:
            raise OpenAPIError("Unknown GET operation")
        path, entry, spec = operation
        if not _anonymous(spec.get("security", self.document.get("security"))):
            raise OpenAPIError("Operation requires authentication")
        server = self._server(entry, spec)
        values = {} if parameters is None else parameters
        if not isinstance(values, dict) or len(values) > 30:
            raise OpenAPIError("Invalid parameters")
        definitions = _parameters(entry, spec)
        if set(values) - {p["name"] for p in definitions}:
            raise OpenAPIError("Unknown parameter")
        query = {}
        for param in definitions:
            name, schema = param["name"], param["schema"]
            if name not in values:
                if param.get("required") or param["in"] == "path":
                    raise OpenAPIError("Missing required parameter")
                continue
            value = values[name]
            kind = schema["type"]
            if ((kind == "string" and (not isinstance(value, str) or len(value) > 1000)) or
                (kind == "boolean" and not isinstance(value, bool)) or
                (kind == "integer" and (isinstance(value, bool) or not isinstance(value, int))) or
                (kind == "number" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)))):
                raise OpenAPIError("Invalid parameter value")
            if "enum" in schema and value not in schema["enum"]:
                raise OpenAPIError("Invalid parameter value")
            if kind == "string" and (len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 1000)):
                raise OpenAPIError("Invalid parameter value")
            if kind in ("integer", "number") and (value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf)):
                raise OpenAPIError("Invalid parameter value")
            if param["in"] == "path":
                if str(value) in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.~-]{1,200}", str(value)):
                    raise OpenAPIError("Invalid path parameter")
                path = path.replace("{" + name + "}", quote(str(value), safe=""))
            else:
                query[name] = str(value).lower() if isinstance(value, bool) else value
        if "{" in path or "}" in path or any(part in (".", "..") for part in path.split("/")) or "\\" in path or path.startswith("//"):
            raise OpenAPIError("Invalid operation path")
        url = server.rstrip("/") + path
        if urlsplit(url).hostname != urlsplit(self.session.company.source_url).hostname:
            if authorize_destination is None:
                raise OpenAPIError("API destination requires operator authorization")
            await _authorize_url(url, authorize_destination)
        target = str(httpx.URL(url).copy_merge_params(query))
        return await self.session.request("GET", url, params=query, authorize_url=lambda candidate: candidate == target)
