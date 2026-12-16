"""Bounded signed-out GET calls described by a company's advertised OpenAPI document."""
import json
import math
import re
from fractions import Fraction
import httpx
import jsonschema
from urllib.parse import quote, urljoin, urlsplit

from . import _authorize_url, _fetch, _safe_client
from .oauth import Tokens, OAuthError, _resource_for_server


class OpenAPIError(ValueError):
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
        oauth = []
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


def _challenge_supported(document, security):
    components = document.get('components', {})
    schemes = components.get('securitySchemes', {}) if isinstance(components, dict) else {}
    if not isinstance(security, list) or not isinstance(schemes, dict):
        return False
    sessions = {name for name, scheme in schemes.items() if _session_scheme(scheme)}
    bearers = {name for name, scheme in schemes.items() if isinstance(scheme, dict)
               and scheme.get('type') == 'http' and isinstance(scheme.get('scheme'), str)
               and scheme['scheme'].lower() == 'bearer'}
    session_branch = any(isinstance(option, dict) and len(option) == 1
                         and next(iter(option), None) in sessions and next(iter(option.values())) == []
                         for option in security)
    bearer_branch = any(isinstance(option, dict) and len(option) in (1, 2)
                        and all(value == [] and (key in bearers or key in sessions) for key, value in option.items())
                        and sum(key in bearers for key in option) == 1 for option in security)
    return session_branch and bearer_branch


def _validator(document):
    return jsonschema.Draft4Validator if document["openapi"].startswith("3.0.") else jsonschema.Draft202012Validator


def _parameters(document, path, operation, version="1.0"):
    params = []
    for item in path.get("parameters", []) + operation.get("parameters", []):
        if isinstance(item, dict) and set(item) == {"$ref"} and isinstance(item["$ref"], str):
            match = re.fullmatch(r"#/components/parameters/([A-Za-z0-9_.-]+)", item["$ref"])
            components = document.get("components", {})
            definitions = components.get("parameters", {}) if isinstance(components, dict) else {}
            item = definitions.get(match.group(1)) if match and isinstance(definitions, dict) else None
            if not isinstance(item, dict) or item.get("in") != "header" or not isinstance(item.get("name"), str) or item["name"].lower() != "poppy-version":
                raise OpenAPIError("Unsupported parameter reference")
        if isinstance(item, dict) and item.get("in") == "header" and isinstance(item.get("name"), str) and item["name"].lower() == "poppy-version":
            schema = item.get("schema")
            if (not isinstance(schema, dict) or schema.get("type") != "string"
                    or set(schema) - {"type", "pattern", "enum", "minLength", "maxLength", "description", "default", "example"}):
                raise OpenAPIError("Unsupported Poppy-Version constraint")
            try:
                jsonschema.Draft202012Validator.check_schema(schema)
                if not jsonschema.Draft202012Validator(schema).is_valid(version):
                    raise OpenAPIError("Unsupported Poppy-Version constraint")
            except (jsonschema.exceptions.SchemaError, re.error):
                raise OpenAPIError("Unsupported Poppy-Version constraint")
            continue
        if not isinstance(item, dict) or "$ref" in item or item.get("in") not in ("path", "query"):
            raise OpenAPIError("Unsupported parameter")
        name, schema = item.get("name"), item.get("schema")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", name) or not isinstance(schema, dict) or schema.get("type") not in ("string", "integer", "number", "boolean"):
            raise OpenAPIError("Unsupported parameter")
        allowed = {"type", "enum", "default", "description", "example", "title", "deprecated",
                   "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                   "minLength", "maxLength"}
        if set(schema) - allowed:
            raise OpenAPIError("Unsupported parameter constraint")
        try:
            _validator(document).check_schema(schema)
        except jsonschema.exceptions.SchemaError as exc:
            raise OpenAPIError("Unsupported parameter constraint") from exc
        if isinstance(schema.get("multipleOf"), float) and not math.isfinite(schema["multipleOf"]):
            raise OpenAPIError("Unsupported parameter constraint")
        if item.get("style", "simple" if item["in"] == "path" else "form") != ("simple" if item["in"] == "path" else "form") or item.get("allowReserved", False):
            raise OpenAPIError("Unsupported parameter serialization")
        if any(p["name"] == name for p in params):
            raise OpenAPIError("Duplicate parameter")
        params.append(item)
    return params


class ReadOnlyAPI:
    """A selected advertised description; all operation and response data is untrusted."""
    def __init__(self, session, document, description_url, *, protocol_version=None):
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
    async def load(cls, session, *, api_index=0, authorize_destination=None):
        url = cls._description_url(session.company, api_index)
        host = urlsplit(session.company.source_url).hostname
        if urlsplit(url).hostname != host:
            if authorize_destination is None:
                raise OpenAPIError("Description destination requires operator authorization")
            await _authorize_url(url, authorize_destination)
        async with _safe_client() as client:
            document, _ = await _fetch(client, url, None)
        return cls(session, document, url)

    @classmethod
    async def inspect(cls, company, *, api_index=0, operation_id=None, authorize_destination=None):
        """Inspect a public advertised description, without a Session or operation request."""
        if not isinstance(company.protocol_version, str) or not (company.protocol_version == "0.4" or re.fullmatch(r"1\.(0|[1-9][0-9]*)", company.protocol_version)):
            raise OpenAPIError("OpenAPI inspection requires Poppy 0.4 or 1.x")
        if operation_id is not None and (not isinstance(operation_id, str) or not operation_id or len(operation_id) > 200):
            raise OpenAPIError("Invalid operation ID")
        url = cls._description_url(company, api_index)
        async with _safe_client() as client:
            document, _ = await _fetch(client, url, authorize_destination)
        api = cls(None, document, url, protocol_version=company.protocol_version)
        result = {"anonymous_operations": [], "account_operations": [], "truncated": False}
        operations_by_id = api._operations()

        count = 0
        for key, operations in (("anonymous_operations", api.operations()), ("account_operations", api.account_operations())):
            for operation in operations:
                if operation_id is not None and operation["operation_id"] != operation_id:
                    continue
                spec = operations_by_id[operation["operation_id"]][2]
                security = spec.get("security", document.get("security"))
                operation["other_auth_options_present"] = (isinstance(security, list)
                    and any(not _security_options(document, [option]) for option in security))
                result[key].append(operation)
                count += 1
                if count > 100 or len(json.dumps(result, ensure_ascii=True)) > 24000:
                    result[key].pop()
                    result["truncated"] = True
                    return result
        return result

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
                if None not in _security_options(self.document, operation.get("security", self.document.get("security"))):
                    continue
                self._server(entry, operation)
                params = _parameters(self.document, entry, operation, self.version)
                names = {p["name"] for p in params if p["in"] == "path"}
                plain_path = re.sub(r"\{[A-Za-z0-9_.-]+\}", "x", path)
                if "{" in plain_path or "}" in plain_path or set(re.findall(r"\{([^{}]+)\}", path)) != names or any(part in (".", "..") for part in path.split("/")) or path.startswith("//"):
                    continue
                result.append({"operation_id": name, "summary": str(operation.get("summary", ""))[:500], "description": str(operation.get("description", ""))[:1000], "parameters": params, "challenge_account_read_supported": self.version != "0.4" and _challenge_supported(self.document, operation.get("security", self.document.get("security")))})
            except OpenAPIError:
                continue
        return result

    def account_operations(self):
        """List interpretable OAuth GETs, their scope alternatives and runtime support."""
        result = []
        for name, (path, entry, spec) in self._operations().items():
            try:
                security = spec.get('security', self.document.get('security'))
                if not isinstance(security, list):
                    continue
                options = [option for option in _security_options(self.document, security) if option is not None]
                if not options:
                    continue
                self._server(entry, spec)
                params = _parameters(self.document, entry, spec, self.version)
                names = {p['name'] for p in params if p['in'] == 'path'}
                plain_path = re.sub(r'\{[A-Za-z0-9_.-]+\}', 'x', path)
                if ('{' in plain_path or '}' in plain_path or set(re.findall(r'\{([^{}]+)\}', path)) != names
                        or any(part in ('.', '..') for part in path.split('/')) or path.startswith('//')):
                    continue
                result.append({'operation_id': name, 'summary': str(spec.get('summary', ''))[:500],
                               'description': str(spec.get('description', ''))[:1000],
                               'parameters': params, 'scope_options': options, 'account_read_supported': self.version != '0.4'})
            except OpenAPIError:
                continue
        return result

    async def get(self, operation_id, parameters=None, *, authorize_destination=None):
        return await self._get(operation_id, parameters, authorize_destination=authorize_destination)

    async def signed_in_get(self, operation_id, tokens, parameters=None, *, authorize_account, authorize_destination=None):
        """Read one approved OAuth operation using the existing Session and coverage."""
        if authorize_account is None:
            raise OpenAPIError('Account use requires host authorization')
        return await self._get(operation_id, parameters, authorize_destination=authorize_destination,
                               tokens=tokens, authorize_account=authorize_account)

    async def challenge_signed_in_get(self, operation_id, tokens, parameters=None, *, authorize_account, authorize_destination=None):
        """Probe a declared Bearer alternative and use a token only after host approval."""
        if not callable(authorize_account):
            raise OpenAPIError('Account use requires host authorization')
        return await self._get(operation_id, parameters, authorize_destination=authorize_destination,
                               tokens=tokens, authorize_account=authorize_account, challenge=True)

    async def resource_for(self, operation_id, *, authorize_destination=None):
        """Return the resource argument needed for a token for an advertised GET."""
        operation = self._operations().get(operation_id)
        if operation is None:
            raise OpenAPIError('Unknown GET operation')
        _, entry, spec = operation
        server = self._server(entry, spec)
        if urlsplit(server).hostname != urlsplit(self.session.company.source_url).hostname:
            if authorize_destination is None:
                raise OpenAPIError('API destination requires operator authorization')
            await _authorize_url(server, authorize_destination)
        return await self._resource_for_server(server)

    async def _resource_for_server(self, server):
        try:
            return await _resource_for_server(server, self.session.company_host, self.session.company.identifier)
        except OAuthError as exc:
            message = 'Invalid protected resource metadata' if exc.code == 'invalid_metadata' else 'Resource issuer is not the company issuer'
            raise OpenAPIError(message) from exc

    async def _get(self, operation_id, parameters=None, *, authorize_destination=None, tokens=None, authorize_account=None, challenge=False):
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
                if not _challenge_supported(self.document, security) or tokens.token_type.lower() != 'bearer':
                    raise OpenAPIError('Unsupported Bearer alternative')
                if not tokens.scopes <= tokens.grant_scopes:
                    raise OpenAPIError('Token exceeds its grant')
            binding = (tokens.access_token, tokens.token_type, tokens.dpop_key, frozenset(tokens.scopes), frozenset(tokens.grant_scopes),
                       tokens.issuer, tokens.client_id, tokens.user_id, tokens.resource, tokens.refresh_status,
                       self.session.company.identifier, self.session.client_id, self.session.user_id, self.session.sid)
            if (tokens.issuer != self.session.company.identifier or tokens.client_id != self.session.client_id
                    or not tokens.user_id or tokens.user_id != self.session.user_id
                    or tokens.refresh_status != 'ready'):
                raise OpenAPIError('Account is not valid for this session')
        server = self._server(entry, spec)
        values = {} if parameters is None else parameters
        if not isinstance(values, dict) or len(values) > 30:
            raise OpenAPIError("Invalid parameters")
        definitions = _parameters(self.document, entry, spec, self.version)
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
            constraints = {key: val for key, val in schema.items() if key != "multipleOf"}
            if (not _validator(self.document)(constraints).is_valid(value) or
                    "multipleOf" in schema and kind in ("integer", "number") and
                    (Fraction(str(value)) / Fraction(str(schema["multipleOf"]))).denominator != 1):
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
        if tokens is not None:
            if challenge:
                response = await self.session._request('GET', url, params=query,
                    authorize_url=lambda candidate: candidate == target, capture_challenge=True)
                header = response.headers.get('www-authenticate', '') if response.headers else ''
                match = len(header) <= 1024 and re.fullmatch(r'Bearer[ \t]+scope="([\x21\x23-\x5b\x5d-\x7e]+(?: [\x21\x23-\x5b\x5d-\x7e]+)*)"', header, re.IGNORECASE)
                scopes = match.group(1).split(' ') if response.status_code == 401 and match else []
                if not scopes or len(scopes) != len(set(scopes)) or set(scopes) != tokens.scopes:
                    raise OpenAPIError('Bearer challenge or token scope is unsupported')
                await _authorize_url(target, lambda candidate: authorize_account(candidate, frozenset(scopes)))
            else:
                await _authorize_url(target, authorize_account)
            resource = await self._resource_for_server(server)
            if tokens.resource != resource:
                raise OpenAPIError('Account token is for a different resource')
            def validate_binding():
                if binding != (tokens.access_token, tokens.token_type, tokens.dpop_key, frozenset(tokens.scopes), frozenset(tokens.grant_scopes),
                               tokens.issuer, tokens.client_id, tokens.user_id, tokens.resource, tokens.refresh_status,
                               self.session.company.identifier, self.session.client_id, self.session.user_id, self.session.sid):
                    raise OpenAPIError('Account token changed during authorization')
            async with tokens._refresh_lock:
                validate_binding()
                return await self.session._request('GET', url, params=query,
                    authorize_url=lambda candidate: candidate == target, tokens=tokens, validate_binding=validate_binding)
        if self.version == "0.4":
            return await self.session._request("GET", url, params=query, authorize_url=lambda candidate: candidate == target, legacy_openapi=True)
        return await self.session.request("GET", url, params=query, authorize_url=lambda candidate: candidate == target)
