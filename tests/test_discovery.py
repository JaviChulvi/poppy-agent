import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from poppy_agent import DiscoveryError, discover, discover_async, _resolve_addresses as _real_resolver


async def public_resolver(host):
    if host == "127.0.0.1":
        raise DiscoveryError("unsafe_address", "Non-public address")
    return ["93.184.216.34"]


def client_for(handler):
    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler),
            headers={"User-Agent": kwargs["user_agent"]} if kwargs.get("user_agent") else {})
    return client


@pytest.fixture(autouse=True)
def resolver(monkeypatch):
    monkeypatch.setattr("poppy_agent._resolve_addresses", public_resolver)


@pytest.mark.parametrize("version", ["1.0", "0.4"])
def test_validates_discovery(version):
    def handler(request):
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(404)
        return httpx.Response(200, json={"protocol_version": version,
            "organization": {"name": "Example", "domain": "example.com"}, "web": {},
            "custom": "preserved"})
    with patch("poppy_agent._safe_client", client_for(handler)):
        result = discover("example.com")
    assert result.protocol_version == version
    assert result.source_url == "https://example.com/.well-known/poppy.json"
    assert result.interfaces == {"web": {}}
    assert result.document["custom"] == "preserved"
    assert result.to_dict()["input_domain"] == "example.com"


def test_invalid_and_private_domains():
    for domain in (None, "127.0.0.1"):
        with pytest.raises(DiscoveryError) as error:
            discover(domain)
        assert error.value.code in {"invalid_domain", "unsafe_address"}


def test_mismatch_is_safe_error():
    def handler(request):
        return httpx.Response(200, json={"protocol_version": "1.0",
            "organization": {"name": "Example", "domain": "other.com"}, "web": {}})
    with patch("poppy_agent._safe_client", client_for(handler)), pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "organization_domain_mismatch"


def test_sync_call_from_running_loop():
    async def fake(domain, **kwargs):
        return domain
    with patch("poppy_agent.discover_async", fake):
        async def run():
            assert discover("example.com") == "example.com"
        asyncio.run(run())


def test_hermes_registers_and_returns_json():
    import json
    spec = importlib.util.spec_from_file_location("hermes_poppy", Path(__file__).parents[1] / "hermes/poppy/__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Context:
        def register_tool(self, **kwargs):
            if kwargs["name"] == "poppy_discover":
                self.tool = kwargs
    ctx = Context()
    module.register(ctx)
    data = json.loads(ctx.tool["handler"]({"domain": None}))
    assert data["error"] == "invalid_domain"


def test_policy_runs_before_redirect_and_resource_fetch(monkeypatch):
    seen, fetched, agents = [], [], []
    def handler(request):
        fetched.append(str(request.url))
        agents.append(request.headers.get("user-agent"))
        return httpx.Response(302, headers={"location": "https://other.example/.well-known/poppy.json"})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    def authorize(url):
        seen.append(url)
        return "other.example" not in url
    with pytest.raises(DiscoveryError) as error:
        discover("example.com", authorize_url=authorize, user_agent="PoppySearchBot/0.1")
    assert error.value.code == "url_not_authorized"
    assert seen == ["https://example.com/.well-known/poppy.json", "https://other.example/.well-known/poppy.json"]
    assert fetched == [seen[0]]
    assert agents == ["PoppySearchBot/0.1"]


def test_policy_rejects_private_before_callback(monkeypatch):
    import poppy_agent
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", poppy_agent._original_resolver if hasattr(poppy_agent, "_original_resolver") else _real_resolver)
    seen = []
    with pytest.raises(DiscoveryError) as error:
        discover("127.0.0.1", authorize_url=lambda url: seen.append(url) or True)
    assert error.value.code == "unsafe_address"
    assert not seen


def test_policy_covers_selected_version_and_resource_metadata(monkeypatch):
    seen, fetched = [], []
    def handler(request):
        fetched.append(str(request.url))
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "0.4",
                "supported_versions": {"1.0": "https://example.com/poppy/1.json"},
                "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
        if request.url.path == "/poppy/1.json":
            return httpx.Response(200, json={"protocol_version": "1.0",
                "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
        return httpx.Response(404)
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    result = discover("example.com", authorize_url=lambda url: seen.append(url) or True)
    assert seen == fetched == ["https://example.com/.well-known/poppy.json", "https://example.com/poppy/1.json", "https://example.com/.well-known/oauth-protected-resource"]
    assert result.protocol_version == "1.0"
    assert result.source_url == seen[0]
    assert result.document_source_url == seen[1]


def test_hermes_search_uses_only_configured_index(monkeypatch):
    import json
    spec = importlib.util.spec_from_file_location("hermes_poppy_search", Path(__file__).parents[1] / "hermes/poppy/__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools["poppy_search"]["handler"]
    monkeypatch.delenv("POPPY_SEARCH_URL", raising=False)
    assert json.loads(handler({"query": "shoes"}))["error"] == "search_not_configured"
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://index.example")
    calls = []
    monkeypatch.setattr(module, "search", lambda query, **kwargs: calls.append((query, kwargs)) or {"results": []})
    assert json.loads(handler({"query": "shoes", "base_url": "https://attacker.example"}))["success"]
    assert calls[0][1]["base_url"] == "https://index.example"


def test_hermes_discovery_reports_protocol_and_api_types(monkeypatch):
    import json
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("hermes_poppy_types", Path(__file__).parents[1] / "hermes/poppy/__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setattr(module, "discover", lambda domain: SimpleNamespace(
        organization={"name": "Example", "domain": "example.com"}, source_url="https://example.com/.well-known/poppy.json", protocol_version="0.4",
        interfaces={"agent": {"protocols": [{"type": "ucp"}]}, "apis": [{"type": "mcp"}], "web": {"disabled": True}}))
    data = json.loads(ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"}))
    assert data["interfaces"] == {"conversation_protocols": ["ucp"], "api_types": ["mcp"], "web_advertised": True, "web_disabled": True}


def test_hermes_discovery_redacts_untrusted_error(monkeypatch):
    import json
    spec = importlib.util.spec_from_file_location("hermes_poppy_error", Path(__file__).parents[1] / "hermes/poppy/__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    def fail(domain):
        raise DiscoveryError("secret-content" * 100, "secret-message" * 1000)
    monkeypatch.setattr(module, "discover", fail)
    result = ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"})
    assert json.loads(result) == {"success": False, "error": "discovery_failed", "message": "Discovery failed."}
    assert "secret" not in result


def test_empty_issuer_is_rejected(monkeypatch):
    def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
        return httpx.Response(200, json={"resource": "https://example.com", "authorization_servers": [""]})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "invalid_metadata"


def test_invalid_protocol_endpoint_is_rejected(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "agent": {"protocols": [{"type": "poppy", "endpoint": "http://localhost", "description": "bad"}]}})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "invalid_document"


def test_verified_issuer_and_authorized_metadata(monkeypatch):
    seen = []
    def handler(request):
        path = request.url.path
        if path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
        if path == "/.well-known/oauth-protected-resource":
            return httpx.Response(200, json={"resource": "https://example.com", "authorization_servers": ["https://auth.example/tenant"]})
        return httpx.Response(200, json={"issuer": "https://auth.example/tenant", "protected_resources": ["https://example.com"], "grant_types_supported": ["refresh_token"], "token_endpoint": "https://auth.example/token", "revocation_endpoint": "https://auth.example/revoke"})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    result = discover("example.com", authorize_url=lambda url: seen.append(url) or True)
    assert result.identifier == "https://auth.example/tenant"
    assert seen[-1] == "https://auth.example/.well-known/oauth-authorization-server/tenant"


@pytest.mark.parametrize("resource,accepted", [("https://EXAMPLE.COM", True), ("https://example.com:443", True), ("https://example.com/other", False), ("https://evil.example", False)])
def test_issuer_protected_resource_normalizes_host(monkeypatch, resource, accepted):
    def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(200, json={"resource": "https://example.com", "authorization_servers": ["https://auth.example"]})
        return httpx.Response(200, json={"issuer": "https://auth.example", "protected_resources": [resource], "grant_types_supported": ["refresh_token"], "token_endpoint": "https://auth.example/token", "revocation_endpoint": "https://auth.example/revoke"})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    if accepted:
        assert discover("example.com").identifier == "https://auth.example"
    else:
        with pytest.raises(DiscoveryError, match="Issuer is not verified"):
            discover("example.com")


def test_redirect_must_end_at_well_known_path(monkeypatch):
    def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(302, headers={"location": "https://example.com/uploads/poppy.json"})
        return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "invalid_redirect"


def test_missing_descriptions_are_preserved(monkeypatch):
    document = {"protocol_version": "0.4", "organization": {"name": "Example", "domain": "example.com"},
                "agent": {"protocols": [{"type": "ucp", "endpoint": "https://example.com/ucp"}]},
                "apis": [{"type": "mcp", "url": "https://example.com/mcp"}]}
    def handler(request):
        return httpx.Response(404) if request.url.path.endswith("oauth-protected-resource") else httpx.Response(200, json=document)
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    assert discover("example.com").document == document
    document["agent"]["protocols"][0]["description"] = 42
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "invalid_document"


@pytest.mark.parametrize("connection_addresses,expected_dials", [
    (["127.0.0.1"], []),
    (["93.184.216.34", "10.0.0.1"], []),
    (["93.184.216.34"], ["93.184.216.34"]),
])
def test_transport_pins_public_dns_at_connection(monkeypatch, connection_addresses, expected_dials):
    import socket
    from poppy_agent import _safe_client, _fetch

    monkeypatch.setattr("poppy_agent._resolve_addresses", _real_resolver)
    dials = []

    async def run():
        lookups = []
        async def getaddrinfo(host, port, **kwargs):
            lookups.append(host)
            addresses = ["93.184.216.34"] if len(lookups) == 1 else connection_addresses
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443)) for address in addresses]
        async def create_connection(protocol_factory, host, port, **kwargs):
            dials.append(host)
            raise OSError("blocked by test")
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(asyncio.get_running_loop(), "create_connection", create_connection)
        async with _safe_client() as client:
            with pytest.raises(DiscoveryError) as error:
                await _fetch(client, "https://example.com/.well-known/poppy.json", None)
        assert error.value.code == ("network_error" if expected_dials else "unsafe_address")
        assert lookups == ["example.com", "example.com"]
        assert dials == expected_dials
    asyncio.run(run())


def test_discovery_rejects_compressed_metadata_before_read(monkeypatch):
    def handler(request):
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip"))
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "invalid_document"


def test_authorization_receives_actual_normalized_url(monkeypatch):
    seen = []
    def handler(request):
        return httpx.Response(200, json={"protocol_version": "0.4", "supported_versions": {"1.0": "https://example.com/allowed/../secret"}, "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com", authorize_url=lambda url: seen.append(url) or "/secret" not in url)
    assert error.value.code == "url_not_authorized"
    assert seen[-1] == "https://example.com/secret"


def test_discovery_total_timeout(monkeypatch):
    import poppy_agent
    async def slow(*args, **kwargs):
        await asyncio.sleep(1)
    monkeypatch.setattr(poppy_agent, "_fetch_response", slow)
    original_wait_for = asyncio.wait_for
    async def short_wait(awaitable, timeout):
        return await original_wait_for(awaitable, timeout=0.001)
    monkeypatch.setattr(poppy_agent.asyncio, "wait_for", short_wait)
    async def run():
        with pytest.raises(DiscoveryError) as error:
            await poppy_agent._fetch(None, "https://example.com", None)
        assert error.value.code == "network_error"
    asyncio.run(run())


def test_authorization_delay_is_outside_network_timeout(monkeypatch):
    import time
    import poppy_agent
    original_wait_for = asyncio.wait_for
    async def short_wait(awaitable, timeout):
        return await original_wait_for(awaitable, timeout=0.02)
    monkeypatch.setattr(poppy_agent.asyncio, "wait_for", short_wait)
    def handler(request):
        return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}}) if request.url.path.endswith("poppy.json") else httpx.Response(404)
    monkeypatch.setattr(poppy_agent, "_safe_client", client_for(handler))
    def authorize(url):
        time.sleep(0.05)
        return True
    assert discover("example.com", authorize_url=authorize).protocol_version == "1.0"
