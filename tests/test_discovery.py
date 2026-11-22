import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from personal_agent_protocol import DiscoveryClient

from poppy_agent import DiscoveryError, discover, discover_async


async def public_resolver(host):
    return ["93.184.216.34"]


def client_for(handler):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    class Client(DiscoveryClient):
        def __init__(self, **kwargs):
            super().__init__(http_client=http, address_resolver=public_resolver, **kwargs)
        async def __aexit__(self, *args):
            await http.aclose()
    return Client


@pytest.mark.parametrize("version", ["1.0", "0.4"])
def test_real_sdk_validates_discovery(version):
    def handler(request):
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(404)
        return httpx.Response(200, json={"protocol_version": version,
            "organization": {"name": "Example", "domain": "example.com"}, "web": {},
            "custom": "preserved"})
    with patch("poppy_agent.DiscoveryClient", client_for(handler)):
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
    with patch("poppy_agent.DiscoveryClient", client_for(handler)), pytest.raises(DiscoveryError) as error:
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
    from personal_agent_protocol.reactor import PublicUrlSafetyPolicy, build_pap_reactor
    seen, fetched, agents = [], [], []
    def handler(request):
        fetched.append(str(request.url))
        agents.append(request.headers.get("user-agent"))
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"location": "https://other.example/.well-known/poppy.json"})
        return httpx.Response(200, json={"protocol_version": "1.0",
            "organization": {"name": "Other", "domain": "other.example"}, "web": {}})
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    def build(*, plugins, http_client):
        http.headers.update(http_client.headers)
        platform, _ = build_pap_reactor(http_client=http, address_resolver=public_resolver, plugins=plugins)
        return platform, None
    monkeypatch.setattr("poppy_agent.PublicUrlSafetyPolicy", lambda: PublicUrlSafetyPolicy(public_resolver))
    monkeypatch.setattr("poppy_agent.build_pap_reactor", build)
    def authorize(url):
        seen.append(url)
        return "other.example" not in url
    with pytest.raises(DiscoveryError) as error:
        discover("example.com", authorize_url=authorize, user_agent="PoppySearchBot/0.1")
    assert error.value.code == "url_not_authorized"
    assert seen == ["https://example.com/.well-known/poppy.json", "https://other.example/.well-known/poppy.json"]
    assert fetched == [seen[0]]
    assert agents == ["PoppySearchBot/0.1"]


def test_policy_rejects_private_before_callback():
    seen = []
    with pytest.raises(DiscoveryError) as error:
        discover("127.0.0.1", authorize_url=lambda url: seen.append(url) or True)
    assert error.value.code == "unsafe_address"
    assert not seen


def test_policy_covers_selected_version_and_resource_metadata(monkeypatch):
    from personal_agent_protocol.reactor import PublicUrlSafetyPolicy, build_pap_reactor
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
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    def build(*, plugins, http_client):
        http.headers.update(http_client.headers)
        platform, _ = build_pap_reactor(http_client=http, address_resolver=public_resolver, plugins=plugins)
        return platform, None
    monkeypatch.setattr("poppy_agent.PublicUrlSafetyPolicy", lambda: PublicUrlSafetyPolicy(public_resolver))
    monkeypatch.setattr("poppy_agent.build_pap_reactor", build)
    result = discover("example.com", authorize_url=lambda url: seen.append(url) or True)
    assert seen == fetched == ["https://example.com/.well-known/poppy.json", "https://example.com/poppy/1.json", "https://example.com/.well-known/oauth-protected-resource"]
    assert result.protocol_version == "1.0"
    assert result.source_url == seen[0]
    assert result.document_source_url is None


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
