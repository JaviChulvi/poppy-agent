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
    async def fake(domain):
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
            self.tool = kwargs
    ctx = Context()
    module.register(ctx)
    data = json.loads(ctx.tool["handler"]({"domain": None}))
    assert data["error"] == "invalid_domain"
