import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpcore
import httpx
import pytest

import poppy_agent
from poppy_agent import (
    DiscoveryError,
    _parse_rfc3339,
    discover,
    discover_async,
    discover_ucp_async,
)
from poppy_agent import _resolve_addresses as _real_resolver
from poppy_agent._ask_result import parse_ask_response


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


@pytest.mark.parametrize("status", [403, 404, 500, 503])
def test_http_errors_expose_status_code(monkeypatch, status):
    monkeypatch.setattr("poppy_agent._safe_client", client_for(lambda request: httpx.Response(status)))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "http_error"
    assert error.value.status_code == status
    assert error.value.retry_after is None
    assert error.value.rate_limit_url is None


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


def test_429_blocks_same_metadata_url_across_sync_and_async_calls(monkeypatch):
    monkeypatch.setattr('poppy_agent._rate_limits', {})
    seen = []
    def handler(request):
        seen.append(str(request.url))
        if request.url.host == 'example.com':
            return httpx.Response(429, headers={'Retry-After': '60'})
        if request.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        return httpx.Response(200, json={'protocol_version': '1.0', 'organization': {'name': 'Other', 'domain': 'other.example'}, 'web': {}})
    monkeypatch.setattr('poppy_agent._safe_client', client_for(handler))
    for call in (lambda: discover('example.com'), lambda: asyncio.run(discover_async('EXAMPLE.COM'))):
        with pytest.raises(DiscoveryError) as error:
            call()
        assert error.value.code == 'http_error'
        assert error.value.status_code == 429
        # Floating-point deadline arithmetic can round the remaining delay just above 60.
        assert 1 <= error.value.retry_after <= 61
    assert seen == ['https://example.com/.well-known/poppy.json']
    async def concurrent_attempts():
        return await asyncio.gather(*(discover_async('example.com') for _ in range(10)), return_exceptions=True)
    errors = asyncio.run(concurrent_attempts())
    assert all(isinstance(error, DiscoveryError) and error.status_code == 429 for error in errors)
    assert seen == ['https://example.com/.well-known/poppy.json']
    assert discover('other.example').organization['name'] == 'Other'


@pytest.mark.parametrize('header,expected', [('0', 0), ('not-a-date', None), ('9' * 20, 86400)])
def test_429_untrusted_retry_after_is_safe(monkeypatch, header, expected):
    monkeypatch.setattr('poppy_agent._rate_limits', {})
    seen = []
    def handler(request):
        seen.append(request.url)
        return httpx.Response(429, headers={'Retry-After': header})
    monkeypatch.setattr('poppy_agent._safe_client', client_for(handler))
    for _ in range(2):
        with pytest.raises(DiscoveryError) as error:
            discover('example.com')
        assert error.value.status_code == 429
        assert error.value.retry_after == expected
        assert error.value.rate_limit_url == "https://example.com/.well-known/poppy.json"
    assert len(seen) == (1 if header.isdigit() and header != '0' else 2)


def test_429_http_date_and_expired_entry(monkeypatch):
    import time
    from email.utils import format_datetime

    monkeypatch.setattr('poppy_agent._rate_limits', {})
    date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120), usegmt=True)
    monkeypatch.setattr('poppy_agent._safe_client', client_for(lambda request: httpx.Response(429, headers={'Retry-After': date})))
    with pytest.raises(DiscoveryError) as error:
        discover('example.com')
    assert 118 <= error.value.retry_after <= 120
    poppy_agent._rate_limits['https://example.com/.well-known/poppy.json'] = time.monotonic() - 1
    assert poppy_agent._rate_limited('https://example.com/.well-known/poppy.json') == 0
    assert not poppy_agent._rate_limits


def test_rate_limit_arriving_during_authorization_blocks_send(monkeypatch):
    monkeypatch.setattr('poppy_agent._rate_limits', {})
    seen = []
    monkeypatch.setattr('poppy_agent._safe_client', client_for(lambda request: seen.append(request.url) or httpx.Response(200)))
    def authorize(url):
        poppy_agent._rate_limited(url, 60)
        return True
    with pytest.raises(DiscoveryError) as error:
        discover('example.com', authorize_url=authorize)
    assert error.value.status_code == 429
    assert not seen


def test_ucp_profile_rate_limit_is_scoped_to_profile_url(monkeypatch):
    monkeypatch.setattr('poppy_agent._rate_limits', {})
    seen = []
    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith('poppy.json'):
            return httpx.Response(200, json={'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
                                             'extensions': {'ucp': [{'version': '1'}]}, 'web': {}})
        if request.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        return httpx.Response(429, headers={'Retry-After': '60'})
    monkeypatch.setattr('poppy_agent._safe_client', client_for(handler))
    for _ in range(2):
        with pytest.raises(DiscoveryError) as error:
            asyncio.run(discover_ucp_async('example.com'))
        assert error.value.status_code == 429
    assert seen.count('/.well-known/ucp') == 1
    assert seen.count('/.well-known/poppy.json') == 2


def test_ucp_profile_uses_validated_company_host_and_authorization(monkeypatch):
    seen = []
    def handler(request):
        seen.append(str(request.url))
        if request.url.host == "www.example.com":
            return httpx.Response(302, headers={"location": "https://example.com/.well-known/poppy.json"})
        if request.url.path.endswith("poppy.json"):
            return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"},
                "extensions": {"ucp": [{"version": "1"}]}, "web": {}})
        if request.url.path.endswith("oauth-protected-resource"):
            return httpx.Response(404)
        return httpx.Response(200, json={"ucp": {"version": "2026-08-25", "capabilities": {"dev.ucp.common.ask": []}}})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    allowed = []
    profile = asyncio.run(discover_ucp_async("www.example.com", authorize_url=lambda url: allowed.append(url) or True))
    assert profile["ucp"]["version"] == "2026-08-25"
    assert seen[-1] == "https://example.com/.well-known/ucp"
    assert allowed == seen


@pytest.mark.parametrize("mode", ["unadvertised", "refused", "redirect"])
def test_ucp_profile_does_not_fetch_unadvertised_or_redirected_targets(monkeypatch, mode):
    seen = []
    def handler(request):
        seen.append(str(request.url))
        if request.url.path.endswith("poppy.json"):
            return httpx.Response(200, json={"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"},
                "extensions": {} if mode == "unadvertised" else {"ucp": [{"version": "1"}]}, "web": {}})
        if request.url.path.endswith("oauth-protected-resource"):
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": "https://other.example/ucp"})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        asyncio.run(discover_ucp_async("example.com", authorize_url=lambda url: mode != "refused" or not url.endswith("/ucp")))
    assert error.value.code == {"unadvertised": "ucp_not_advertised", "refused": "url_not_authorized", "redirect": "invalid_redirect"}[mode]
    assert all("other.example" not in url for url in seen)
    assert ("https://example.com/.well-known/ucp" in seen) == (mode == "redirect")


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


def test_null_version_url_cannot_select_unsupported_document(monkeypatch):
    def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={"protocol_version": "2.0",
                "supported_versions": {"1.0": None},
                "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
        return httpx.Response(404)
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "invalid_document"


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
    assert result.issuer_metadata["issuer"] == result.identifier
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

    from poppy_agent import _fetch, _safe_client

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


@pytest.mark.parametrize("raised,expected", [
    (httpcore.ConnectTimeout("dial timeout"), httpx.ConnectTimeout),
    (httpcore.ReadTimeout("read timeout"), httpx.ReadTimeout),
    (httpcore.ConnectError("dial failed"), httpx.ConnectError),
    (httpcore.RemoteProtocolError("bad http"), httpx.RemoteProtocolError),
])
def test_public_transport_maps_httpcore_exceptions(raised, expected):
    from poppy_agent import _PublicTransport

    class FailingPool:
        async def handle_async_request(self, request):
            raise raised

        async def aclose(self):
            pass

    async def run():
        transport = _PublicTransport()
        await transport.aclose()
        transport.pool = FailingPool()
        async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
            with pytest.raises(expected):
                await client.get("https://example.com/")

    asyncio.run(run())


def test_public_transport_maps_stream_exceptions_and_closes():
    from poppy_agent import _PublicTransport

    closed = False

    class FailingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise httpcore.ReadTimeout("stream stalled")

        async def aclose(self):
            nonlocal closed
            closed = True

    class StreamPool:
        async def handle_async_request(self, request):
            return httpcore.Response(200, content=FailingStream())

        async def aclose(self):
            pass

    async def run():
        transport = _PublicTransport()
        await transport.aclose()
        transport.pool = StreamPool()
        async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
            with pytest.raises(httpx.ReadTimeout):
                async with client.stream("GET", "https://example.com/") as response:
                    async for _ in response.aiter_bytes():
                        pass

    asyncio.run(run())
    assert closed


def test_public_transport_maps_pool_shutdown_exceptions():
    from poppy_agent import _PublicTransport

    class FailingClosePool:
        async def handle_async_request(self, request):
            return httpcore.Response(200, content=b"ok")

        async def aclose(self):
            raise httpcore.ReadError("close failed")

    async def run():
        transport = _PublicTransport()
        await transport.aclose()
        transport.pool = FailingClosePool()
        with pytest.raises(httpx.ReadError):
            async with httpx.AsyncClient(transport=transport, trust_env=False):
                pass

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


def test_transport_tries_next_address_within_timeout(monkeypatch):

    from poppy_agent import _PublicBackend

    async def run():
        monkeypatch.setattr('poppy_agent._resolve_addresses', lambda host: asyncio.sleep(0, result=['2001:4860:4860::8888', '8.8.8.8']))
        backend = _PublicBackend()
        calls = []
        async def connect(host, port, timeout, local_address, socket_options):
            calls.append((host, timeout))
            if len(calls) == 1:
                await asyncio.sleep(timeout)
                raise httpcore.ConnectTimeout()
            return 'connected'
        monkeypatch.setattr(backend.backend, 'connect_tcp', connect)
        assert await backend.connect_tcp('example.com', 443, 0.1) == 'connected'
        assert [call[0] for call in calls] == ['2001:4860:4860::8888', '8.8.8.8']
        assert 0 < calls[1][1] <= 0.1
    asyncio.run(run())


def test_transport_all_fail_and_cancellation(monkeypatch):

    from poppy_agent import _PublicBackend

    async def run():
        monkeypatch.setattr('poppy_agent._resolve_addresses', lambda host: asyncio.sleep(0, result=['8.8.8.8', '1.1.1.1']))
        backend = _PublicBackend()
        calls = []
        async def fail(host, *args):
            calls.append(host)
            raise httpcore.ConnectTimeout()
        monkeypatch.setattr(backend.backend, 'connect_tcp', fail)
        with pytest.raises(httpcore.ConnectTimeout):
            await backend.connect_tcp('example.com', 443, 1)
        assert len(calls) == 2
        async def cancel(host, *args):
            raise asyncio.CancelledError()
        monkeypatch.setattr(backend.backend, 'connect_tcp', cancel)
        with pytest.raises(asyncio.CancelledError):
            await backend.connect_tcp('example.com', 443, 1)
    asyncio.run(run())


@pytest.mark.parametrize('field', ['document', 'map'])
def test_oversized_version_is_safe_error(monkeypatch, field):
    huge = '1' * 5000 + '.0'
    document = {'protocol_version': huge if field == 'document' else '1.0',
                'organization': {'name': 'Example', 'domain': 'example.com'}, 'web': {}}
    if field == 'map':
        document['supported_versions'] = {huge: 'https://example.com/version'}
    monkeypatch.setattr('poppy_agent._safe_client', client_for(lambda request: httpx.Response(200, json=document)))
    with pytest.raises(DiscoveryError) as error:
        discover('example.com')
    assert error.value.code == 'invalid_document'


def test_rate_limit_url_after_redirect(monkeypatch):
    monkeypatch.setattr('poppy_agent._rate_limits', {})
    def handler(request):
        if request.url.host == 'example.com':
            return httpx.Response(302, headers={'location': 'https://other.example/.well-known/poppy.json'})
        return httpx.Response(429, headers={'Retry-After': '60'})
    monkeypatch.setattr('poppy_agent._safe_client', client_for(handler))
    for _ in range(2):
        with pytest.raises(DiscoveryError) as error:
            discover('example.com')
        assert error.value.rate_limit_url == 'https://other.example/.well-known/poppy.json'
        assert error.value.rate_limit_url not in str(error.value)


def test_many_addresses_allow_realistic_first_connection(monkeypatch):

    from poppy_agent import _PublicBackend

    async def run():
        monkeypatch.setattr('poppy_agent._resolve_addresses', lambda host: asyncio.sleep(0, result=[f'8.8.8.{i}' for i in range(1, 21)]))
        backend = _PublicBackend()
        async def connect(host, port, timeout, local_address, socket_options):
            if timeout < 1:
                raise httpcore.ConnectTimeout()
            return 'connected'
        monkeypatch.setattr(backend.backend, 'connect_tcp', connect)
        assert await backend.connect_tcp('example.com', 443, 10) == 'connected'
    asyncio.run(run())


def test_transport_keeps_slow_viable_address_and_cleans_up(monkeypatch):

    from poppy_agent import _PublicBackend

    async def run():
        monkeypatch.setattr('poppy_agent._resolve_addresses', lambda host: asyncio.sleep(0, result=['8.8.8.8', '1.1.1.1']))
        backend = _PublicBackend()
        class Stream:
            closed = False
            async def aclose(self):
                self.closed = True
        stream = Stream()
        calls = []
        async def connect(host, port, timeout, local_address, socket_options):
            calls.append((host, timeout, local_address, socket_options))
            if host == '8.8.8.8':
                await asyncio.sleep(0.06)
                return stream
            raise httpcore.ConnectError()
        monkeypatch.setattr(backend.backend, 'connect_tcp', connect)
        assert await backend.connect_tcp('example.com', 443, 0.1, 'local', ['option']) is stream
        assert not stream.closed
        assert len(calls) == 2 and calls[0][2:] == ('local', ['option'])

        cancelled = asyncio.Event()
        race_started = asyncio.Event()
        async def race(host, *args):
            if host == '8.8.8.8':
                race_started.set()
                try:
                    await asyncio.sleep(10)
                finally:
                    cancelled.set()
            return stream
        monkeypatch.setattr(backend.backend, 'connect_tcp', race)
        assert await backend.connect_tcp('example.com', 443, 1) is stream
        assert cancelled.is_set() and not stream.closed

        release = asyncio.Event()
        both_arrived = asyncio.Event()
        arrived: set[str] = set()
        streams = [Stream(), Stream()]
        async def simultaneous(host, *args):
            arrived.add(host)
            if len(arrived) == 2:
                both_arrived.set()
            await release.wait()
            return streams[host == '1.1.1.1']
        monkeypatch.setattr(backend.backend, 'connect_tcp', simultaneous)
        task = asyncio.create_task(backend.connect_tcp('example.com', 443, 1))
        try:
            await asyncio.wait_for(both_arrived.wait(), timeout=2)
            release.set()
            result = await task
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        assert sum(item.closed for item in streams) == 1
        assert not result.closed

        class FailingStream(Stream):
            async def aclose(self):
                self.closed = True
                raise RuntimeError('close failed')
        streams = [FailingStream(), FailingStream()]
        release.clear()
        arrived.clear()
        both_arrived.clear()
        task = asyncio.create_task(backend.connect_tcp('example.com', 443, 1))
        try:
            await asyncio.wait_for(both_arrived.wait(), timeout=2)
            release.set()
            with pytest.raises(RuntimeError, match='close failed'):
                await task
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        assert all(item.closed for item in streams)

        cancelled.clear()
        race_started.clear()
        monkeypatch.setattr(backend.backend, 'connect_tcp', race)
        task = asyncio.create_task(backend.connect_tcp('example.com', 443, 1))
        try:
            await asyncio.wait_for(race_started.wait(), timeout=2)
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()

        cleanup_started = asyncio.Event()
        finish_cleanup = asyncio.Event()
        async def slow_cleanup(host, *args):
            if host == '8.8.8.8':
                try:
                    await asyncio.sleep(10)
                finally:
                    cleanup_started.set()
                    await finish_cleanup.wait()
            return stream
        monkeypatch.setattr(backend.backend, 'connect_tcp', slow_cleanup)
        task = asyncio.create_task(backend.connect_tcp('example.com', 443, 1))
        try:
            await asyncio.wait_for(cleanup_started.wait(), timeout=2)
        except BaseException:
            finish_cleanup.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        task.cancel()
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream.closed
    asyncio.run(run())


def test_discovery_revalidates_cached_metadata(monkeypatch):
    seen = []
    def handler(request):
        seen.append(request.headers.get("cache-control"))
        if request.url.path.endswith("oauth-protected-resource"):
            return httpx.Response(404)
        return httpx.Response(200, json={"protocol_version": "1.0",
            "organization": {"name": "Example", "domain": "example.com"}, "web": {}})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    discover("example.com")
    assert seen == ["no-cache", "no-cache"]


@pytest.mark.parametrize("addresses,allowed", [
    (["93.184.216.34"], True),
    (["2606:2800:220:1:248:1893:25c8:1946"], True),
    (["::ffff:93.184.216.34"], True),
    (["127.0.0.1"], False),
    (["::ffff:127.0.0.1"], False),
    (["::ffff:224.0.0.1"], False),
    (["::ffff:100.64.0.1"], False),
    (["224.0.0.1"], False),
    (["ff02::1"], False),
    (["64:ff9b::127.0.0.1"], False),
    (["64:ff9b::169.254.169.254"], False),
    (["64:ff9b::93.184.216.34"], False),
    (["93.184.216.34", "224.0.0.1"], False),
])
def test_resolver_rejects_multicast_nat64_and_mapped_non_public(monkeypatch, addresses, allowed):
    import socket
    async def run():
        async def getaddrinfo(host, port, **kwargs):
            return [(socket.AF_INET6 if ":" in addr else socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, 443)) for addr in addresses]
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        if allowed:
            assert await _real_resolver("example.com") == addresses
        else:
            with pytest.raises(DiscoveryError) as error:
                await _real_resolver("example.com")
            assert error.value.code == "unsafe_address"
    asyncio.run(run())


def test_discovery_follows_supported_version_from_future_major_and_preserves_resource_metadata(monkeypatch):
    def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json={
                "protocol_version": "2.0",
                "organization": {"name": "Example", "domain": "example.com"},
                "future_channels": ["v2-only"],
                "supported_versions": {"1.0": "https://example.com/poppy/1.0.json"},
            })
        if request.url.path == "/poppy/1.0.json":
            return httpx.Response(200, json={
                "protocol_version": "1.0",
                "organization": {"name": "Example", "domain": "example.com"},
                "web": {},
            })
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(200, json={
                "resource": "https://example.com",
                "authorization_servers": ["https://auth.example"],
                "scopes_supported": ["orders:read"],
            })
        return httpx.Response(200, json={
            "issuer": "https://auth.example",
            "protected_resources": ["https://example.com"],
            "grant_types_supported": ["refresh_token"],
            "token_endpoint": "https://auth.example/token",
            "revocation_endpoint": "https://auth.example/revoke",
        })
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    result = discover("example.com")
    assert result.protocol_version == "1.0"
    assert result.document_source_url == "https://example.com/poppy/1.0.json"
    assert result.protected_resource_metadata == {
        "resource": "https://example.com",
        "authorization_servers": ["https://auth.example"],
        "scopes_supported": ["orders:read"],
    }


def test_discovery_future_major_without_compatible_version_returns_version_unsupported(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"protocol_version": "2.0", "future_channels": ["v2-only"]})
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == "version_unsupported"


@pytest.mark.parametrize("root,selected_doc,prm,expected_code", [
    (
        {"protocol_version": "2.0", "supported_versions": {"1.0": "https://example.com/v1.json"}},
        {"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}},
        None,
        "invalid_document",
    ),
    (
        {"protocol_version": "2.0", "organization": {"domain": "other.com"}, "supported_versions": {"1.0": "https://example.com/v1.json"}},
        {"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "web": {}},
        None,
        "organization_domain_mismatch",
    ),
    (
        {"protocol_version": "2.0", "organization": {"domain": "example.com"}, "supported_versions": {"1.0": "https://example.com/v1.json"}},
        {"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "auth": {"issuer": "https://one.example"}, "web": {}},
        {"resource": "https://example.com", "authorization_servers": ["https://one.example", "https://two.example"]},
        "invalid_metadata",
    ),
    (
        {"protocol_version": "2.0", "organization": {"domain": "example.com"}, "auth": {"issuer": "https://one.example"}, "supported_versions": {"1.0": "https://example.com/v1.json"}},
        {"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}, "auth": {"issuer": "https://two.example"}, "web": {}},
        {"resource": "https://example.com", "authorization_servers": ["https://one.example", "https://two.example"]},
        "invalid_document",
    ),
    (
        {"protocol_version": "2.0", "organization": {"domain": "example.com"}, "supported_versions": {"1.0": "https://example.com/v1.json"}},
        {"protocol_version": "1.0", "organization": {"name": "Example", "domain": "example.com"}},
        None,
        "invalid_document",
    ),
])
def test_discovery_future_major_preserves_shared_identity_and_selected_validation(monkeypatch, root, selected_doc, prm, expected_code):
    def handler(request):
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json=root)
        if request.url.path == "/v1.json":
            return httpx.Response(200, json=selected_doc)
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(404) if prm is None else httpx.Response(200, json=prm)
        return httpx.Response(404)
    monkeypatch.setattr("poppy_agent._safe_client", client_for(handler))
    with pytest.raises(DiscoveryError) as error:
        discover("example.com")
    assert error.value.code == expected_code


def test_interleave_addresses_happy_eyeballs_order():
    from poppy_agent import _interleave_addresses
    assert _interleave_addresses(["2001:db8::1", "2001:db8::2", "2001:db8::3", "93.184.216.34", "93.184.216.35"]) == [
        "2001:db8::1", "93.184.216.34", "2001:db8::2", "93.184.216.35", "2001:db8::3"
    ]
    assert _interleave_addresses(["93.184.216.34", "93.184.216.35", "2001:db8::1"]) == [
        "93.184.216.34", "2001:db8::1", "93.184.216.35"
    ]
    assert _interleave_addresses(["2001:db8::1", "2001:db8::2"]) == ["2001:db8::1", "2001:db8::2"]
    assert _interleave_addresses(["93.184.216.34", "93.184.216.35", "93.184.216.36"]) == [
        "93.184.216.34", "93.184.216.35", "93.184.216.36"
    ]


def test_public_backend_connect_tcp_interleaves_address_families(monkeypatch):

    from poppy_agent import _PublicBackend

    async def run():
        async def resolve(host):
            return ["2606:2800:220:1::1", "2606:2800:220:1::2", "93.184.216.34"]
        monkeypatch.setattr("poppy_agent._resolve_addresses", resolve)
        attempts = []
        sentinel = object()

        class FakeBackend:
            async def connect_tcp(self, address, port, timeout=None, local_address=None, socket_options=None):
                attempts.append(address)
                if ":" in address:
                    raise httpcore.ConnectError("no ipv6 route")
                return sentinel

        backend = _PublicBackend()
        backend.backend = FakeBackend()
        stream = await backend.connect_tcp("example.com", 443, timeout=2.0)
        assert stream is sentinel
        assert attempts == ["2606:2800:220:1::1", "93.184.216.34"]

    asyncio.run(run())


def test_rfc3339_fractional_seconds_and_lowercase_tz():
    """Python 3.10–3.14 RFC 3339 parser handles 1–9 fractional digits and lowercase t/z."""
    for raw in (
        "2026-10-08T19:03:00Z",
        "2026-10-08t19:03:00z",
        "2026-10-08T19:03:00.5Z",
        "2026-10-08T19:03:00.12z",
        "2026-10-08T19:03:00.1234Z",
        "2026-10-08T19:03:00.12345Z",
        "2026-10-08T19:03:00.1234567Z",
        "2026-10-08T19:03:00.123456789Z",
        "2026-10-08t19:03:00.987654321+02:30",
        "2026-10-08T19:03:00-05:00",
    ):
        dt = _parse_rfc3339(raw)
        assert dt.tzinfo is not None

    assert _parse_rfc3339("2026-10-08T19:03:00.5Z").microsecond == 500000
    assert _parse_rfc3339("2026-10-08T19:03:00.123456789Z").microsecond == 123456

    for bad in (
        "2026-10-08T19:03:00",
        "2026-10-08 19:03:00Z",
        "2026-10-08T19:03:00+25:00",
        "2026-10-08T19:03:00+00:60",
        "2026-02-30T19:03:00Z",
        "2026-10-08T19:03:00.Z",
        "\uff12\uff10\uff12\uff16-10-08T19:03:00Z",
        "",
        123,
    ):
        with pytest.raises(ValueError):
            _parse_rfc3339(bad)

    # Verify Ask continuation expiry parses Go-style RFC3339Nano and lowercase z
    future_nano = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.123456789z")
    ask_res = parse_ask_response(
        {"answer": {"plain": "Yes"}, "conversation": {"id": "c-1", "expires_at": future_nano}},
        binding=("b",),
    )
    assert ask_res.continuation is not None


def test_well_known_traversal_and_trailing_slash_hardening():
    """P0: Prevent /.well-known/ path traversal and strip trailing slashes per RFC 8414/9728 §3.1."""
    from poppy_agent import _well_known_url

    assert _well_known_url("https://auth.example.com/", "oauth-authorization-server") == (
        "https://auth.example.com/.well-known/oauth-authorization-server"
    )
    assert _well_known_url("https://auth.example.com/tenant/", "oauth-authorization-server") == (
        "https://auth.example.com/.well-known/oauth-authorization-server/tenant"
    )
    for bad in (
        "https://shared.example/../../user/evil-as.json",
        "https://shared.example/%2e%2e/evil.json",
        "https://shared.example/%252e%252e/evil.json",
        "https://shared.example/a//b",
        "https://shared.example/a\\b",
        "https://shared.example/a\r\nb",
        "https://shared.example/\x00bad",
    ):
        with pytest.raises(ValueError):
            _well_known_url(bad, "oauth-authorization-server")


def test_discovery_validates_logo_tasks_extensions_urls(monkeypatch):
    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)

    for bad_doc in (
        {"protocol_version": "1.0", "organization": {"name": "X", "domain": "example.com", "logo_uri": "http://example.com/a.png"}, "web": {}},
        {"protocol_version": "1.0", "organization": {"name": "X", "domain": "example.com"}, "web": {}, "tasks": {"endpoint": "javascript:alert(1)"}},
        {"protocol_version": "1.0", "organization": {"name": "X", "domain": "example.com"}, "web": {}, "extensions": {"operations": [{"version": "3", "endpoint": "http://example.com/ops"}]}},
    ):
        monkeypatch.setattr(
            poppy_agent, "_safe_client",
            lambda doc=bad_doc, **kw: httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=doc))),
        )
        with pytest.raises(DiscoveryError) as err:
            asyncio.run(discover_async("example.com"))
        assert err.value.code == "invalid_document"


def test_strict_remote_json_rejects_nan_and_deep_nesting():
    """P1: Reject NaN/Infinity and overly nested JSON before RecursionError or deepcopy crash."""
    from poppy_agent import _parse_json_strict

    with pytest.raises(ValueError):
        _parse_json_strict(b'{"x": NaN}')
    with pytest.raises(ValueError):
        _parse_json_strict(b'{"x": Infinity}')
    with pytest.raises(ValueError, match="nesting"):
        _parse_json_strict(b"[" * 100 + b"]" * 100)
    with pytest.raises(ValueError, match="nesting"):
        _parse_json_strict(b"[" * 5000 + b"]" * 5000)


def test_strict_json_nonfinite_depth_and_rfc3339_high_precision():
    """Verify strict JSON float/depth limits and RFC 3339 arbitrary fractional-second digits."""
    from poppy_agent import _parse_json_strict, _parse_rfc3339

    with pytest.raises(ValueError, match="Non-finite"):
        _parse_json_strict(b'{"amount": 1e9999}')
    with pytest.raises(ValueError, match="Non-finite"):
        _parse_json_strict(b'{"amount": -1e9999}')
    assert _parse_json_strict(b"[" * 64 + b"]" * 64) is not None
    with pytest.raises(ValueError, match="nesting"):
        _parse_json_strict(b"[" * 65 + b"]" * 65)

    parsed = _parse_rfc3339("2026-01-01T12:00:00.1234567890Z")
    assert parsed.year == 2026 and parsed.microsecond == 123456


def test_public_domain_and_capability_helpers():
    from types import SimpleNamespace

    assert poppy_agent.validate_domain("Shop.EXAMPLE.") == "shop.example"
    for bad in ("", "example.com..", "bad host", "https://example.com", "ex\u00e9.com", 123):
        with pytest.raises(ValueError):
            poppy_agent.validate_domain(bad)
    c_ok = SimpleNamespace(
        protocol_version="1.0",
        document={"tasks": {"endpoint": "https://example.com/tasks"}},
        interfaces={"agent": {"protocols": [{"type": "poppy", "access": "session"}]}},
    )
    assert poppy_agent.tasks_endpoint_status(c_ok) == "available"
    assert poppy_agent.supports_signed_out_conversation(c_ok) is True
    c_multi = SimpleNamespace(
        protocol_version="1.0",
        document={},
        interfaces={"agent": {"protocols": [
            {"type": "poppy", "access": "signed_in"},
            {"type": "poppy", "access": "signed_out"},
        ]}},
    )
    assert poppy_agent.supports_signed_out_conversation(c_multi) is True
    c_signed_in = SimpleNamespace(
        protocol_version="1.0", document={}, interfaces={"agent": {"protocols": [{"type": "poppy", "access": "signed_in"}]}},
    )
    assert poppy_agent.tasks_endpoint_status(c_signed_in) == "coverage_not_advertised"
    assert poppy_agent.supports_signed_out_conversation(c_signed_in) is False
