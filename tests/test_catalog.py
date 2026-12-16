import asyncio
import base64
import hashlib
import json

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from referencing import Registry, Resource

from poppy_agent import catalog
from poppy_agent.conversation import ProtocolError, Signer


@pytest.mark.parametrize(('version', 'coverage'), [
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}),
    ('0.4', {'tasks': {'endpoint': 'https://example.com/tasks'}}),
    ('0.4', {'excluded_tasks': {'url': 'https://example.com/excluded'}}),
])
def test_catalog_does_not_bypass_advertised_task_coverage(version, coverage, monkeypatch):
    from types import SimpleNamespace

    async def discover(_):
        return SimpleNamespace(protocol_version=version, document=coverage)

    monkeypatch.setattr(catalog, 'discover_async', discover)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    with pytest.raises(ProtocolError, match='task coverage'):
        asyncio.run(catalog.search_catalog('example.com', 'shoes',
            platform_profile_url='https://agent.example/.well-known/ucp', client_id='https://agent.example',
            pairwise_user_id='user', signer=signer))


@pytest.mark.parametrize('version', ['0.4', '1.0', '1.0-rsa'])
@pytest.mark.parametrize('mode', ['combined_ask', 'sse', 'sse_cr_fragmented', 'sse_large', 'prior_rate', 'invalid_init', 'init_cancelled', 'cleanup_failure', 'cleanup_rate_limit', 'http_error', 'rpc_error', 'session_ended', 'session_ended_flat', 'rate_limit', 'rate_limit_date', 'rate_limit_invalid'])
def test_sdk_discovery_authorization_and_mcp_stream(mode, version, monkeypatch):
    import poppy_agent
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    scanned = []
    if mode == 'sse_large':
        import poppy_agent.session as session_module
        compiled = session_module._SSE_LINE_END
        class Counting:
            def search(self, data, offset):
                match = compiled.search(data, offset)
                scanned.append((match.start() + 1 if match else len(data)) - offset)
                return match
        monkeypatch.setattr(session_module, '_SSE_LINE_END', Counting())
    if mode == 'prior_rate':
        poppy_agent._rate_limited('https://partner.example', 60)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048) if version == '1.0-rsa' else ec.generate_private_key(ec.SECP256R1())
    version = version.removesuffix('-rsa')
    capability = {'version': catalog.VERSION, 'spec': catalog.SPEC, 'schema': catalog.SCHEMA}
    extension = {'version': catalog.VERSION, 'spec': catalog.EXTENSION_SPEC, 'schema': catalog.EXTENSION_SCHEMA,
                 'extends': [catalog.CAPABILITY]}
    caps = {catalog.CAPABILITY: [capability], catalog.EXTENSION: [extension]}
    service = {'version': catalog.VERSION, 'transport': 'mcp', 'schema': catalog.SERVICE_SCHEMA}
    business = {'ucp': {'version': catalog.VERSION, 'capabilities': caps, 'services': {
        'dev.ucp.shopping': [dict(service, endpoint='https://partner.example/mcp')]}}}
    platform = {'ucp': {'version': catalog.VERSION, 'capabilities': caps, 'services': {'dev.ucp.shopping': [service]}}}
    if mode == 'combined_ask':
        from poppy_agent import ask
        merchant_ask = {'version': ask.VERSION, 'schema': ask.SCHEMA}
        business['ucp']['capabilities'] = {**caps, ask.CAPABILITY: [merchant_ask]}
        platform['ucp']['capabilities'] = {**caps, ask.CAPABILITY: [dict(merchant_ask, spec=ask.SPEC)]}
        platform['ucp']['services']['dev.ucp.common'] = [dict(service, schema=ask.SERVICE_SCHEMA)]
    ucp_id = f'https://ucp.dev/{catalog.VERSION}/schemas/ucp.json'
    basic = {'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': ucp_id,
             '$defs': {'business_schema': {}, 'platform_schema': {}}}
    extension_schema = {'$schema': basic['$schema'], '$id': catalog.EXTENSION_SCHEMA,
        '$defs': {'dev.ucp.shopping.catalog.search': {'$defs': {'search_request': {}, 'search_response': {
            'type': 'object', 'required': ['ucp', 'products']}}}}}
    registry = Registry().with_resource(ucp_id, Resource.from_contents(basic)).with_resource(catalog.EXTENSION_SCHEMA, Resource.from_contents(extension_schema))
    seen = []
    searches = []
    def handle(req):
        seen.append(req)
        if req.url.host == 'example.com' and req.url.path.endswith('poppy.json'):
            return httpx.Response(200, json={'protocol_version': version, 'organization': {'name': 'Example', 'domain': 'example.com'},
                                               'web': {}, 'extensions': {'ucp': [{'version': '1'}]}})
        if req.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        if req.url.host == 'example.com' and req.url.path.endswith('/ucp'):
            return httpx.Response(200, json=business)
        if req.url.host == 'agent.example':
            return httpx.Response(200, json=platform)
        if req.method == 'DELETE':
            assert req.headers['mcp-session-id'] == 'session'
            if mode == 'cleanup_rate_limit':
                return httpx.Response(429, headers={'Retry-After': '60'})
            return httpx.Response(503 if mode == 'cleanup_failure' else 204)
        message = json.loads(req.content)
        if message['method'] == 'initialize' and mode.startswith('rate_limit'):
            from datetime import datetime, timedelta, timezone
            from email.utils import format_datetime
            value = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True) if mode == 'rate_limit_date' else 'invalid' if mode == 'rate_limit_invalid' else '60'
            return httpx.Response(429, headers={'Retry-After': value})
        if message['method'] == 'initialize' and mode == 'init_cancelled':
            class Cancelled(httpx.AsyncByteStream):
                async def __aiter__(self):
                    raise asyncio.CancelledError()
                    yield b''
            return httpx.Response(200, headers={'Mcp-Session-Id': 'session'}, stream=Cancelled())
        if message['method'] == 'initialize' and mode == 'invalid_init':
            return httpx.Response(200, headers={'Mcp-Session-Id': 'session'}, content=b'invalid')
        if message['method'] == 'initialize':
            return httpx.Response(200, headers={'Mcp-Session-Id': 'session'}, json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': '2025-03-26'}})
        if message['method'] == 'notifications/initialized':
            return httpx.Response(200, json={})
        searches.append(req)
        if mode in ('session_ended', 'session_ended_flat') and len(searches) == 1:
            error = 'session_ended' if mode == 'session_ended_flat' else {'data': {'code': 'session_ended'}}
            return httpx.Response(400, json={'error': error})
        if mode == 'http_error':
            return httpx.Response(401, json={'error': 'identity_required'})
        if mode == 'rpc_error':
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'error': {'code': -32603}})
        result = {'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {'ucp': {'version': catalog.VERSION, 'capabilities': {catalog.CAPABILITY: [{'version': catalog.VERSION}], catalog.EXTENSION: [{'version': catalog.VERSION}]}}, 'products': [{'id': 'shoe'}]}}}
        if mode == 'combined_ask':
            result['result']['structuredContent']['ucp']['capabilities'][ask.CAPABILITY] = [{'version': ask.VERSION}]
        if mode in ('sse_cr_fragmented', 'sse_large'):
            if mode == 'sse_large':
                result['result']['structuredContent']['padding'] = 'x' * 100000
            class Fragments(httpx.AsyncByteStream):
                async def __aiter__(self):
                    payload = b'\xef\xbb\xbfdata: ' + json.dumps(result).encode() + b'\r\r'
                    for offset in range(0, len(payload), 7):
                        yield payload[offset:offset + 7]
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=Fragments())
        return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, content=('event: message\ndata: ' + json.dumps(result) + '\n\n').encode())
    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def resolve(host): return ['93.184.216.34']
    async def schemas(client): return registry, {}
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(catalog, '_schemas', schemas)
    kwargs = dict(platform_profile_url='https://agent.example:443/profiles/agent%20one.json?version=1&mode=public', client_id='https://agent.example',
                  pairwise_user_id='pairwise', signer=Signer(key, 'key-1'))
    async def run():
        with pytest.raises(ProtocolError, match='not on the company domain'):
            await catalog.search_catalog('example.com', 'shoes', **kwargs)
        assert not any(req.url.host == 'partner.example' for req in seen)
        allowed = []
        kwargs['authorize_destination'] = lambda url: allowed.append(url) or True
        if mode.startswith('rate_limit') or mode == 'prior_rate':
            from poppy_agent.conversation import RetryLater
            for _ in range(2):
                with pytest.raises(RetryLater) as error:
                    await catalog.search_catalog('example.com', 'shoes', **kwargs)
                assert error.value.retry_after is None if mode == 'rate_limit_invalid' else error.value.retry_after > 0
        elif mode in ('combined_ask', 'sse', 'sse_cr_fragmented', 'sse_large', 'session_ended', 'session_ended_flat'):
            result = await catalog.search_catalog('example.com', 'shoes', **kwargs)
            assert result['products'][0]['id'] == 'shoe'
        elif mode == 'cleanup_rate_limit':
            from poppy_agent.conversation import RetryLater
            with pytest.raises(RetryLater) as error:
                await catalog.search_catalog('example.com', 'shoes', **kwargs)
            assert error.value.retry_after > 0
        else:
            with pytest.raises(asyncio.CancelledError if mode == 'init_cancelled' else ProtocolError):
                await catalog.search_catalog('example.com', 'shoes', **kwargs)
        assert allowed == ['https://partner.example/mcp'] * (2 if mode.startswith('rate_limit') or mode == 'prior_rate' else 1)
    asyncio.run(run())
    assert any(str(r.url) == 'https://agent.example/profiles/agent%20one.json?version=1&mode=public' for r in seen)
    cleanup = [r for r in seen if r.url.host == 'partner.example' and r.method == 'DELETE']
    requests = [r for r in seen if r.url.host == 'partner.example' and r.method == 'POST']
    if mode == 'prior_rate':
        assert not requests and not cleanup
        return
    if mode == 'sse_large':
        assert sum(scanned) < 102000
    if mode.startswith('rate_limit'):
        assert poppy_agent._rate_limited('https://partner.example') is None if mode == 'rate_limit_invalid' else poppy_agent._rate_limited('https://partner.example') > 0
        assert len(requests) == 1
        return
    assert len(cleanup) == 1
    if mode in ('invalid_init', 'init_cancelled'):
        assert len(requests) == 1
        return
    assert len(requests) == (4 if mode in ('session_ended', 'session_ended_flat') else 3)
    if mode in ('session_ended', 'session_ended_flat'):
        first = json.loads(base64.urlsafe_b64decode(searches[0].headers['poppy-session'].split('.')[1] + '=='))
        second = json.loads(base64.urlsafe_b64decode(searches[1].headers['poppy-session'].split('.')[1] + '=='))
        assert first['sid'] != second['sid']
    assert all(r.headers['poppy-session'] and 'authorization' not in r.headers for r in requests)
    assert requests[-1].headers['mcp-session-id'] == 'session'
    assert json.loads(requests[-1].content)['params']['arguments']['catalog'] == {'query': 'shoes'}
    digest = base64.b64encode(hashlib.sha256(requests[-1].content).digest()).decode()
    assert requests[-1].headers['content-digest'] == f'sha-256=:{digest}:'
    assert requests[-1].headers['ucp-agent'] == 'profile="https://agent.example:443/profiles/agent%20one.json?version=1&mode=public"'
    assert json.loads(requests[-1].content)['params']['arguments']['meta']['ucp-agent']['profile'] == kwargs['platform_profile_url']
    assert all(r.headers['poppy-version'] == version and r.headers['poppy-extensions'] == '"ucp";v="1"' for r in requests)
    claims = json.loads(base64.urlsafe_b64decode(requests[-1].headers['poppy-session'].split('.')[1] + '=='))
    assert claims['aud'] == 'https://example.com' and claims['htu'] == 'https://partner.example/mcp'


def test_schema_loads_are_shared_between_concurrent_requests(monkeypatch):
    monkeypatch.setattr(catalog, '_schema_cache', None)
    calls = []
    async def load(client):
        calls.append(client)
        await asyncio.sleep(0)
        value = (object(), {})
        catalog._schema_cache = (catalog.time.monotonic() + 60, value)
        return value
    monkeypatch.setattr(catalog, '_load_schemas', load)
    async def run():
        results = await asyncio.gather(*(catalog._schemas(object()) for _ in range(20)))
        assert all(value is results[0] for value in results)
    asyncio.run(run())
    assert len(calls) == 1


def test_schema_load_is_shared_across_event_loops(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    monkeypatch.setattr(catalog, '_schema_cache', None)
    calls = []
    barrier = threading.Barrier(2)
    async def load(client):
        calls.append(client)
        await asyncio.sleep(0.05)
        value = (object(), {})
        catalog._schema_cache = (time.monotonic() + 60, value)
        return value
    monkeypatch.setattr(catalog, '_load_schemas', load)
    def worker():
        barrier.wait()
        return asyncio.run(catalog._schemas(object()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: worker(), range(2)))
    assert len(calls) == 1
    assert results[0] is results[1]


def test_poppy_04_rejects_rsa_identity(monkeypatch):
    from types import SimpleNamespace
    from cryptography.hazmat.primitives.asymmetric import rsa
    async def discover(_):
        return SimpleNamespace(protocol_version='0.4')
    monkeypatch.setattr(catalog, 'discover_async', discover)
    signer = Signer(rsa.generate_private_key(public_exponent=65537, key_size=2048), 'rsa-key')
    with pytest.raises(ValueError, match='requires a P-256'):
        asyncio.run(catalog.search_catalog('example.com', 'shoes',
            platform_profile_url='https://agent.example/.well-known/ucp', client_id='https://agent.example',
            pairwise_user_id='user', signer=signer))


@pytest.mark.parametrize(('listed_url', 'endpoint'), [
    ('https://example.com:443/mcp', 'https://example.com/mcp'),
    ('https://example.com/%6dcp/', 'https://example.com/mcp'),
    ('https://example.com/mcp?variant=1', 'https://example.com/mcp'),
    ('https://example.com/mcp', 'https://example.com/foo/../mcp'),
    ('https://example.com/mcp', 'https://example.com/foo/%2e%2e/mcp'),
    ('https://example.com/mcp', 'https://example.com/foo/%252e%252e/mcp'),
    ('https://example.com/foo/../mcp', 'https://example.com/mcp'),
    ('https://example.com/foo/%2e%2e/mcp', 'https://example.com/mcp'),
    ('https://example.com/foo/%252e%252e/mcp', 'https://example.com/mcp'),
])
def test_poppy_listed_mcp_endpoint_is_rejected_before_any_mcp_call(monkeypatch, listed_url, endpoint):
    from types import SimpleNamespace
    entry = {'version': catalog.VERSION, 'spec': catalog.SPEC, 'schema': catalog.SCHEMA}
    extension = {'version': catalog.VERSION, 'spec': catalog.EXTENSION_SPEC, 'schema': catalog.EXTENSION_SCHEMA, 'extends': [catalog.CAPABILITY]}
    caps = {catalog.CAPABILITY: [entry], catalog.EXTENSION: [extension]}
    service = {'version': catalog.VERSION, 'transport': 'mcp', 'schema': catalog.SERVICE_SCHEMA}
    business = {'ucp': {'version': catalog.VERSION, 'capabilities': caps, 'services': {'dev.ucp.shopping': [dict(service, endpoint=endpoint)]}}}
    platform = {'ucp': {'version': catalog.VERSION, 'capabilities': caps, 'services': {'dev.ucp.shopping': [service]}}}
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'}, document={'apis': [{'type': 'mcp', 'url': listed_url}]})
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=platform)
    def client(): return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async def discover(_): return company
    async def profile(*_): return business
    async def fetch(*_): return platform, 'https://agent.example/.well-known/ucp'
    monkeypatch.setattr(catalog, 'discover_async', discover)
    monkeypatch.setattr(catalog, '_ucp_profile', profile)
    monkeypatch.setattr(catalog, '_fetch', fetch)
    monkeypatch.setattr(catalog, '_safe_client', client)
    with pytest.raises(ProtocolError, match='2025-06-18|Invalid catalog endpoint'):
        asyncio.run(catalog.search_catalog('example.com', 'shoes', platform_profile_url='https://agent.example/.well-known/ucp',
            client_id='https://agent.example', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')))
    assert calls == []


def test_catalog_discovery_respects_metadata_retry_after(monkeypatch):
    import poppy_agent
    seen = []
    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(429, headers={'Retry-After': '60'})
    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async def resolve(host):
        return ['93.184.216.34']
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    async def run():
        for _ in range(2):
            with pytest.raises(poppy_agent.DiscoveryError) as error:
                await catalog.search_catalog('example.com', 'shoes',
                    platform_profile_url='https://agent.example/.well-known/ucp', client_id='https://agent.example',
                    pairwise_user_id='user', signer=signer)
            assert error.value.status_code == 429
            assert error.value.retry_after > 0
    asyncio.run(run())
    assert seen == ['https://example.com/.well-known/poppy.json']


@pytest.mark.parametrize('url', [
    'http://agent.example/profile', 'https://user@agent.example/profile',
    'https://agent.example:444/profile', 'https://agent.example/profile#fragment',
    'https://agent.example/profile\nInjected: x', 'https://agent.example/a"b',
    'https://agent.example/a\\b', 'https://agent.example/bad%escape',
    'https://agent.example/a b', 'https://agent.example/é',
])
def test_catalog_rejects_unsafe_platform_profile_url(url):
    with pytest.raises(ValueError, match='Platform profile'):
        asyncio.run(catalog.search_catalog('example.com', 'shoes', platform_profile_url=url,
            client_id='https://agent.example', pairwise_user_id='user', signer=None))
