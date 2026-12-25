import asyncio
import base64
import gc
import hashlib
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from referencing import Registry, Resource

import poppy_agent.catalog as catalog_module
from poppy_agent import catalog, session
from poppy_agent.conversation import ProtocolError, Signer


def _catalog_fixture(*, shopify_business=True, shopify_platform=True, endpoint='https://example.com/mcp',
                     business_version=None, supported_versions=None):
    version = business_version or catalog.VERSION
    capability = {'version': catalog.VERSION, 'spec': catalog.SPEC, 'schema': catalog.SCHEMA}
    extension = {'version': catalog.VERSION, 'spec': catalog.EXTENSION_SPEC, 'schema': catalog.EXTENSION_SCHEMA,
                 'extends': [catalog.CAPABILITY]}
    business_caps = {catalog.CAPABILITY: [capability]}
    if shopify_business:
        business_caps[catalog.EXTENSION] = [extension]
    platform_caps = {catalog.CAPABILITY: [capability]}
    if shopify_platform:
        platform_caps[catalog.EXTENSION] = [extension]
    service = {'version': catalog.VERSION, 'transport': 'mcp', 'schema': catalog.SERVICE_SCHEMA}
    business_ucp = {'version': version, 'capabilities': business_caps,
                    'services': {'dev.ucp.shopping': [dict(service, endpoint=endpoint)]}}
    if supported_versions is not None:
        business_ucp['supported_versions'] = supported_versions
    business = {'ucp': business_ucp}
    platform = {'ucp': {'version': catalog.VERSION, 'capabilities': platform_caps, 'services': {'dev.ucp.shopping': [service]}}}
    ucp_id = f'https://ucp.dev/{catalog.VERSION}/schemas/ucp.json'
    basic = {'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': ucp_id,
             '$defs': {'business_schema': {}, 'platform_schema': {}}}
    base_schema = {'$schema': basic['$schema'], '$id': catalog.SCHEMA,
                   '$defs': {'search_request': {'type': 'object', 'required': ['query']},
                             'search_response': {'type': 'object', 'required': ['ucp', 'products']}}}
    extension_schema = {'$schema': basic['$schema'], '$id': catalog.EXTENSION_SCHEMA,
                        '$defs': {'dev.ucp.shopping.catalog.search': {'$defs': {
                            'search_request': {'type': 'object', 'required': ['query']},
                            'search_response': {'type': 'object', 'required': ['ucp', 'products']}}}}}
    registry = (Registry()
                .with_resource(ucp_id, Resource.from_contents(basic))
                .with_resource(catalog.SCHEMA, Resource.from_contents(base_schema))
                .with_resource(catalog.EXTENSION_SCHEMA, Resource.from_contents(extension_schema)))
    return business, platform, registry


@pytest.mark.parametrize(('version', 'coverage_doc', 'tasks_response', 'mcp_session_ended', 'expect_ok'), [
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}, (200, {'excluded_tasks': [{'task': 'pricing'}]}), False, False),
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}, (500, {'error': 'boom'}), False, False),
    ('0.4', {'excluded_tasks': {'url': 'https://example.com/excluded'}}, None, False, False),
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}, (200, {'excluded_tasks': []}), False, True),
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}, (200, {'excluded_tasks': []}), True, False),
])
def test_catalog_task_coverage_gate(version, coverage_doc, tasks_response, mcp_session_ended, expect_ok, monkeypatch):
    import poppy_agent
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    business, platform, registry = _catalog_fixture()
    mcp_calls = []
    seen_sids = []

    def handle(req):
        if req.url.path == '/.well-known/poppy.json':
            doc = {'protocol_version': version, 'organization': {'name': 'Example', 'domain': 'example.com'},
                   'web': {}, 'extensions': {'ucp': [{'version': '1'}]}, **coverage_doc}
            return httpx.Response(200, json=doc)
        if req.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        if req.url.host == 'example.com' and req.url.path == '/.well-known/ucp':
            return httpx.Response(200, json=business)
        if req.url.host == 'agent.example':
            return httpx.Response(200, json=platform)
        payload = req.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))['sid']
        seen_sids.append((req.method, req.url.path, sid, req.headers.get('poppy-extensions')))
        if req.url.path == '/tasks':
            status, body = tasks_response
            return httpx.Response(status, json=body)
        if req.method == 'DELETE':
            return httpx.Response(204)
        msg = json.loads(req.content)
        mcp_calls.append(msg['method'])
        if msg['method'] == 'initialize':
            return httpx.Response(200, headers={'Mcp-Session-Id': 'sess'}, json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': '2025-11-25'}})
        if msg['method'] == 'notifications/initialized':
            return httpx.Response(202)
        if mcp_session_ended:
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'error': {'code': -32000, 'data': {'code': 'session_ended'}}})
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {
            'ucp': {'version': catalog.VERSION, 'capabilities': {
                catalog.CAPABILITY: [{'version': catalog.VERSION}],
                catalog.EXTENSION: [{'version': catalog.VERSION}],
            }},
            'products': [{'id': 'shoe'}]}}})

    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def resolve(host): return ['93.184.216.34']
    async def schemas(client, roots): return registry, {}
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(catalog, '_cached_schema_registry', schemas)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    kwargs = {'platform_profile_url': 'https://agent.example/.well-known/ucp', 'client_id': 'https://agent.example',
              'pairwise_user_id': 'user', 'signer': signer}
    if expect_ok:
        result = asyncio.run(catalog.search_catalog('example.com', 'shoes', **kwargs))
        assert result['products'][0]['id'] == 'shoe'
        assert seen_sids[0][:2] == ('GET', '/tasks')
        assert len({item[2] for item in seen_sids}) == 1
        assert all(item[3] == '"ucp";v="1"' for item in seen_sids)
    else:
        with pytest.raises(ProtocolError) as error:
            asyncio.run(catalog.search_catalog('example.com', 'shoes', **kwargs))
        if mcp_session_ended:
            assert error.value.code == 'session_ended'
            assert mcp_calls.count('tools/call') == 1
        else:
            assert mcp_calls == []


@pytest.mark.parametrize('version', ['0.4', '1.0', '1.0-rsa'])
@pytest.mark.parametrize('mode', ['combined_ask', 'sse', 'sse_cr_fragmented', 'sse_large', 'prior_rate', 'invalid_init', 'init_cancelled', 'cleanup_failure', 'cleanup_rate_limit', 'http_error', 'rpc_error', 'session_ended', 'session_ended_flat', 'session_ended_rpc_200', 'invalid_session_rpc_200', 'rate_limit', 'rate_limit_date', 'rate_limit_invalid'])
def test_sdk_discovery_authorization_and_mcp_stream(mode, version, monkeypatch, rsa_identity_key):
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
    key = rsa_identity_key if version == '1.0-rsa' else ec.generate_private_key(ec.SECP256R1())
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
            assert message['params']['protocolVersion'] == '2025-11-25'
            return httpx.Response(200, headers={'Mcp-Session-Id': 'session'}, json={'jsonrpc': '2.0', 'id': message['id'], 'result': {'protocolVersion': '2025-03-26'}})
        if message['method'] == 'notifications/initialized':
            assert req.headers['mcp-protocol-version'] == '2025-03-26'
            return httpx.Response(200, json={})
        searches.append(req)
        if mode in ('session_ended', 'session_ended_flat') and len(searches) == 1:
            error = 'session_ended' if mode == 'session_ended_flat' else {'data': {'code': 'session_ended'}}
            return httpx.Response(400, json={'error': error})
        if mode == 'session_ended_rpc_200' and len(searches) == 1:
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': message['id'], 'error': {'code': -32000, 'data': {'code': 'session_ended'}}})
        if mode == 'invalid_session_rpc_200':
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': message['id'], 'error': {'code': -32000, 'data': {'code': 'invalid_session'}}})
        if mode == 'http_error':
            return httpx.Response(401, json={'error': 'identity_required'})
        if mode == 'rpc_error':
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': message['id'], 'error': {'code': -32603}})
        result = {'jsonrpc': '2.0', 'id': message['id'], 'result': {'structuredContent': {'ucp': {'version': catalog.VERSION, 'capabilities': {catalog.CAPABILITY: [{'version': catalog.VERSION}], catalog.EXTENSION: [{'version': catalog.VERSION}]}}, 'products': [{'id': 'shoe'}]}}}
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
    async def schemas(client, roots): return registry, {}
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(catalog, '_cached_schema_registry', schemas)
    kwargs = {'platform_profile_url': 'https://agent.example:443/profiles/agent%20one.json?version=1&mode=public', 'client_id': 'https://agent.example',
              'pairwise_user_id': 'pairwise', 'signer': Signer(key, 'key-1')}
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
                assert error.value.retry_after > 0
        elif mode in ('combined_ask', 'sse', 'sse_cr_fragmented', 'sse_large', 'session_ended', 'session_ended_flat', 'session_ended_rpc_200'):
            result = await catalog.search_catalog('example.com', 'shoes', **kwargs)
            assert result['products'][0]['id'] == 'shoe'
        elif mode == 'cleanup_rate_limit':
            from poppy_agent.conversation import RetryLater
            with pytest.raises(RetryLater) as error:
                await catalog.search_catalog('example.com', 'shoes', **kwargs)
            assert error.value.retry_after > 0
        else:
            with pytest.raises(asyncio.CancelledError if mode == 'init_cancelled' else ProtocolError) as error:
                await catalog.search_catalog('example.com', 'shoes', **kwargs)
            if mode == 'invalid_session_rpc_200':
                assert error.value.code == 'invalid_session'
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
        assert poppy_agent._rate_limited('https://partner.example') > 0
        assert len(requests) == 1
        return
    assert len(cleanup) == 1
    if mode in ('invalid_init', 'init_cancelled'):
        assert len(requests) == 1
        return
    assert len(requests) == (4 if mode in ('session_ended', 'session_ended_flat', 'session_ended_rpc_200') else 3)
    if mode in ('session_ended', 'session_ended_flat', 'session_ended_rpc_200'):
        first = json.loads(base64.urlsafe_b64decode(searches[0].headers['poppy-session'].split('.')[1] + '=='))
        second = json.loads(base64.urlsafe_b64decode(searches[1].headers['poppy-session'].split('.')[1] + '=='))
        assert first['sid'] != second['sid']
        assert json.loads(searches[0].content)['id'] != json.loads(searches[1].content)['id']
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
    monkeypatch.setattr(catalog, '_registry_cache', {})
    monkeypatch.setattr(catalog, '_registry_pending', {})
    calls = []
    async def load(client, roots):
        calls.append((client, roots))
        await asyncio.sleep(0)
        return object(), {}
    monkeypatch.setattr(catalog, '_schema_registry', load)
    async def run():
        results = await asyncio.gather(*(catalog._cached_schema_registry(object(), [catalog.SCHEMA, catalog.EXTENSION_SCHEMA]) for _ in range(20)))
        assert all(value is results[0] for value in results)
    asyncio.run(run())
    assert len(calls) == 1


def test_schema_load_is_shared_across_event_loops(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(catalog, '_registry_cache', {})
    monkeypatch.setattr(catalog, '_registry_pending', {})
    calls = []
    barrier = threading.Barrier(2)
    async def load(client, roots):
        calls.append((client, roots))
        await asyncio.sleep(0.05)
        return object(), {}
    monkeypatch.setattr(catalog, '_schema_registry', load)
    def worker():
        barrier.wait()
        return asyncio.run(catalog._cached_schema_registry(object(), [catalog.SCHEMA, catalog.EXTENSION_SCHEMA]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: worker(), range(2)))
    assert len(calls) == 1
    assert results[0] is results[1]


def test_poppy_04_rejects_rsa_identity(monkeypatch, rsa_identity_key):
    async def discover(_):
        return SimpleNamespace(protocol_version='0.4')
    monkeypatch.setattr(session, 'discover_async', discover)
    signer = Signer(rsa_identity_key, 'rsa-key')
    with pytest.raises(ValueError, match='requires a P-256'):
        asyncio.run(catalog.search_catalog('example.com', 'shoes',
            platform_profile_url='https://agent.example/.well-known/ucp', client_id='https://agent.example',
            pairwise_user_id='user', signer=signer))


@pytest.mark.parametrize('endpoint', [
    'https://example.com/foo/../mcp',
    'https://example.com/foo/%2e%2e/mcp',
    'https://example.com/foo/%252e%252e/mcp',
])
def test_invalid_catalog_endpoint_is_rejected_before_any_mcp_call(monkeypatch, endpoint):
    business, platform, _ = _catalog_fixture(endpoint=endpoint)
    company = SimpleNamespace(
        protocol_version='1.0', identifier='https://example.com',
        source_url='https://example.com/.well-known/poppy.json',
        organization={'domain': 'example.com'},
        document={'extensions': {'ucp': [{'version': '1'}]}, 'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]},
    )
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=platform)
    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async def discover(_): return company
    async def profile(*_): return business
    async def fetch(*_): return platform, 'https://agent.example/.well-known/ucp'
    monkeypatch.setattr(session, 'discover_async', discover)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_ucp_profile', profile)
    monkeypatch.setattr(catalog, '_fetch', fetch)
    monkeypatch.setattr(catalog, '_safe_client', client)
    with pytest.raises(ProtocolError, match='Invalid catalog endpoint'):
        asyncio.run(catalog.search_catalog('example.com', 'shoes', platform_profile_url='https://agent.example/.well-known/ucp',
            client_id='https://agent.example', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')))
    assert calls == []


@pytest.mark.parametrize('listed_url', [
    'https://example.com:443/mcp',
    'https://example.com/%6dcp/',
    'https://example.com/mcp?variant=1',
    'https://example.com/foo/../mcp',
    'https://example.com/foo/%2e%2e/mcp',
    'https://example.com/foo/%252e%252e/mcp',
])
@pytest.mark.parametrize('server_version', ['2025-11-25', '2025-06-18', '2025-03-26'])
def test_poppy_listed_mcp_endpoint_negotiates_modern_mcp(monkeypatch, listed_url, server_version):

    import poppy_agent
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    business, platform, registry = _catalog_fixture(endpoint='https://example.com/mcp')
    company = SimpleNamespace(
        protocol_version='1.0', identifier='https://example.com',
        source_url='https://example.com/.well-known/poppy.json',
        organization={'domain': 'example.com'},
        document={'extensions': {'ucp': [{'version': '1'}]}, 'apis': [{'type': 'mcp', 'url': listed_url}]},
    )
    seen = []
    def handler(request):
        seen.append(request)
        if request.method == 'DELETE':
            return httpx.Response(204)
        msg = json.loads(request.content)
        if msg['method'] == 'initialize':
            assert msg['params']['protocolVersion'] == '2025-11-25'
            return httpx.Response(200, headers={'Mcp-Session-Id': 'sess'},
                                  json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': server_version}})
        if msg['method'] == 'notifications/initialized':
            assert request.headers['mcp-protocol-version'] == server_version
            return httpx.Response(202)
        assert request.headers['mcp-protocol-version'] == server_version
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {
            'ucp': {'version': catalog.VERSION, 'capabilities': {
                catalog.CAPABILITY: [{'version': catalog.VERSION}],
                catalog.EXTENSION: [{'version': catalog.VERSION}],
            }},
            'products': [{'id': 'shoe'}]}}})
    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async def discover(_): return company
    async def profile(*_): return business
    async def fetch(*_): return platform, 'https://agent.example/.well-known/ucp'
    async def schemas(*_): return registry, {}
    async def safe(*_): pass
    monkeypatch.setattr(session, 'discover_async', discover)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_ucp_profile', profile)
    monkeypatch.setattr(catalog, '_fetch', fetch)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(catalog, '_cached_schema_registry', schemas)
    monkeypatch.setattr(catalog, '_assert_safe_url', safe)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    kwargs = {'platform_profile_url': 'https://agent.example/.well-known/ucp',
              'client_id': 'https://agent.example', 'pairwise_user_id': 'user', 'signer': signer}
    if server_version == '2025-03-26':
        with pytest.raises(ProtocolError, match='2025-06-18') as error:
            asyncio.run(catalog.search_catalog('example.com', 'shoes', **kwargs))
        assert error.value.code == 'unsupported_mcp_version'
        assert [r.method for r in seen] == ['POST', 'DELETE']
    else:
        result = asyncio.run(catalog.search_catalog('example.com', 'shoes', **kwargs))
        assert result['products'][0]['id'] == 'shoe'
        delete_reqs = [r for r in seen if r.method == 'DELETE']
        assert len(delete_reqs) == 1 and delete_reqs[0].headers['mcp-protocol-version'] == server_version


@pytest.mark.parametrize('shopify_platform', [False, True])
@pytest.mark.parametrize('response_includes_ext', [False, True])
def test_standard_ucp_catalog_search_without_shopify_extension(monkeypatch, shopify_platform, response_includes_ext):
    import poppy_agent
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    business, platform, registry = _catalog_fixture(shopify_business=False, shopify_platform=shopify_platform)
    loaded_roots = []

    def handle(req):
        if req.url.path == '/.well-known/poppy.json':
            return httpx.Response(200, json={'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
                                             'web': {}, 'extensions': {'ucp': [{'version': '1'}]}})
        if req.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        if req.url.host == 'example.com' and req.url.path == '/.well-known/ucp':
            return httpx.Response(200, json=business)
        if req.url.host == 'agent.example':
            return httpx.Response(200, json=platform)
        if req.method == 'DELETE':
            return httpx.Response(204)
        msg = json.loads(req.content)
        if msg['method'] == 'initialize':
            return httpx.Response(200, headers={'Mcp-Session-Id': 'sess'}, json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': '2025-11-25'}})
        if msg['method'] == 'notifications/initialized':
            return httpx.Response(202)
        caps = {catalog.CAPABILITY: [{'version': catalog.VERSION}]}
        if response_includes_ext:
            caps[catalog.EXTENSION] = [{'version': catalog.VERSION}]
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {
            'ucp': {'version': catalog.VERSION, 'capabilities': caps},
            'products': [{'id': 'tea'}]}}})

    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def resolve(host): return ['93.184.216.34']
    async def schemas(client, roots):
        loaded_roots.append(list(roots))
        return registry, {}
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(catalog, '_cached_schema_registry', schemas)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    kwargs = {'platform_profile_url': 'https://agent.example/.well-known/ucp',
              'client_id': 'https://agent.example', 'pairwise_user_id': 'user', 'signer': signer}
    if response_includes_ext:
        with pytest.raises(ProtocolError, match='not negotiated'):
            asyncio.run(catalog.search_catalog('example.com', 'tea', **kwargs))
    else:
        result = asyncio.run(catalog.search_catalog('example.com', 'tea', **kwargs))
        assert result['products'][0]['id'] == 'tea'
    assert loaded_roots == [[catalog.SCHEMA]]


@pytest.mark.parametrize('mode', ['same_host', 'cross_host', 'traversal', 'nested_versions', 'wrong_version'])
def test_catalog_ucp_supported_versions_lookup(monkeypatch, mode):
    import poppy_agent
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    leaf_business, platform, registry = _catalog_fixture(shopify_business=False, shopify_platform=False)
    if mode == 'nested_versions':
        leaf_business['ucp']['supported_versions'] = {'2026-04-08': 'https://example.com/.well-known/ucp/2026-04-08'}
    elif mode == 'wrong_version':
        leaf_business['ucp']['version'] = '2026-04-08'
    version_url = {
        'same_host': 'https://example.com/.well-known/ucp/2026-08-25',
        'cross_host': 'https://evil.example/.well-known/ucp/2026-08-25',
        'traversal': 'https://example.com/.well-known/../ucp/2026-08-25',
        'nested_versions': 'https://example.com/.well-known/ucp/2026-08-25',
        'wrong_version': 'https://example.com/.well-known/ucp/2026-08-25',
    }[mode]
    root_business = {'ucp': {'version': '2026-10-01', 'supported_versions': {catalog.VERSION: version_url}}}
    fetched_hosts = []

    def handle(req):
        fetched_hosts.append((req.url.host, req.url.path))
        if req.url.path == '/.well-known/poppy.json':
            return httpx.Response(200, json={'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
                                             'web': {}, 'extensions': {'ucp': [{'version': '1'}]}})
        if req.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        if req.url.host == 'example.com' and req.url.path == '/.well-known/ucp':
            return httpx.Response(200, json=root_business)
        if req.url.host == 'example.com' and req.url.path == '/.well-known/ucp/2026-08-25':
            return httpx.Response(200, json=leaf_business)
        if req.url.host == 'agent.example':
            return httpx.Response(200, json=platform)
        if req.method == 'DELETE':
            return httpx.Response(204)
        msg = json.loads(req.content)
        if msg['method'] == 'initialize':
            return httpx.Response(200, headers={'Mcp-Session-Id': 'sess'}, json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': '2025-11-25'}})
        if msg['method'] == 'notifications/initialized':
            return httpx.Response(202)
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {
            'ucp': {'version': catalog.VERSION, 'capabilities': {catalog.CAPABILITY: [{'version': catalog.VERSION}]}},
            'products': [{'id': 'tea'}]}}})

    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def resolve(host): return ['93.184.216.34']
    async def schemas(client, roots): return registry, {}
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(catalog, '_cached_schema_registry', schemas)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    kwargs = {'platform_profile_url': 'https://agent.example/.well-known/ucp',
              'client_id': 'https://agent.example', 'pairwise_user_id': 'user', 'signer': signer}
    if mode == 'same_host':
        result = asyncio.run(catalog.search_catalog('example.com', 'tea', **kwargs))
        assert result['products'][0]['id'] == 'tea'
        assert ('example.com', '/.well-known/ucp/2026-08-25') in fetched_hosts
    else:
        with pytest.raises(ProtocolError):
            asyncio.run(catalog.search_catalog('example.com', 'tea', **kwargs))
        assert not any(host == 'evil.example' for host, _ in fetched_hosts)


@pytest.mark.parametrize(('listed_url', 'endpoint', 'expected'), [
    ('https://example.com:443/mcp', 'https://example.com/mcp', True),
    ('https://example.com/%6dcp/', 'https://example.com/mcp', True),
    ('https://example.com/mcp?variant=1', 'https://example.com/mcp', True),
    ('https://example.com/mcp%3Ffoo', 'https://example.com/mcp', True),
    ('https://example.com/mcp%23bar', 'https://example.com/mcp', True),
    ('https://example.com/foo/../mcp', 'https://example.com/mcp', True),
    ('https://example.com/foo/%2e%2e/mcp', 'https://example.com/mcp', True),
    ('https://example.com/foo/%252e%252e/mcp', 'https://example.com/mcp', True),
    ('https://example.com/café', 'https://example.com/caf%C3%A9', True),
    ('https://bücher.example/mcp', 'https://xn--bcher-kva.example/mcp', True),
    ('https://example.com/other%20tool', 'https://example.com/mcp', False),
    ('https://example.com/other%3Ftool', 'https://example.com/mcp', False),
    ('https://example.com/other%23tool', 'https://example.com/mcp', False),
])
def test_is_listed_mcp_endpoint_classification(listed_url, endpoint, expected):
    company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': listed_url}]})
    assert catalog._is_listed_mcp_endpoint(endpoint, company) is expected


def test_initialize_session_ended_cleans_up_first_session_and_rotates_id(monkeypatch):
    import poppy_agent
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    business, platform, registry = _catalog_fixture(shopify_business=False, shopify_platform=False)
    init_calls = []
    deletes = []
    rpc_ids = []

    def handle(req):
        if req.url.path == '/.well-known/poppy.json':
            return httpx.Response(200, json={'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
                                             'web': {}, 'extensions': {'ucp': [{'version': '1'}]}})
        if req.url.path.endswith('oauth-protected-resource'):
            return httpx.Response(404)
        if req.url.host == 'example.com' and req.url.path == '/.well-known/ucp':
            return httpx.Response(200, json=business)
        if req.url.host == 'agent.example':
            return httpx.Response(200, json=platform)
        payload = req.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))['sid']
        if req.method == 'DELETE':
            deletes.append((req.headers['mcp-session-id'], sid))
            return httpx.Response(204)
        msg = json.loads(req.content)
        if 'id' in msg:
            rpc_ids.append(msg['id'])
        if msg['method'] == 'initialize':
            assert 'mcp-session-id' not in req.headers
            init_calls.append(sid)
            if len(init_calls) == 1:
                return httpx.Response(200, headers={'Mcp-Session-Id': 'sess-1'},
                                      json={'jsonrpc': '2.0', 'id': msg['id'], 'error': {'code': -32000, 'data': {'code': 'session_ended'}}})
            return httpx.Response(200, headers={'Mcp-Session-Id': 'sess-2'},
                                  json={'jsonrpc': '2.0', 'id': msg['id'], 'result': {'protocolVersion': '2025-11-25'}})
        if msg['method'] == 'notifications/initialized':
            assert req.headers['mcp-session-id'] == 'sess-2'
            return httpx.Response(202)
        assert req.headers['mcp-session-id'] == 'sess-2'
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': msg['id'], 'result': {'structuredContent': {
            'ucp': {'version': catalog.VERSION, 'capabilities': {catalog.CAPABILITY: [{'version': catalog.VERSION}]}},
            'products': [{'id': 'tea'}]}}})

    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def resolve(host): return ['93.184.216.34']
    async def schemas(client, roots): return registry, {}
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(catalog, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(catalog, '_cached_schema_registry', schemas)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    result = asyncio.run(catalog.search_catalog(
        'example.com', 'tea', platform_profile_url='https://agent.example/.well-known/ucp',
        client_id='https://agent.example', pairwise_user_id='user', signer=signer))
    assert result['products'][0]['id'] == 'tea'
    assert len(init_calls) == 2 and init_calls[0] != init_calls[1]
    assert len(rpc_ids) == 3 and len(set(rpc_ids)) == 3
    assert deletes == [('sess-1', init_calls[0]), ('sess-2', init_calls[1])]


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


def test_cached_schema_registry_cancelled_waiter_emits_no_unretrieved_exception(monkeypatch):
    """A cancelled waiter on _cached_schema_registry never triggers 'Future exception was never retrieved'."""
    owner_started = asyncio.Event()
    release_owner = asyncio.Event()
    unhandled: list[dict[str, Any]] = []

    async def failing_schema_registry(_client, _key):
        owner_started.set()
        await release_owner.wait()
        raise RuntimeError("upstream schema load failed")

    monkeypatch.setattr(catalog_module, "_schema_registry", failing_schema_registry)
    monkeypatch.setattr(catalog_module, "_registry_cache", {})
    monkeypatch.setattr(catalog_module, "_registry_pending", {})

    async def exercise():
        loop = asyncio.get_running_loop()
        prev_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))
        try:
            owner_task = asyncio.create_task(catalog_module._cached_schema_registry(object(), ("https://schema.example/a.json",)))
            await owner_started.wait()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    catalog_module._cached_schema_registry(object(), ("https://schema.example/a.json",)),
                    timeout=0.02,
                )
            release_owner.set()
            with pytest.raises(RuntimeError, match="upstream schema load failed"):
                await owner_task
            gc.collect()
            await asyncio.sleep(0)
        finally:
            loop.set_exception_handler(prev_handler)

    asyncio.run(exercise())
    assert unhandled == [], f"Unexpected unhandled loop exceptions: {unhandled}"


def test_catalog_schema_registry_resolution_cycles_and_bounds(monkeypatch):
    """_schema_registry follows allowed relative/absolute $refs, stops on cycles, and rejects bad hosts/ids/counts."""
    ver = catalog_module.VERSION
    root_url = f"https://ucp.dev/{ver}/schemas/shopping/catalog_search.json"
    nested_url = f"https://ucp.dev/{ver}/schemas/common/item.json"
    shopify_url = f"https://shopify.dev/ucp/schemas/{ver}/shopify_catalog.json"

    schema_draft = "https://json-schema.org/draft/2020-12/schema"
    docs = {
        root_url: {
            "$schema": schema_draft,
            "$id": root_url,
            "type": "object",
            "properties": {"item": {"$ref": "../common/item.json#/$defs/item"}},
        },
        nested_url: {
            "$schema": schema_draft,
            "$id": nested_url,
            "$defs": {"item": {"$ref": shopify_url}, "self": {"$ref": root_url}},
        },
        shopify_url: {
            "$schema": schema_draft,
            "$id": shopify_url,
            "type": "object",
        },
    }

    async def fake_fetch(_client, url, _auth):
        if url in docs:
            return docs[url], url
        raise AssertionError(f"Unexpected fetch {url}")

    monkeypatch.setattr(catalog_module, "_fetch", fake_fetch)

    registry, seen = asyncio.run(catalog_module._schema_registry(None, [root_url]))
    assert set(seen) == {root_url, nested_url, shopify_url}
    assert registry.get(root_url) is not None

    # Rejects disallowed host, query string, wrong version, and $id mismatch.
    for bad_root in (
        "https://evil.example/schemas/a.json",
        f"https://ucp.dev/{ver}/schemas/a.json?x=1",
        "https://ucp.dev/1999-01-01/schemas/a.json",
    ):
        with pytest.raises(ProtocolError, match="Unsupported catalog schema reference"):
            asyncio.run(catalog_module._schema_registry(None, [bad_root]))

    bad_id_url = f"https://ucp.dev/{ver}/schemas/bad_id.json"
    docs[bad_id_url] = {"$schema": schema_draft, "$id": "https://ucp.dev/other.json"}
    with pytest.raises(ProtocolError, match="Unexpected catalog schema identity"):
        asyncio.run(catalog_module._schema_registry(None, [bad_id_url]))

    # Rejects >100 schemas in one registry graph.
    chain_docs = {}
    for i in range(102):
        u = f"https://ucp.dev/{ver}/schemas/chain/{i}.json"
        nxt = f"https://ucp.dev/{ver}/schemas/chain/{i + 1}.json"
        chain_docs[u] = {"$schema": schema_draft, "$id": u, "properties": {"n": {"$ref": nxt}}}

    async def chain_fetch(_client, url, _auth):
        return chain_docs[url], url

    monkeypatch.setattr(catalog_module, "_fetch", chain_fetch)
    with pytest.raises(ProtocolError, match="Unsupported catalog schema reference"):
        asyncio.run(catalog_module._schema_registry(None, [f"https://ucp.dev/{ver}/schemas/chain/0.json"]))


def test_catalog_mcp_call_refreshes_expiring_delegation(monkeypatch, p256_key):
    signer = Signer(p256_key, "k")
    old_dlg = signer.delegate("https://agent.example/c")
    old_dlg.expires = 0  # Force expired delegation
    company = SimpleNamespace(identifier="https://example.com", document={})
    sess = SimpleNamespace(signer=signer, delegation=old_dlg)
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "DELETE":
            return httpx.Response(204)
        body = json.loads(req.content)
        method = body.get("method")
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"structuredContent": {"ok": True}}})
    monkeypatch.setattr(catalog_module, "_rate_limited", lambda *_: 0)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await catalog_module._mcp_call(
                client, url="https://example.com/mcp", poppy_version="1.0", delegation=old_dlg,
                client_id="https://agent.example/c", company=company, sid="sid-1", user_id="u",
                platform_profile_url="https://p.example/ucp.json", tool="search_catalog", arguments={},
                validate=lambda _v: None, session=sess,
            )
    assert asyncio.run(run()) == {"ok": True}
    assert sess.delegation is not old_dlg and sess.delegation.expires > 0


def test_ucp_schema_registry_ttl_refresh_and_malformed_extends(monkeypatch):
    monkeypatch.setattr(catalog_module, "_registry_cache", {})
    monkeypatch.setattr(catalog_module, "_registry_pending", {})
    loads = 0

    async def fake_load(_client, _roots):
        nonlocal loads
        loads += 1
        return (f"reg-{loads}", {})

    monkeypatch.setattr(catalog_module, "_schema_registry", fake_load)

    async def run_cache():
        r1 = await catalog_module._cached_schema_registry(object(), [catalog_module.SCHEMA])
        assert r1 == ("reg-1", {})
        assert not catalog_module._registry_pending
        catalog_module._registry_cache[(catalog_module.SCHEMA,)] = (0.0, r1)
        r2 = await catalog_module._cached_schema_registry(object(), [catalog_module.SCHEMA])
        assert r2 == ("reg-2", {})
        assert not catalog_module._registry_pending

    asyncio.run(run_cache())
    assert loads == 2

    for bad_extends in (None, 1, catalog_module.CAPABILITY):
        profile = {"ucp": {"capabilities": {catalog_module.EXTENSION: [{
            "version": catalog_module.VERSION,
            "spec": catalog_module.EXTENSION_SPEC,
            "schema": "https://shopify.dev/ucp/schemas/2026-08-25/shopify_catalog.json",
            "extends": bad_extends,
        }]}}}
        with pytest.raises(ProtocolError, match="Shopify catalog extension"):
            catalog_module._require_ucp_capability(
                profile, catalog_module.EXTENSION, version=catalog_module.VERSION,
                spec=catalog_module.EXTENSION_SPEC,
                schema="https://shopify.dev/ucp/schemas/2026-08-25/shopify_catalog.json",
                business=True, extension=True, extends=catalog_module.CAPABILITY,
                error_message="Shopify catalog extension is not supported",
            )
