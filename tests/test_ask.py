import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from referencing import Registry, Resource

from poppy_agent import ask, catalog, session
from poppy_agent.conversation import ProtocolError, Signer


@pytest.mark.parametrize('abbreviated', [False, True])
def test_ask_real_transport_and_bound_followup(monkeypatch, abbreviated):
    import base64
    cap = {'version': ask.VERSION, 'spec': ask.SPEC, 'schema': ask.SCHEMA}
    service = {'version': ask.VERSION, 'transport': 'mcp', 'schema': ask.SERVICE_SCHEMA}
    profile = {'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [cap]},
                       'services': {'dev.ucp.common': [dict(service, endpoint='https://partner.example/mcp')]}}}
    platform = {'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [cap]},
                        'services': {'dev.ucp.common': [service]}}}
    if abbreviated:
        profile['ucp']['capabilities'][ask.CAPABILITY] = [dict(version=ask.VERSION, schema=ask.SCHEMA)]
        del profile['ucp']['services']['dev.ucp.common'][0]['schema']
    company = SimpleNamespace(protocol_version='1.0', identifier='https://example.com', source_url='https://example.com/.well-known/poppy.json',
        organization={'domain': 'example.com'}, document={'extensions': {'ucp': [{'version': '1'}]},
        'tasks': {'endpoint': 'https://example.com/tasks'},
        'agent': {'protocols': [{'type': 'ucp', 'endpoint': 'https://example.com/.well-known/ucp'}]}})
    requests = []
    seen_headers = []
    def handle(req):
        assert 'authorization' not in req.headers
        payload = req.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))['sid']
        seen_headers.append((req.method, req.url.path, sid, req.headers.get('poppy-extensions')))
        if req.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': []})
        if req.method == 'DELETE':
            return httpx.Response(204)
        msg = json.loads(req.content)
        if msg['method'] == 'initialize':
            return httpx.Response(200, headers={'Mcp-Session-Id': 'session'}, json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': '2025-03-26'}})
        if msg['method'] == 'notifications/initialized':
            return httpx.Response(202)
        requests.append((req, msg))
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {
            'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [{'version': ask.VERSION}]}},
            'answer': {'plain': 'Returns accepted.'}, 'conversation': {'id': 'merchant-id'},
            'messages': [], 'links': []}}})
    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def discover(_): return company
    async def business(*_): return profile
    async def fetch(*_): return platform, 'https://agent.example/profile'
    async def safe(*_): pass
    ucp_id = f'https://ucp.dev/{ask.VERSION}/schemas/ucp.json'
    def resource(id, defs): return Resource.from_contents({'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': id, '$defs': defs})
    registry = Registry().with_resource(ucp_id, resource(ucp_id, {'business_schema': {}, 'platform_schema': {}})).with_resource(ask.SCHEMA, resource(ask.SCHEMA, {'ask_request': {}, 'ask_response': {}}))
    async def schemas(*_): return registry, {}
    monkeypatch.setattr(session, 'discover_async', discover)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(session, '_assert_safe_url', safe)
    monkeypatch.setattr(session, '_rate_limited', lambda *_: 0)
    monkeypatch.setattr(ask, '_safe_client', client)
    monkeypatch.setattr(ask, '_ucp_profile', business)
    monkeypatch.setattr(ask, '_fetch', fetch)
    monkeypatch.setattr(ask, '_cached_schema_registry', schemas)
    monkeypatch.setattr(ask, '_assert_safe_url', safe)
    monkeypatch.setattr(catalog, '_assert_safe_url', safe)
    monkeypatch.setattr(catalog, '_rate_limited', lambda *_: 0)
    monkeypatch.setattr(catalog, '_authorize_url', lambda *_: safe())
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    kwargs = {'platform_profile_url': 'https://agent.example/profile', 'client_id': 'https://agent.example/client',
              'pairwise_user_id': 'user', 'signer': signer, 'authorize_destination': lambda _: True}
    async def run():
        first = await ask.ask_business('example.com', 'What is your return policy?', **kwargs)
        assert first.answer == 'Returns accepted.' and first.continuation
        second = await ask.ask_business('example.com', 'And sale items?', continuation=first.continuation, **kwargs)
        assert second.answer == first.answer
        with pytest.raises(ValueError):
            await ask.ask_business('example.com', 'And sale items?', continuation=first.continuation, **kwargs)
        with pytest.raises(ValueError):
            await ask.ask_business('example.com', 'Question?', continuation=second.continuation, **{**kwargs, 'pairwise_user_id': 'other'})
        with pytest.raises(ValueError):
            await ask.ask_business('example.com', 'Question?', continuation={'id': 'invented'}, **kwargs)
    asyncio.run(run())
    assert len(requests) == 2
    initial = requests[0][1]['params']['arguments']
    followup = requests[1][1]['params']['arguments']
    assert 'conversation' not in initial['ask']
    assert followup['ask']['conversation'] == {'id': 'merchant-id'}
    assert initial['meta']['idempotency-key'] != followup['meta']['idempotency-key']
    by_sid = {}
    for method, path, sid, ext in seen_headers:
        assert ext == '"ucp";v="1"'
        by_sid.setdefault(sid, []).append((method, path))
    completed = [paths for paths in by_sid.values() if len(paths) > 1]
    assert len(completed) == 2
    for paths in completed:
        assert paths == [('GET', '/tasks'), ('POST', '/mcp'), ('POST', '/mcp'), ('POST', '/mcp'), ('DELETE', '/mcp')]


def test_active_rejects_unnegotiated():
    bad = {'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [None]}}}
    with pytest.raises(ProtocolError):
        ask._active(bad, {}, {})


def test_schema_fetches_coalesce_and_cache_by_root(monkeypatch):
    monkeypatch.setattr(catalog, '_registry_cache', {})
    monkeypatch.setattr(catalog, '_registry_pending', {})
    calls = []
    async def load(client, roots):
        calls.append(roots)
        await asyncio.sleep(0.01)
        return object(), {}
    monkeypatch.setattr(catalog, '_schema_registry', load)
    async def run():
        results = await asyncio.gather(*(catalog._cached_schema_registry(object(), [ask.SCHEMA]) for _ in range(10)))
        assert all(result is results[0] for result in results)
        assert await catalog._cached_schema_registry(object(), [ask.SCHEMA]) is results[0]
        await catalog._cached_schema_registry(object(), [catalog.SCHEMA])
    asyncio.run(run())
    assert len(calls) == 2


@pytest.mark.parametrize('server_version', ['2025-11-25', '2025-06-18', '2025-03-26'])
def test_ask_supports_ucp_supported_versions_and_listed_mcp_negotiation(monkeypatch, server_version):
    cap = {'version': ask.VERSION, 'spec': ask.SPEC, 'schema': ask.SCHEMA}
    service = {'version': ask.VERSION, 'transport': 'mcp', 'schema': ask.SERVICE_SCHEMA}
    leaf_profile = {'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [cap]},
                            'services': {'dev.ucp.common': [dict(service, endpoint='https://example.com/mcp')]}}}
    root_profile = {'ucp': {'version': '2026-10-01',
                            'supported_versions': {ask.VERSION: 'https://example.com/.well-known/ucp/2026-08-25'}}}
    platform = {'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [cap]},
                        'services': {'dev.ucp.common': [service]}}}
    company = SimpleNamespace(
        protocol_version='1.0', identifier='https://example.com', source_url='https://example.com/.well-known/poppy.json',
        organization={'domain': 'example.com'},
        document={'extensions': {'ucp': [{'version': '1'}]},
                  'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}],
                  'agent': {'protocols': [{'type': 'ucp', 'endpoint': 'https://example.com/.well-known/ucp'}]}})
    seen_versions = []

    def handle(req):
        if req.method == 'DELETE':
            seen_versions.append(('DELETE', req.headers['mcp-protocol-version']))
            return httpx.Response(204)
        msg = json.loads(req.content)
        if msg['method'] == 'initialize':
            assert msg['params']['protocolVersion'] == '2025-11-25'
            return httpx.Response(200, headers={'Mcp-Session-Id': 'sess'},
                                  json={'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': server_version}})
        if msg['method'] == 'notifications/initialized':
            seen_versions.append(('notify', req.headers['mcp-protocol-version']))
            return httpx.Response(202)
        seen_versions.append(('call', req.headers['mcp-protocol-version']))
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 2, 'result': {'structuredContent': {
            'ucp': {'version': ask.VERSION, 'capabilities': {ask.CAPABILITY: [{'version': ask.VERSION}]}},
            'answer': {'plain': 'Ships worldwide.'}, 'messages': [], 'links': []}}})

    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async def discover(_): return company
    async def business(*_): return root_profile
    async def fetch(_client, url, _auth):
        if url == 'https://example.com/.well-known/ucp/2026-08-25':
            return leaf_profile, url
        return platform, url
    async def safe(*_): pass
    ucp_id = f'https://ucp.dev/{ask.VERSION}/schemas/ucp.json'
    def resource(id, defs): return Resource.from_contents({'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': id, '$defs': defs})
    registry = Registry().with_resource(ucp_id, resource(ucp_id, {'business_schema': {}, 'platform_schema': {}})).with_resource(ask.SCHEMA, resource(ask.SCHEMA, {'ask_request': {}, 'ask_response': {}}))
    async def schemas(*_): return registry, {}

    monkeypatch.setattr(session, 'discover_async', discover)
    monkeypatch.setattr(session, '_safe_client', client)
    monkeypatch.setattr(session, '_assert_safe_url', safe)
    monkeypatch.setattr(session, '_rate_limited', lambda *_: 0)
    monkeypatch.setattr(ask, '_safe_client', client)
    monkeypatch.setattr(ask, '_ucp_profile', business)
    monkeypatch.setattr(ask, '_fetch', fetch)
    monkeypatch.setattr(ask, '_cached_schema_registry', schemas)
    monkeypatch.setattr(ask, '_assert_safe_url', safe)
    monkeypatch.setattr(catalog, '_assert_safe_url', safe)
    monkeypatch.setattr(catalog, '_rate_limited', lambda *_: 0)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    kwargs = {'platform_profile_url': 'https://agent.example/profile', 'client_id': 'https://agent.example/client',
              'pairwise_user_id': 'user', 'signer': signer}
    if server_version == '2025-03-26':
        with pytest.raises(ProtocolError, match='2025-06-18') as error:
            asyncio.run(ask.ask_business('example.com', 'Do you ship worldwide?', **kwargs))
        assert error.value.code == 'unsupported_mcp_version'
        assert seen_versions == [('DELETE', '2025-11-25')]
    else:
        answer = asyncio.run(ask.ask_business('example.com', 'Do you ship worldwide?', **kwargs))
        assert answer.answer == 'Ships worldwide.'
        assert seen_versions == [('notify', server_version), ('call', server_version), ('DELETE', server_version)]
