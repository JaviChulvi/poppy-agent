import asyncio
from types import SimpleNamespace

import pytest
import httpx

from poppy_agent.openapi import OpenAPIError, ReadOnlyAPI


class Session:
    company = SimpleNamespace(source_url="https://example.com/.well-known/poppy.json")

    async def request(self, method, url, *, params, authorize_url):
        target = str(httpx.URL(url).copy_merge_params(params))
        assert method == "GET" and authorize_url(target) and not authorize_url(url + "/other")
        return url, params


def example():
    return {"openapi": "3.1.0", "servers": [{"url": "https://example.com"}], "paths": {
        "/jobs/{id}": {"get": {"operationId": "job", "parameters": [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
            {"name": "page", "in": "query", "schema": {"type": "integer", "minimum": 1}}]}},
        "/private": {"get": {"operationId": "private", "security": [{"bearer": []}]}},
        "/write": {"post": {"operationId": "write"}},
    }}


def test_get_only_anonymous_and_bound_parameters():
    api = ReadOnlyAPI(Session(), example(), "https://example.com/openapi.json")
    assert [o["operation_id"] for o in api.operations()] == ["job"]
    assert asyncio.run(api.get("job", {"id": "test", "page": 2})) == ("https://example.com/jobs/test", {"page": 2})
    for name, params in [("private", {}), ("write", {}), ("job", {"id": "../admin"}), ("job", {"id": "a", "page": 0}), ("job", {"id": "a", "secret": "x"})]:
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get(name, params))


def test_rejects_cross_host_and_path_escape():
    document = example()
    document["servers"][0]["url"] = "https://other.example"
    api = ReadOnlyAPI(Session(), document, "https://example.com/openapi.json")
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get("job", {"id": "a"}))
    document["servers"][0]["url"] = "https://example.com/%2e%2e"
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get("job", {"id": "a"}))


def test_no_external_or_encoded_operation_and_inherited_auth():
    doc = example()
    doc["security"] = [{"key": []}]
    doc["paths"]["/jobs/{id}"]["get"]["security"] = [{}]
    doc["paths"]["/bad/%2e%2e"] = {"get": {"operationId": "escape"}}
    api = ReadOnlyAPI(Session(), doc, "https://example.com/openapi.json")
    assert [op["operation_id"] for op in api.operations()] == ["job"]
    for value in ["%2e%2e", "a?x=1", "a/b"]:
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get("job", {"id": value}))


def test_operation_uses_real_session_and_exact_query(monkeypatch):
    from cryptography.hazmat.primitives.asymmetric import ec
    from poppy_agent.conversation import Signer
    from poppy_agent.session import SignedOutSession
    import poppy_agent.session as session_module

    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'apis': []})
    async def discover(_):
        return company
    async def safe(_):
        pass
    requests = []
    def handler(req):
        requests.append(req)
        return httpx.Response(200, json={'ok': True})
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            api = ReadOnlyAPI(session, example(), 'https://example.com/openapi.json')
            result = await api.get('job', {'id': 'job-1', 'page': 2})
            assert result.data == {'ok': True}
    asyncio.run(run())
    assert str(requests[0].url) == 'https://example.com/jobs/job-1?page=2'
    assert requests[0].headers['Poppy-Session'] and requests[0].headers['Poppy-Version'] == '1.0'


def test_catalog_only_lists_supported_operations():
    doc = example()
    doc['paths']['/servers'] = {'get': {'operationId': 'servers', 'servers': [{'url': 'https://example.com'}]}}
    doc['paths']['/body'] = {'get': {'operationId': 'body', 'requestBody': {'required': True}}}
    doc['paths']['/bad/{'] = {'get': {'operationId': 'bad'}}
    doc['paths']['/missing/{name}'] = {'get': {'operationId': 'missing'}}
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    assert [o['operation_id'] for o in api.operations()] == ['job']
