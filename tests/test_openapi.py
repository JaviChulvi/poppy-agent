import asyncio
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.oauth as oauth_module
import poppy_agent.openapi as openapi_module
import poppy_agent.session as session_module
from poppy_agent.conversation import Signer
from poppy_agent.oauth import Tokens
from poppy_agent.openapi import OpenAPIError, ReadOnlyAPI
from poppy_agent.session import SignedOutSession

from .conftest import patch_sdk_http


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


    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'apis': []})
    requests = []
    def handler(req):
        requests.append(req)
        return httpx.Response(200, json={'ok': True})
    patch_sdk_http(monkeypatch, handler, modules=(session_module,), company=company)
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


def test_static_inspection_reads_only_advertised_description(monkeypatch):
    import poppy_agent
    import poppy_agent.openapi as module
    company = SimpleNamespace(protocol_version='1.0', source_url='https://example.com/.well-known/poppy.json',
                              document={'apis': [{'type': 'openapi', 'url': 'https://example.com/openapi.json'}]})
    document = example()
    document['components'] = {'securitySchemes': {'oauth': {'type': 'oauth2'}, 'other': {'type': 'apiKey'}}}
    document['paths']['/account'] = {'get': {'operationId': 'account', 'security': [
        {'oauth': ['pages:read']}, {'oauth': ['activity:read']}, {'oauth': ['ignored'], 'other': []}]}}
    document['paths']['/mixed'] = {'get': {'operationId': 'mixed', 'security': [{'oauth': ['pages:read'], 'other': []}]}}
    document['paths']['/optional'] = {'get': {'operationId': 'optional', 'security': [{}, {'oauth': ['pages:read']}]}}
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=document)
    async def safe(url): pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    result = asyncio.run(ReadOnlyAPI.inspect(company))
    assert [x['operation_id'] for x in result['anonymous_operations']] == ['job', 'optional']
    assert [x['operation_id'] for x in result['account_operations']] == ['account', 'optional']
    assert result['account_operations'][0]['scope_options'] == [['pages:read'], ['activity:read']]
    assert result['account_operations'][0]['other_auth_options_present'] is True
    assert result['account_operations'][1]['other_auth_options_present'] is False
    assert result['anonymous_operations'][0]['parameters'][0]['name'] == 'id'
    assert not result['truncated'] and len(calls) == 1
    assert calls[0].method == 'GET' and str(calls[0].url) == 'https://example.com/openapi.json'
    assert 'Poppy-Session' not in calls[0].headers and 'Authorization' not in calls[0].headers


def test_static_inspection_public_cross_host_and_signed_load_policy(monkeypatch):
    import poppy_agent
    import poppy_agent.openapi as module
    company = SimpleNamespace(protocol_version='1.0', source_url='https://example.com/.well-known/poppy.json',
                              document={'apis': [{'type': 'openapi', 'url': 'https://api.example/openapi.json'}]})
    calls = []
    async def safe(url): pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: calls.append(request) or httpx.Response(200, json=example()))))
    with pytest.raises(OpenAPIError, match='not advertised'):
        asyncio.run(ReadOnlyAPI.inspect(company, api_index=1))
    with pytest.raises(OpenAPIError, match='operator authorization'):
        asyncio.run(ReadOnlyAPI.load(SimpleNamespace(company=company)))
    assert not calls
    result = asyncio.run(ReadOnlyAPI.inspect(company))
    assert result['anonymous_operations'] and len(calls) == 1
    assert 'Poppy-Session' not in calls[0].headers and 'Authorization' not in calls[0].headers and 'Cookie' not in calls[0].headers
    with pytest.raises(poppy_agent.DiscoveryError, match='authorized'):
        asyncio.run(ReadOnlyAPI.inspect(company, authorize_destination=lambda url: False))
    assert len(calls) == 1
    company.document['apis'][0]['url'] = 'https://example.com/openapi.json'
    with pytest.raises(poppy_agent.DiscoveryError, match='authorized'):
        asyncio.run(ReadOnlyAPI.inspect(company, authorize_destination=lambda url: False))
    company.protocol_version = '0.3'
    with pytest.raises(OpenAPIError, match=r'Poppy 0\.4 or 1\.x'):
        asyncio.run(ReadOnlyAPI.inspect(company))
    assert len(calls) == 1


def test_static_inspection_refuses_redirect_and_private_address(monkeypatch):
    import poppy_agent
    import poppy_agent.openapi as module
    company = SimpleNamespace(protocol_version='1.0', source_url='https://example.com/.well-known/poppy.json',
                              document={'apis': [{'type': 'openapi', 'url': 'https://public.example/openapi.json'}]})
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(302, headers={'location': 'https://127.0.0.1/secret'})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async def dns(host, *args, **kwargs):
            address = '127.0.0.1' if host == 'private.example' else '8.8.8.8'
            return [(None, None, None, None, (address, 0))]
        monkeypatch.setattr(asyncio.get_running_loop(), 'getaddrinfo', dns)
        with pytest.raises(poppy_agent.DiscoveryError) as error:
            await ReadOnlyAPI.inspect(company)
        assert error.value.code == 'invalid_redirect'
        assert len(calls) == 1 and calls[0].url.host == 'public.example'
        company.document['apis'][0]['url'] = 'https://private.example/openapi.json'
        with pytest.raises(poppy_agent.DiscoveryError) as error:
            await ReadOnlyAPI.inspect(company)
        assert error.value.code == 'unsafe_address' and len(calls) == 1
    asyncio.run(run())


def test_static_inspection_filters_before_cap(monkeypatch):
    import poppy_agent
    import poppy_agent.openapi as module
    company = SimpleNamespace(protocol_version='1.0', source_url='https://example.com/.well-known/poppy.json',
                              document={'apis': [{'type': 'openapi', 'url': 'https://example.com/openapi.json'}]})
    document = {'openapi': '3.1.0', 'paths': {f'/item{i}': {'get': {'operationId': f'item{i}', 'summary': 'a' * 400}} for i in range(120)}}
    async def safe(url): pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=document))))
    all_results = asyncio.run(ReadOnlyAPI.inspect(company))
    assert all_results['truncated'] and len(all_results['anonymous_operations']) < 120
    exact = asyncio.run(ReadOnlyAPI.inspect(company, operation_id='item119'))
    assert not exact['truncated'] and [x['operation_id'] for x in exact['anonymous_operations']] == ['item119']
    assert not asyncio.run(ReadOnlyAPI.inspect(company, operation_id='missing'))['truncated']


def test_protocol_managed_security_and_version_header(monkeypatch):
    import poppy_agent.openapi as module
    doc = example()
    doc['security'] = [{'poppySession': []}, {'poppySession': [], 'bearer': []}]
    doc['components'] = {
        'securitySchemes': {'poppySession': {'type': 'apiKey', 'in': 'header', 'name': 'Poppy-Session'},
                            'bearer': {'type': 'http', 'scheme': 'bearer'}},
        'parameters': {'PoppyVersion': {'name': 'Poppy-Version', 'in': 'header', 'required': True,
                                        'schema': {'type': 'string', 'pattern': r'^1\.[0-9]+$'}}}}
    doc['paths']['/jobs/{id}']['get']['parameters'].insert(0, {'$ref': '#/components/parameters/PoppyVersion'})
    company = SimpleNamespace(protocol_version='1.0', source_url='https://example.com/.well-known/poppy.json',
                              document={'apis': [{'type': 'openapi', 'url': 'https://example.com/openapi.json'}]})
    async def fetch(*args): return doc, None
    monkeypatch.setattr(module, '_fetch', fetch)
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    doc['components']['securitySchemes']['poppySession']['name'] = 'poppy-session'
    assert [o['operation_id'] for o in api.operations()] == ['job']
    assert api.account_operations() == []
    inspected = asyncio.run(ReadOnlyAPI.inspect(company))['anonymous_operations'][0]
    assert inspected['other_auth_options_present'] and [p['name'] for p in inspected['parameters']] == ['id', 'page']
    assert asyncio.run(api.get('job', {'id': 'a'})) == ('https://example.com/jobs/a', {})
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get('job', {'id': 'a', 'Poppy-Version': '2.0'}))
    doc['components']['parameters']['PoppyVersion']['schema']['enum'] = ['2.0']
    assert not api.operations()
    with pytest.raises(OpenAPIError): asyncio.run(api.get('job', {'id': 'a'}))
    doc['components']['parameters']['PoppyVersion']['schema']['enum'] = ['1.0']
    doc['components']['securitySchemes']['poppySession']['name'] = 'Other'
    assert not api.operations()
    with pytest.raises(OpenAPIError): asyncio.run(api.get('job', {'id': 'a'}))


def test_legacy_openapi_signed_transport_and_isolation(monkeypatch, rsa_identity_key):
    import base64
    import json

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

    import poppy_agent.session as module
    from poppy_agent.conversation import ProtocolError, Signer

    company = SimpleNamespace(protocol_version='0.4', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'tasks': {'endpoint': 'https://example.com/tasks'}, 'apis': []})
    async def discover(_): return company
    async def safe(_): pass
    requests = []
    def handle(req):
        requests.append(req)
        return httpx.Response(200, json={'excluded_tasks': []} if req.url.path == '/tasks' else {'products': []})
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    identity = ec.generate_private_key(ec.SECP256R1())
    options = {'client_id': 'https://agent.example/client', 'pairwise_user_id': 'user', 'signer': Signer(identity, 'identity-key')}
    def decode(part): return base64.urlsafe_b64decode(part + '=' * (-len(part) % 4))
    def verify(jwt, key):
        head, payload, signature = jwt.split('.')
        sig = decode(signature)
        assert len(sig) == 64
        key.verify(encode_dss_signature(int.from_bytes(sig[:32], 'big'), int.from_bytes(sig[32:], 'big')),
                   (head + '.' + payload).encode(), ec.ECDSA(hashes.SHA256()))
        return json.loads(decode(head)), json.loads(decode(payload))
    async def run():
        with pytest.raises(ValueError, match='opt-in'):
            async with SignedOutSession('example.com', **options): pass
        with pytest.raises(ValueError, match='P-256'):
            async with SignedOutSession('example.com', **{**options, 'signer': Signer(rsa_identity_key, 'rsa')}, allow_legacy_openapi=True): pass
        async with SignedOutSession('example.com', **options, allow_legacy_openapi=True) as session:
            api = ReadOnlyAPI(session, example(), 'https://example.com/openapi.json')
            with pytest.raises(ProtocolError, match='coverage'):
                await api.get('job', {'id': 'one'})
            await session.task_coverage()
            result = await api.get('job', {'id': 'one', 'page': 2})
            assert result.data == {'products': []}
            with pytest.raises(ValueError): await session.request('GET', 'https://example.com/x', authorize_url=lambda _: True)
            with pytest.raises(ValueError): await session._request('POST', 'https://example.com/mcp', authorize_url=lambda _: True, mcp_body={})
            with pytest.raises(ValueError): await session.read_page('https://example.com/', authorize_page=lambda _: True)
            with pytest.raises(ValueError): await session.read_skill('x')
            with pytest.raises(ValueError): await session.send_feedback('x', 'y', authorize_report=lambda *_: True)
            with pytest.raises(OpenAPIError, match='Account reads'):
                await api.signed_in_get('job', object(), authorize_account=lambda _: True)
    asyncio.run(run())
    assert len(requests) == 2
    sessions = []
    for req in requests:
        assert req.headers['Poppy-Version'] == '0.4' and 'Authorization' not in req.headers
        header = json.loads(decode(req.headers['Poppy-Session'].split('.')[0]))
        dh, delegation = verify(header['poppy_dlg'], identity.public_key())
        assert dh['alg'] == 'ES256' and dh['typ'] == 'poppy-delegation+jwt' and dh['kid'] == 'identity-key'
        jwk = delegation['cnf']['jwk']
        key = ec.EllipticCurvePublicNumbers(int.from_bytes(decode(jwk['x']), 'big'), int.from_bytes(decode(jwk['y']), 'big'), ec.SECP256R1()).public_key()
        sh, claims = verify(req.headers['Poppy-Session'], key)
        assert sh['typ'] == 'poppy-session+jwt' and sh['alg'] == 'ES256'
        assert claims['htm'] == 'GET' and claims['htu'] == str(req.url.copy_with(query=None))
        assert claims['iss'] == 'https://agent.example/client' and claims['aud'] == 'https://example.com' and claims['sub'] == 'user' and 'ath' not in claims
        sessions.append(claims)
    assert sessions[0]['sid'] == sessions[1]['sid'] and sessions[0]['jti'] != sessions[1]['jti']


def test_legacy_static_inspection_uses_04_version_constraint(monkeypatch):
    import poppy_agent
    import poppy_agent.openapi as module
    company = SimpleNamespace(protocol_version='0.4', source_url='https://example.com/.well-known/poppy.json',
        document={'apis': [{'type': 'openapi', 'url': 'https://example.com/openapi.json'}]})
    doc = example()
    doc['paths']['/jobs/{id}']['get']['parameters'].append({'in': 'header', 'name': 'Poppy-Version', 'required': True, 'schema': {'type': 'string', 'enum': ['0.4']}})
    calls = []
    async def safe(_): pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200, json=doc))))
    result = asyncio.run(ReadOnlyAPI.inspect(company))
    assert [op['operation_id'] for op in result['anonymous_operations']] == ['job']
    assert len(calls) == 1 and 'Poppy-Session' not in calls[0].headers
    doc['paths']['/jobs/{id}']['get']['parameters'][-1]['schema']['enum'] = ['1.0']
    assert not asyncio.run(ReadOnlyAPI.inspect(company))['anonymous_operations']


def test_account_support_flags_distinguish_legacy_advertisements(monkeypatch):
    import poppy_agent
    import poppy_agent.openapi as module
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}],
           'components': {'securitySchemes': {
               'session': {'type': 'apiKey', 'in': 'header', 'name': 'Poppy-Session'},
               'bearer': {'type': 'http', 'scheme': 'bearer'},
               'oauth': {'type': 'oauth2'}}},
           'paths': {'/challenge': {'get': {'operationId': 'challenge', 'security': [{'session': []}, {'session': [], 'bearer': []}]}},
                     '/account': {'get': {'operationId': 'account', 'security': [{'oauth': ['orders:read']}]}}}}
    company = SimpleNamespace(protocol_version='0.4', source_url='https://example.com/.well-known/poppy.json',
        document={'apis': [{'type': 'openapi', 'url': 'https://example.com/openapi.json'}]})
    async def safe(_): pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=doc))))
    for version, supported in [('0.4', False), ('1.0', True)]:
        company.protocol_version = version
        api = ReadOnlyAPI(SimpleNamespace(company=company), doc, company.document['apis'][0]['url'])
        inspected = asyncio.run(ReadOnlyAPI.inspect(company))
        assert api.operations()[0]['challenge_account_read_supported'] is supported
        assert inspected['anonymous_operations'][0]['challenge_account_read_supported'] is supported
        assert api.account_operations()[0]['account_read_supported'] is supported
        account = inspected['account_operations'][0]
        assert account['account_read_supported'] is supported
        assert account['scope_options'] == [['orders:read']]
        assert inspected['anonymous_operations'][0]['other_auth_options_present']


@pytest.mark.parametrize(('version', 'exclusive'), [('3.0.3', True), ('3.1.0', 5)])
def test_parameter_constraints_match_supported_dialect(version, exclusive):
    doc = example()
    doc['openapi'] = version
    schema = doc['paths']['/jobs/{id}']['get']['parameters'][1]['schema']
    schema.update(minimum=5, exclusiveMinimum=exclusive, multipleOf=5)
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    assert [op['operation_id'] for op in api.operations()] == ['job']
    assert asyncio.run(api.get('job', {'id': 'a'}))[1] == {}
    assert asyncio.run(api.get('job', {'id': 'a', 'page': 10}))[1] == {'page': 10}
    for value in (3, 5):
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get('job', {'id': 'a', 'page': value}))
    schema.pop('exclusiveMinimum')
    assert asyncio.run(api.get('job', {'id': 'a', 'page': 5}))[1] == {'page': 5}
    schema['format'] = 'int32'
    assert [op['operation_id'] for op in api.operations()] == ['job']
    assert asyncio.run(api.get('job', {'id': 'a', 'page': 5}))[1] == {'page': 5}
    for bad in (2**31, -(2**31) - 1):
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get('job', {'id': 'a', 'page': bad}))
    schema['format'] = 'custom-unvalidated'
    assert not api.operations()
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get('job', {'id': 'a', 'page': 5}))


@pytest.mark.parametrize('version', ['3.0.3', '3.1.0'])
def test_decimal_multiple_of_uses_the_values_sent(version):
    doc = example()
    doc['openapi'] = version
    doc['paths']['/jobs/{id}']['get']['parameters'][1]['schema'] = {'type': 'number', 'multipleOf': 0.1}
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    assert api.operations()[0]['operation_id'] == 'job'
    assert asyncio.run(api.get('job', {'id': 'a', 'page': 0.3}))[1]['page'] == 0.3
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get('job', {'id': 'a', 'page': 0.31}))


@pytest.mark.parametrize(('kind', 'fmt', 'good', 'bad'), [
    ('integer', 'int32', 2**31 - 1, 2**31),
    ('integer', 'int64', 2**63 - 1, 2**63),
    ('number', 'float', 1.5, 1e39),
    ('number', 'float', 0.0, 1e-50),
    ('number', 'double', 1e100, 10**400),
    ('string', 'uuid', '550e8400-e29b-41d4-a716-446655440000', '550e8400e29b41d4a716446655440000'),
    ('string', 'date', '2026-08-25', '2026-02-30'),
    ('string', 'date', '2026-08-25', '２０２６-08-25'),
    ('string', 'date-time', '2026-08-25T12:34:56.123456Z', '2026-08-25T12:34:56'),
    ('string', 'date-time', '2026-08-25t12:34:56+02:30', '2026-08-25T12:34:56+25:00'),
    ('string', 'date-time', '2026-08-25T12:34:56Z', '２０２６-08-25T12:34:56Z'),
])
def test_supported_formats_are_strictly_enforced(kind, fmt, good, bad):
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/search': {'get': {'operationId': 'search', 'parameters': [
            {'name': 'q', 'in': 'query', 'schema': {'type': kind, 'format': fmt}},
        ]}}}}
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    assert [op['operation_id'] for op in api.operations()] == ['search']
    assert asyncio.run(api.get('search', {'q': good})) == ('https://example.com/search', {'q': good})
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get('search', {'q': bad}))


def test_huge_integers_raise_openapi_error_not_value_error():
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/formatted': {'get': {'operationId': 'formatted', 'parameters': [
            {'name': 'n', 'in': 'query', 'schema': {'type': 'integer', 'format': 'int64', 'multipleOf': 1}},
        ]}},
        '/plain': {'get': {'operationId': 'plain', 'parameters': [
            {'name': 'n', 'in': 'query', 'schema': {'type': 'integer', 'multipleOf': 1}},
        ]}},
    }}
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    for op in ('formatted', 'plain'):
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get(op, {'n': 10**5000}))


def test_mismatched_format_for_type_is_rejected():
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/search': {'get': {'operationId': 'search', 'parameters': [
            {'name': 'q', 'in': 'query', 'schema': {'type': 'string', 'format': 'int32'}},
        ]}}}}
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    assert api.operations() == []
    with pytest.raises(OpenAPIError):
        asyncio.run(api.get('search', {'q': '5'}))


def test_nullable_const_and_examples_respect_openapi_dialect():
    doc30 = {'openapi': '3.0.3', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/items': {'get': {'operationId': 'items', 'parameters': [
            {'name': 'page', 'in': 'query', 'schema': {'type': 'integer', 'nullable': True, 'minimum': 1}},
        ]}}}}
    api30 = ReadOnlyAPI(Session(), doc30, 'https://example.com/openapi.json')
    assert [op['operation_id'] for op in api30.operations()] == ['items']
    assert asyncio.run(api30.get('items', {})) == ('https://example.com/items', {})
    assert asyncio.run(api30.get('items', {'page': 2})) == ('https://example.com/items', {'page': 2})
    with pytest.raises(OpenAPIError):
        asyncio.run(api30.get('items', {'page': None}))
    # const is not validated by Draft 4 / OpenAPI 3.0
    doc30['paths']['/items']['get']['parameters'][0]['schema'] = {'type': 'string', 'const': 'v1'}
    assert api30.operations() == []

    doc31 = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/items': {'get': {'operationId': 'items', 'parameters': [
            {'name': 'page', 'in': 'query', 'schema': {'type': ['integer', 'null'], 'minimum': 1, 'examples': [1, 2]}},
            {'name': 'mode', 'in': 'query', 'schema': {'type': 'string', 'const': 'public'}},
        ]}}}}
    api31 = ReadOnlyAPI(Session(), doc31, 'https://example.com/openapi.json')
    assert [op['operation_id'] for op in api31.operations()] == ['items']
    assert asyncio.run(api31.get('items', {'page': 2, 'mode': 'public'})) == ('https://example.com/items', {'page': 2, 'mode': 'public'})
    with pytest.raises(OpenAPIError):
        asyncio.run(api31.get('items', {'page': None}))
    with pytest.raises(OpenAPIError):
        asyncio.run(api31.get('items', {'mode': 'private'}))
    # OpenAPI 3.0 nullable keyword is rejected on 3.1, and nullable path params are always rejected
    doc31['paths']['/items']['get']['parameters'][0]['schema'] = {'type': 'integer', 'nullable': True}
    assert api31.operations() == []
    doc_path_null = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/items/{id}': {'get': {'operationId': 'item', 'parameters': [
            {'name': 'id', 'in': 'path', 'required': True, 'schema': {'type': ['string', 'null']}},
        ]}}}}
    assert ReadOnlyAPI(Session(), doc_path_null, 'https://example.com/openapi.json').operations() == []


def test_local_component_refs_and_path_level_override():
    doc = {
        'openapi': '3.1.0',
        'servers': [{'url': 'https://example.com'}],
        'components': {
            'parameters': {
                'Page~1Param': {'name': 'page', 'in': 'query', 'schema': {'$ref': '#/components/schemas/PageNum'}},
                'PageAlias': {'$ref': '#/components/parameters/Page~01Param'},
                'IdParam': {'name': 'id', 'in': 'path', 'required': True, 'schema': {'$ref': '#/components/schemas/ItemId'}},
                'CyclicA': {'$ref': '#/components/parameters/CyclicB'},
                'CyclicB': {'$ref': '#/components/parameters/CyclicA'},
            },
            'schemas': {
                'PageNum': {'type': 'integer', 'minimum': 1, 'format': 'int32'},
                'ItemId': {'type': 'string', 'format': 'uuid'},
                'CyclicSchema': {'$ref': '#/components/schemas/CyclicSchema'},
            },
        },
        'paths': {
            '/v1/items/{id}:summary': {
                'parameters': [{'$ref': '#/components/parameters/IdParam'}, {'name': 'page', 'in': 'query', 'schema': {'type': 'integer', 'minimum': 100}}],
                'get': {
                    'operationId': 'item_summary',
                    'parameters': [{'$ref': '#/components/parameters/PageAlias', 'description': 'Overridden page'}],
                },
            },
            '/v1/items:search': {
                'get': {
                    'operationId': 'search_items',
                    'parameters': [{'name': 'q', 'in': 'query', 'schema': {'type': 'string'}}],
                },
            },
            '/v1/bad/{id:colon}': {
                'get': {
                    'operationId': 'bad_template',
                    'parameters': [{'name': 'id', 'in': 'path', 'required': True, 'schema': {'type': 'string'}}],
                },
            },
            '/v1/cycle-param': {'get': {'operationId': 'cycle_param', 'parameters': [{'$ref': '#/components/parameters/CyclicA'}]}},
            '/v1/cycle-schema': {'get': {'operationId': 'cycle_schema', 'parameters': [{'name': 'x', 'in': 'query', 'schema': {'$ref': '#/components/schemas/CyclicSchema'}}]}},
            '/v1/remote-ref': {'get': {'operationId': 'remote_ref', 'parameters': [{'$ref': 'https://evil.example/p.json#/x'}]}},
            '/v1/bad-sibling': {'get': {'operationId': 'bad_sibling', 'parameters': [{'name': 'p', 'in': 'query', 'schema': {'$ref': '#/components/schemas/PageNum', 'maximum': 5}}]}},
        },
    }
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    ops = {op['operation_id']: op for op in api.operations()}
    assert set(ops) == {'item_summary', 'search_items'}
    assert ops['item_summary']['parameters'][1]['description'] == 'Overridden page'
    uid = '550e8400-e29b-41d4-a716-446655440000'
    assert asyncio.run(api.get('item_summary', {'id': uid, 'page': 2})) == (f'https://example.com/v1/items/{uid}:summary', {'page': 2})
    assert asyncio.run(api.get('search_items', {'q': 'shoes'})) == ('https://example.com/v1/items:search', {'q': 'shoes'})
    for bad_op in ('bad_template', 'cycle_param', 'cycle_schema', 'remote_ref', 'bad_sibling'):
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get(bad_op, {}))
    # Verify original document was not mutated by ref resolution
    assert '$ref' in doc['paths']['/v1/items/{id}:summary']['get']['parameters'][0]


def test_ref_edge_cases_depth_escapes_siblings_duplicates_and_paths():
    schemas = {'S0': {'type': 'integer', 'minimum': 1}}
    for i in range(1, 10):
        schemas[f'S{i}'] = {'$ref': f'#/components/schemas/S{i - 1}'}
    schemas['Slash/Key'] = {'type': 'string'}
    doc = {
        'openapi': '3.1.0',
        'servers': [{'url': 'https://example.com'}],
        'components': {
            'securitySchemes': {'oauth': {'type': 'oauth2'}},
            'schemas': schemas,
        },
        'paths': {
            '/depth8': {'get': {'operationId': 'depth8', 'parameters': [
                {'name': 'p', 'in': 'query', 'schema': {'$ref': '#/components/schemas/S7', 'summary': 'Eight hops total'}},
            ]}},
            '/depth9': {'get': {'operationId': 'depth9', 'parameters': [
                {'name': 'p', 'in': 'query', 'schema': {'$ref': '#/components/schemas/S8'}},
            ]}},
            '/slash': {'get': {'operationId': 'slash', 'parameters': [
                {'name': 'q', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Slash~1Key', 'summary': 'With summary'}},
            ]}},
            '/bad-escape': {'get': {'operationId': 'bad_escape', 'parameters': [
                {'name': 'q', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Slash~2Key'}},
            ]}},
            '/invalid-path-override': {
                'parameters': [{'name': 'p', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Missing'}}],
                'get': {'operationId': 'invalid_path_override', 'parameters': [
                    {'name': 'p', 'in': 'query', 'schema': {'type': 'integer'}},
                ]},
            },
            '/dup-in-list': {'get': {'operationId': 'dup_in_list', 'parameters': [
                {'name': 'p', 'in': 'query', 'schema': {'type': 'integer'}},
                {'name': 'p', 'in': 'query', 'schema': {'type': 'integer'}},
            ]}},
            '/cross-loc/{x}': {'get': {'operationId': 'cross_loc', 'parameters': [
                {'name': 'x', 'in': 'path', 'required': True, 'schema': {'type': 'string'}},
                {'name': 'x', 'in': 'query', 'schema': {'type': 'string'}},
            ]}},
            '/v1//double': {'get': {'operationId': 'double_anon'}},
            '/v1//double-acct': {'get': {'operationId': 'double_acct', 'security': [{'oauth': ['r']}]}},
        },
    }
    api = ReadOnlyAPI(Session(), doc, 'https://example.com/openapi.json')
    assert {op['operation_id'] for op in api.operations()} == {'depth8', 'slash'}
    assert api.account_operations() == []
    assert asyncio.run(api.get('depth8', {'p': 3})) == ('https://example.com/depth8', {'p': 3})
    assert asyncio.run(api.get('slash', {'q': 'ok'})) == ('https://example.com/slash', {'q': 'ok'})
    for bad in ('depth9', 'bad_escape', 'invalid_path_override', 'dup_in_list', 'cross_loc', 'double_anon'):
        with pytest.raises(OpenAPIError):
            asyncio.run(api.get(bad, {}))
    # OpenAPI 3.0 rejects sibling metadata alongside $ref
    doc30 = {'openapi': '3.0.3', 'servers': [{'url': 'https://example.com'}],
             'components': {'schemas': {'Page': {'type': 'integer'}}},
             'paths': {'/p': {'get': {'operationId': 'p', 'parameters': [
                 {'name': 'p', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Page', 'description': 'Nope'}},
             ]}}}}
    assert ReadOnlyAPI(Session(), doc30, 'https://example.com/openapi.json').operations() == []


def test_ref_expansion_is_bounded_in_operations_and_inspect(monkeypatch):
    import json

    import poppy_agent
    import poppy_agent.openapi as module

    # Case 1: Single oversized component schema (> 4 KiB) referenced by many operations
    big_doc = {
        'openapi': '3.1.0',
        'servers': [{'url': 'https://example.com'}],
        'components': {'schemas': {'Big': {'type': 'string', 'description': 'x' * 50000}}},
        'paths': {f'/op{i}': {'get': {'operationId': f'op{i}', 'parameters': [
            {'name': 'q', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Big'}},
        ]}} for i in range(100)},
    }
    api_big = ReadOnlyAPI(Session(), big_doc, 'https://example.com/openapi.json')
    assert api_big.operations() == []

    # Case 2: Many operations referencing a 3 KiB component stay within cumulative budget
    med_doc = {
        'openapi': '3.1.0',
        'servers': [{'url': 'https://example.com'}],
        'components': {'schemas': {'Med': {'type': 'string', 'description': 'y' * 3000}}},
        'paths': {f'/op{i}': {'get': {'operationId': f'op{i}', 'parameters': [
            {'name': 'q', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Med'}},
        ]}} for i in range(100)},
    }
    api_med = ReadOnlyAPI(Session(), med_doc, 'https://example.com/openapi.json')
    ops = api_med.operations()
    assert 0 < len(ops) < 100
    assert len(json.dumps(ops, ensure_ascii=True)) < 200000

    company = SimpleNamespace(protocol_version='1.0', source_url='https://example.com/.well-known/poppy.json',
                              document={'apis': [{'type': 'openapi', 'url': 'https://example.com/openapi.json'}]})
    async def safe(_): pass
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json=med_doc))))
    inspected = asyncio.run(ReadOnlyAPI.inspect(company))
    assert inspected['truncated'] is True
    assert len(json.dumps(inspected, ensure_ascii=True)) <= 24000

    # Case 3: Rejected invalid-path operations do not exhaust budget for subsequent valid operations
    invalid_then_valid = {
        'openapi': '3.1.0',
        'servers': [{'url': 'https://example.com'}],
        'components': {'schemas': {'Med': {'type': 'string', 'description': 'y' * 3000}}},
        'paths': {
            **{f'/bad{i}/{{missing}}': {'get': {'operationId': f'bad{i}', 'parameters': [
                {'name': 'q', 'in': 'query', 'schema': {'$ref': '#/components/schemas/Med'}},
            ]}} for i in range(45)},
            '/good': {'get': {'operationId': 'good', 'parameters': [
                {'name': 'q', 'in': 'query', 'schema': {'type': 'string'}},
            ]}},
        },
    }
    assert [op['operation_id'] for op in ReadOnlyAPI(Session(), invalid_then_valid, 'https://example.com/openapi.json').operations()] == ['good']
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json=invalid_then_valid))))
    inspected_good = asyncio.run(ReadOnlyAPI.inspect(company))
    assert [op['operation_id'] for op in inspected_good['anonymous_operations']] == ['good']
    assert inspected_good['truncated'] is False


def test_parameter_count_limit_huge_schema_int_and_compact_enum(monkeypatch):
    import poppy_agent.openapi as module

    # Oversized parameter list is rejected before validating individual parameters
    calls = []
    real_validate = module._validate_parameter
    def spy(*args, **kwargs):
        calls.append(1)
        return real_validate(*args, **kwargs)
    monkeypatch.setattr(module, '_validate_parameter', spy)
    too_many = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/many': {'get': {'operationId': 'many', 'parameters': [
            {'name': f'p{i}', 'in': 'query', 'schema': {'type': 'integer'}} for i in range(100)
        ]}}}}
    assert ReadOnlyAPI(Session(), too_many, 'https://example.com/openapi.json').operations() == []
    assert calls == []
    monkeypatch.setattr(module, '_validate_parameter', real_validate)

    # Huge schema integers (directly constructed doc) do not raise raw ValueError
    huge_schema = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/huge-mult': {'get': {'operationId': 'huge_mult', 'parameters': [
            {'name': 'n', 'in': 'query', 'schema': {'type': 'integer', 'multipleOf': 10**5000}},
        ]}},
        '/huge-enum': {'get': {'operationId': 'huge_enum', 'parameters': [
            {'name': 'n', 'in': 'query', 'schema': {'type': 'integer', 'enum': [1, 10**5000]}},
        ]}},
    }}
    api_huge = ReadOnlyAPI(Session(), huge_schema, 'https://example.com/openapi.json')
    assert api_huge.operations() == []
    for op in ('huge_mult', 'huge_enum'):
        with pytest.raises(OpenAPIError):
            asyncio.run(api_huge.get(op, {'n': 1}))

    # Compact enum well under 4 KiB (~1.5 KiB) is accepted
    compact = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'paths': {
        '/codes': {'get': {'operationId': 'codes', 'parameters': [
            {'name': 'code', 'in': 'query', 'schema': {'type': 'integer', 'enum': list(range(300))}},
        ]}}}}
    api_compact = ReadOnlyAPI(Session(), compact, 'https://example.com/openapi.json')
    assert [op['operation_id'] for op in api_compact.operations()] == ['codes']
    assert asyncio.run(api_compact.get('codes', {'code': 299})) == ('https://example.com/codes', {'code': 299})
    with pytest.raises(OpenAPIError):
        asyncio.run(api_compact.get('codes', {'code': 300}))

    # Malformed Poppy-Version header regexes do not abort discovery of sibling operations
    bad_header = {
        'openapi': '3.1.0',
        'servers': [{'url': 'https://example.com'}],
        'components': {'schemas': {
            'OverflowPat': {'type': 'string', 'pattern': 'a{999999999999999999999}'},
            'DeepPat': {'type': 'string', 'pattern': '(' * 1500 + 'a' + ')' * 1500},
        }},
        'paths': {
            '/overflow': {'get': {'operationId': 'overflow', 'parameters': [
                {'name': 'Poppy-Version', 'in': 'header', 'schema': {'$ref': '#/components/schemas/OverflowPat'}},
            ]}},
            '/deep': {'get': {'operationId': 'deep', 'parameters': [
                {'name': 'Poppy-Version', 'in': 'header', 'schema': {'$ref': '#/components/schemas/DeepPat'}},
            ]}},
            '/req31': {'get': {'operationId': 'req31', 'parameters': [
                {'name': f'p{i}', 'in': 'query', 'required': True, 'schema': {'type': 'integer'}} for i in range(31)
            ]}},
            '/opt32': {'get': {'operationId': 'opt32', 'parameters': [
                {'name': f'p{i}', 'in': 'query', 'schema': {'type': 'integer'}} for i in range(32)
            ]}},
            '/ok': {'get': {'operationId': 'ok'}},
        },
    }
    api_hdr = ReadOnlyAPI(Session(), bad_header, 'https://example.com/openapi.json')
    assert {op['operation_id'] for op in api_hdr.operations()} == {'opt32', 'ok'}
    for bad_op in ('overflow', 'deep', 'req31'):
        with pytest.raises(OpenAPIError):
            asyncio.run(api_hdr.get(bad_op, {}))


def test_openapi_challenge_supports_dpop_and_multi_param_headers(monkeypatch):
    """Verify ReadOnlyAPI.challenge_signed_in_get supports DPoP and RFC 9110 realm/error/resource_metadata params."""
    company = SimpleNamespace(
        protocol_version="1.0", organization={"domain": "example.com"},
        source_url="https://example.com/.well-known/poppy.json", identifier="https://issuer.example", document={"apis": []},
    )
    async def discover(_): return company
    async def safe(_): pass
    async def fetch(*args, **kwargs):
        return {"resource": "https://example.com/service", "authorization_servers": [company.identifier]}, None

    def handler(req: httpx.Request):
        if "authorization" not in req.headers:
            return httpx.Response(
                401,
                headers={"www-authenticate": 'DPoP realm="shop", algs="ES256", scope="orders:read", resource_metadata="https://example.com/.well-known/oauth-protected-resource"'},
            )
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(openapi_module, "_fetch", fetch)
    monkeypatch.setattr(oauth_module, "_fetch", fetch)
    monkeypatch.setattr(session_module, "discover_async", discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *a: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    doc = {
        "openapi": "3.1.0",
        "servers": [{"url": "https://example.com/service"}],
        "components": {
            "securitySchemes": {
                "session": {"type": "apiKey", "in": "header", "name": "Poppy-Session"},
                "dpop": {"type": "http", "scheme": "DPoP"},
            }
        },
        "security": [{"session": []}, {"session": [], "dpop": []}],
        "paths": {"/orders": {"get": {"operationId": "orders"}}},
    }
    key = ec.generate_private_key(ec.SECP256R1())
    tokens = Tokens(
        "tok", "DPoP", "ref", frozenset({"orders:read"}), ec.generate_private_key(ec.SECP256R1()),
        issuer=company.identifier, client_id="https://agent.example/c.json",
        resource="https://example.com/service", user_id="u1",
    )

    async def run():
        async with SignedOutSession("example.com", client_id=tokens.client_id, pairwise_user_id="u1", signer=Signer(key, "k")) as s:
            await s.task_coverage()
            api = ReadOnlyAPI(s, doc, "https://example.com/openapi.json")
            res = await api.challenge_signed_in_get("orders", tokens, authorize_account=lambda u, sc: sc == frozenset({"orders:read"}))
            assert res.status_code == 200 and res.data == {"ok": True}

    asyncio.run(run())
