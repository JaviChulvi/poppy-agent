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
    with pytest.raises(OpenAPIError, match='Poppy 0.4 or 1.x'):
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


def test_legacy_openapi_signed_transport_and_isolation(monkeypatch):
    import base64
    import json
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
    from poppy_agent.conversation import Signer, ProtocolError
    from poppy_agent.session import SignedOutSession
    import poppy_agent.session as module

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
    options = dict(client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(identity, 'identity-key'))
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
            async with SignedOutSession('example.com', **{**options, 'signer': Signer(rsa.generate_private_key(public_exponent=65537, key_size=2048), 'rsa')}, allow_legacy_openapi=True): pass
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
