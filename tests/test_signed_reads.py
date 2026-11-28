import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from poppy_agent.conversation import Signer
from poppy_agent.oauth import Tokens
from poppy_agent.openapi import OpenAPIError, ReadOnlyAPI
from poppy_agent.session import SignedOutSession
import poppy_agent.oauth as module
import poppy_agent.session as session_module


def claims(token):
    body = token.split('.')[1]
    return json.loads(base64.urlsafe_b64decode(body + '=' * (-len(body) % 4)))


@pytest.mark.parametrize('kind', ['Bearer', 'DPoP'])
def test_signed_operation_preserves_session_and_binds_proofs(monkeypatch, kind):
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://issuer.example', document={'apis': []})
    async def discover(_): return company
    async def safe(_): pass
    requests = []
    def handler(req):
        requests.append(req)
        if kind == 'DPoP' and len(requests) == 1:
            return httpx.Response(401, headers={'www-authenticate': 'DPoP error="use_dpop_nonce"', 'dpop-nonce': 'nonce'})
        return httpx.Response(200, json={'activity': [1]})
    async def fetch(*args, **kwargs):
        return {'resource': 'https://example.com/service', 'authorization_servers': ['https://issuer.example']}, None
    monkeypatch.setattr(module, '_fetch', fetch)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com/service'}],
           'components': {'securitySchemes': {'oauth': {'type': 'oauth2'}, 'session': {'type': 'apiKey', 'in': 'header', 'name': 'Poppy-Session'}}},
           'paths': {'/sites/{idOrSlug}/activity': {'parameters': [{'name': 'idOrSlug', 'in': 'path', 'required': True, 'schema': {'type': 'string'}}], 'get': {'operationId': 'activity', 'security': [{'oauth': ['sites:read'], 'session': []}]}}}}
    key = ec.generate_private_key(ec.SECP256R1())
    token = Tokens('access', kind, 'refresh', frozenset({'sites:read'}), key, issuer=company.identifier,
                   client_id='https://agent.example/client', resource='https://example.com/service', user_id='u')
    async def run():
        async with SignedOutSession('example.com', client_id=token.client_id, pairwise_user_id='u', signer=Signer(key, 'k')) as s:
            await s.task_coverage()
            api = ReadOnlyAPI(s, doc, 'https://example.com/openapi.json')
            assert api.account_operations()[0]['scope_options'] == [['sites:read']]
            with pytest.raises(OpenAPIError): await api.get('activity', {'idOrSlug': 'page-1'})
            with pytest.raises(OpenAPIError): await api.signed_in_get('activity', token, {'idOrSlug': 'page-1'}, authorize_account=None)
            result = await api.signed_in_get('activity', token, {'idOrSlug': 'page-1'}, authorize_account=lambda _: True)
            assert result.data == {'activity': [1]}
            assert all(claims(req.headers['poppy-session'])['sid'] == s.sid for req in requests)
    asyncio.run(run())
    assert all(req.headers['authorization'] == kind + ' access' for req in requests)
    assert all(claims(req.headers['poppy-session'])['ath'] for req in requests)
    if kind == 'DPoP':
        assert len(requests) == 2 and claims(requests[1].headers['dpop'])['nonce'] == 'nonce'
        assert claims(requests[1].headers['dpop'])['ath'] == claims(requests[1].headers['poppy-session'])['ath']


def test_signed_operation_refuses_wrong_scope_issuer_and_resource(monkeypatch):
    company = SimpleNamespace(identifier='https://issuer.example', source_url='https://example.com/.well-known/poppy.json')
    session = SimpleNamespace(company=company, company_host='example.com', client_id='client', user_id='u')
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com/service'}],
           'components': {'securitySchemes': {'oauth': {'type': 'oauth2'}}},
           'paths': {'/activity': {'get': {'operationId': 'activity', 'security': [{'oauth': ['read']}]}}}}
    async def fetch(*args, **kwargs): return {'resource': 'https://example.com/service', 'authorization_servers': ['https://issuer.example']}, None
    monkeypatch.setattr(module, '_fetch', fetch)
    api = ReadOnlyAPI(session, doc, 'https://example.com/openapi.json')
    for issuer, scope, resource in [('wrong', {'read'}, 'https://example.com/service'),
                                    ('https://issuer.example', {'other'}, 'https://example.com/service'),
                                    ('https://issuer.example', {'read'}, None)]:
        token = Tokens('a', 'Bearer', 'r', frozenset(scope), None, issuer=issuer, client_id='client', resource=resource, user_id='u')
        with pytest.raises(OpenAPIError): asyncio.run(api.signed_in_get('activity', token, authorize_account=lambda _: True))


def test_resource_selection_fails_closed_and_rechecks_metadata(monkeypatch):
    company = SimpleNamespace(identifier='https://issuer.example', source_url='https://example.com/.well-known/poppy.json')
    session = SimpleNamespace(company=company, company_host='example.com', client_id='client', user_id='u')
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com/service'}], 'paths': {'/x': {'get': {'operationId': 'x'}}}}
    api = ReadOnlyAPI(session, doc, 'https://example.com/openapi.json')
    seen = []
    async def fetch(client, url, *args, **kwargs):
        seen.append(url)
        return {'resource': 'https://example.com/service', 'authorization_servers': ['https://issuer.example']}, None
    monkeypatch.setattr(module, '_fetch', fetch)
    assert asyncio.run(api.resource_for('x')) == 'https://example.com/service'
    assert seen == ['https://example.com/.well-known/oauth-protected-resource/service']
    async def wrong_issuer(*args, **kwargs):
        return {'resource': 'https://example.com/service', 'authorization_servers': ['https://other.example']}, None
    monkeypatch.setattr(module, '_fetch', wrong_issuer)
    with pytest.raises(OpenAPIError): asyncio.run(api.resource_for('x'))


def test_explicit_account_authorization_refuses_before_metadata_or_network(monkeypatch):
    company = SimpleNamespace(identifier='issuer', source_url='https://example.com/.well-known/poppy.json')
    session = SimpleNamespace(company=company, company_host='example.com', client_id='client', user_id='u')
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}],
           'components': {'securitySchemes': {'oauth': {'type': 'oauth2'}}},
           'paths': {'/activity': {'get': {'operationId': 'activity', 'security': [{'oauth': ['read']}]}}}}
    async def never(*args, **kwargs): pytest.fail('must not fetch metadata')
    monkeypatch.setattr(module, '_fetch', never)
    token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None, issuer='issuer', client_id='client', user_id='u')
    from poppy_agent import DiscoveryError
    with pytest.raises(DiscoveryError):
        asyncio.run(ReadOnlyAPI(session, doc, 'https://example.com/openapi.json').signed_in_get('activity', token, authorize_account=lambda _: False))


def test_user_binding_cannot_be_changed_and_must_match_session():
    company = SimpleNamespace(identifier='issuer', source_url='https://example.com/.well-known/poppy.json')
    session = SimpleNamespace(company=company, company_host='example.com', client_id='client', user_id='one')
    doc = {'openapi': '3.1.0', 'paths': {'/x': {'get': {'operationId': 'x', 'security': [{'oauth': ['read']}]}}},
           'components': {'securitySchemes': {'oauth': {'type': 'oauth2'}}}}
    token = Tokens('a', 'Bearer', 'r', frozenset({'read'}), None, issuer='issuer', client_id='client')
    api = ReadOnlyAPI(session, doc, 'https://example.com/openapi.json')
    with pytest.raises(OpenAPIError): asyncio.run(api.signed_in_get('x', token, authorize_account=lambda _: True))
    token.bind_user('two')
    with pytest.raises(OpenAPIError): asyncio.run(api.signed_in_get('x', token, authorize_account=lambda _: True))
    from poppy_agent.oauth import OAuthError
    with pytest.raises(OAuthError): token.bind_user('one')


def test_resource_origin_slash_is_not_default(monkeypatch):
    company = SimpleNamespace(identifier='issuer', source_url='https://example.com/.well-known/poppy.json')
    session = SimpleNamespace(company=company, company_host='example.com', client_id='client')
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com/'}], 'paths': {'/x': {'get': {'operationId': 'x'}}}}
    seen = []
    async def fetch(client, url, *args, **kwargs):
        seen.append(url)
        return {'resource': 'https://example.com/', 'authorization_servers': ['issuer']}, None
    monkeypatch.setattr(module, '_fetch', fetch)
    api = ReadOnlyAPI(session, doc, 'https://example.com/openapi.json')
    assert asyncio.run(api.resource_for('x')) == 'https://example.com/'
    assert seen == ['https://example.com/.well-known/oauth-protected-resource/']


@pytest.mark.parametrize(('status', 'error'), [(401, 'invalid_token'), (403, 'insufficient_scope')])
@pytest.mark.parametrize('body', [b'', b'<html>proxy error</html>'])
def test_signed_read_empty_auth_challenge(monkeypatch, status, error, body):
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json', identifier='issuer', document={'apis': []})
    async def discover(_): return company
    async def safe(_): pass
    async def fetch(*args, **kwargs): return None, None
    def handler(req):
        return httpx.Response(status, headers={'www-authenticate': f'Bearer error="{error}", scope="sites:read"', 'set-cookie': 'secret=hidden'}, content=body)
    monkeypatch.setattr(module, '_fetch', fetch)
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    doc = {'openapi': '3.1.0', 'servers': [{'url': 'https://example.com'}], 'components': {'securitySchemes': {'oauth': {'type': 'oauth2'}}},
           'paths': {'/x': {'get': {'operationId': 'x', 'security': [{'oauth': ['sites:read']}]}}}}
    key = ec.generate_private_key(ec.SECP256R1())
    token = Tokens('secret-token', 'Bearer', 'r', frozenset({'sites:read'}), None, issuer='issuer', client_id='client', user_id='u')
    async def run():
        async with SignedOutSession('example.com', client_id='client', pairwise_user_id='u', signer=Signer(key, 'k')) as s:
            await s.task_coverage()
            result = await ReadOnlyAPI(s, doc, 'https://example.com/openapi.json').signed_in_get('x', token, authorize_account=lambda _: True)
            assert (result.status_code, result.data, result.auth_error, result.required_scope) == (status, None, error, 'sites:read')
            assert result.headers is None
    asyncio.run(run())
