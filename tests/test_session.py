import asyncio
import functools
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent.conversation import ProtocolError, Signer
from poppy_agent.session import SignedOutSession
import poppy_agent.session as module


@pytest.fixture
def setup(monkeypatch):
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'tasks': {'endpoint': 'https://example.com/tasks'}, 'apis': [
            {'type': 'mcp', 'url': 'https://example.com/mcp'}]})
    async def discover(_):
        return company
    async def safe(_):
        pass
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    return company


def session(**kwargs):
    return SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user',
                            signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key'), **kwargs)


def run_async(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return wrapper


@run_async
async def test_task_coverage_same_session_and_reference_filter(setup, monkeypatch):
    seen = []
    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={'excluded_tasks': [{'task': 'Do X when Y', 'alternative': {
            'instructions': 'Ask the user', 'references': [
                {'type': 'mcp', 'url': 'https://example.com/mcp', 'tool': 'find'},
                {'type': 'mcp', 'url': 'https://other.example/mcp', 'tool': 'find'},
                {'type': 'unknown', 'url': 'https://example.com'},
                {'type': 'web', 'url': 'https://other.example/help'}]}}]})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        result = await s.task_coverage()
        assert result['excluded_tasks'][0]['task'] == 'Do X when Y'
        assert len(result['excluded_tasks'][0]['alternative']['references']) == 2
        await s.request('GET', 'https://example.com/another', authorize_url=lambda _: True)
        import base64
        claims = []
        for req in seen:
            token = req.headers['Poppy-Session'].split('.')[1]
            claims.append(json.loads(base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))))
            assert 'authorization' not in req.headers
        assert claims[0]['sid'] == claims[1]['sid'] == s.sid
        assert seen[0].headers['Poppy-Version'] == '1.0'


@run_async
async def test_unadvertised_and_unapproved_destinations(setup, monkeypatch):
    setup.document.pop('tasks')
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail('unexpected request'))))
    async with session() as s:
        assert await s.task_coverage() is None
        with pytest.raises(ValueError):
            await s.request('GET', 'https://example.com/path')
        with pytest.raises(ValueError):
            await s.request('GET', 'https://other.example/path', authorize_url=lambda _: True)


@run_async
async def test_redirect_and_bad_coverage_fail_closed(setup, monkeypatch):
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: httpx.Response(302, headers={'location': 'https://other.example/tasks'}))))
    async with session() as s:
        with pytest.raises(ProtocolError, match='Redirect'):
            await s.task_coverage()
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={'excluded_tasks': 'invalid'}))))
    async with session() as s:
        with pytest.raises(ProtocolError, match='Invalid task coverage'):
            await s.task_coverage()
