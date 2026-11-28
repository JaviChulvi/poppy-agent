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
from poppy_agent import DiscoveryError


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


@run_async
async def test_authorization_uses_final_normalized_url(setup, monkeypatch):
    seen, decisions = [], []
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: (seen.append(str(req.url)) or httpx.Response(200, json={})))) )
    async with session() as s:
        await s.task_coverage()
        await s.request('GET', 'https://example.com/public/../admin', params={'q': 'a b'},
                        authorize_url=lambda url: decisions.append(url) or True)
        assert decisions == [seen[-1]] == ['https://example.com/admin?q=a+b']
        with pytest.raises(ValueError):
            await s.request('GET', 'https://example.com/path?x=1', params={'y': 2}, authorize_url=lambda _: True)
        with pytest.raises(DiscoveryError):
            await s.request('GET', 'https://example.com/path', params={'x': 'secret'},
                            authorize_url=lambda url: url == 'https://example.com/path')
        assert len(seen) == 2


@run_async
async def test_session_end_requires_new_coverage_before_retried_operation(setup, monkeypatch):
    calls = []
    def handler(req):
        calls.append(str(req.url))
        if req.url.path == '/operation' and calls.count('https://example.com/operation') == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(200, json={'excluded_tasks': [{'task': 'Only if condition'}]})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        old_sid = s.sid
        with pytest.raises(ProtocolError) as exc:
            await s.request('GET', 'https://example.com/operation', authorize_url=lambda _: True)
        assert exc.value.code == 'coverage_required' and s.sid != old_sid
        with pytest.raises(ProtocolError) as exc:
            await s.request('GET', 'https://example.com/operation', authorize_url=lambda _: True)
        assert exc.value.code == 'coverage_required'
        assert calls.count('https://example.com/operation') == 1
        assert (await s.task_coverage())['excluded_tasks'][0]['task'] == 'Only if condition'
        await s.request('GET', 'https://example.com/operation', authorize_url=lambda _: True)


@run_async
async def test_task_coverage_retries_session_end_once(setup, monkeypatch):
    calls = []
    def handler(req):
        calls.append(req)
        return httpx.Response(400, json={'error': 'session_ended'}) if len(calls) == 1 else httpx.Response(200, json={})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        before = s.sid
        assert await s.task_coverage() == {}
        assert s.sid != before and len(calls) == 2


@run_async
async def test_429_before_body_and_origin_cooldown(setup, monkeypatch):
    cooldowns = {}
    def limit(origin, delay=None):
        if delay is not None:
            cooldowns[origin] = delay
        return cooldowns.get(origin, 0)
    monkeypatch.setattr(module, '_rate_limited', limit)
    calls = []
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: (calls.append(req) or httpx.Response(429, content=b'not json')))))
    from poppy_agent.conversation import RetryLater
    async with session() as s:
        with pytest.raises(RetryLater) as exc:
            await s.task_coverage()
        assert exc.value.retry_after == 60
        with pytest.raises(RetryLater):
            await s.task_coverage()
        assert len(calls) == 1 and cooldowns == {'https://example.com': 60}


@run_async
async def test_version_recovery_rediscovery_and_new_task_endpoint(setup, monkeypatch):
    import copy
    updated = copy.deepcopy(setup)
    updated.protocol_version = '1.1'
    updated.document['tasks']['endpoint'] = 'https://example.com/new-tasks'
    discoveries, calls = [], []
    async def discover(_):
        discoveries.append(1)
        return setup if len(discoveries) == 1 else updated
    def handler(req):
        calls.append(str(req.url))
        if len(calls) == 1:
            return httpx.Response(400, json={'error': 'version_unsupported'})
        return httpx.Response(200, json={'excluded_tasks': [{'task': 'New restriction'}]})
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        old_sid = s.sid
        result = await s.task_coverage()
        assert s.sid != old_sid and result['excluded_tasks'][0]['task'] == 'New restriction'
        assert calls == ['https://example.com/tasks', 'https://example.com/new-tasks']
        assert s.selected_version == '1.1'


@run_async
async def test_explicit_continue_after_no_response_only_for_current_session(setup, monkeypatch):
    calls = []
    def handler(req):
        calls.append(req)
        if req.url.path == '/tasks':
            raise httpx.ConnectError('offline', request=req)
        if req.url.path == '/ended':
            return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(200, json={})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        with pytest.raises(ValueError):
            s.continue_without_task_coverage()
        with pytest.raises(ProtocolError) as exc:
            await s.task_coverage()
        assert exc.value.code == 'coverage_unavailable'
        with pytest.raises(ProtocolError):
            await s.request('GET', 'https://example.com/read', authorize_url=lambda _: True)
        s.continue_without_task_coverage()
        await s.request('GET', 'https://example.com/read', authorize_url=lambda _: True)
        with pytest.raises(ValueError):
            s.continue_without_task_coverage()
        with pytest.raises(ProtocolError):
            await s.request('GET', 'https://example.com/ended', authorize_url=lambda _: True)
        with pytest.raises(ValueError):
            s.continue_without_task_coverage()


@run_async
async def test_cannot_bypass_malformed_rate_limited_or_fetched_coverage(setup, monkeypatch):
    cases = [httpx.Response(200, content=b'bad json'), httpx.Response(429),
             httpx.Response(200, json={'excluded_tasks': [{'task': 'Do not do this'}]})]
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: cases.pop(0))))
    async with session() as s:
        for _ in range(2):
            with pytest.raises(ProtocolError):
                await s.task_coverage()
            with pytest.raises(ValueError):
                s.continue_without_task_coverage()
        assert (await s.task_coverage())['excluded_tasks'][0]['task'] == 'Do not do this'
        with pytest.raises(ValueError):
            s.continue_without_task_coverage()


@run_async
async def test_lookup_failure_and_non_public_coverage_are_distinct(setup, monkeypatch):
    import socket
    import poppy_agent

    monkeypatch.setattr(module, '_assert_safe_url', poppy_agent._assert_safe_url)
    loop = asyncio.get_running_loop()
    async def lookup_failed(*args, **kwargs):
        raise socket.gaierror(socket.EAI_AGAIN, 'temporarily unavailable')
    async def private_address(*args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, '', ('127.0.0.1', 443))]
    async with session() as s:
        monkeypatch.setattr(loop, 'getaddrinfo', lookup_failed)
        with pytest.raises(ProtocolError) as exc:
            await s.task_coverage()
        assert exc.value.code == 'coverage_unavailable'
        s.continue_without_task_coverage()
    async with session() as s:
        monkeypatch.setattr(loop, 'getaddrinfo', private_address)
        with pytest.raises(poppy_agent.DiscoveryError) as exc:
            await s.task_coverage()
        assert exc.value.code == 'unsafe_address'
        with pytest.raises(ValueError):
            s.continue_without_task_coverage()
