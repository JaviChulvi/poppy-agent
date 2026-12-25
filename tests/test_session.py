import asyncio
import functools
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.session as module
from poppy_agent import DiscoveryError
from poppy_agent.conversation import ProtocolError, Signer
from poppy_agent.session import SignedOutSession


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

@run_async
async def test_read_skill_verified_private_snapshot_and_clean_redirect(setup, monkeypatch):
    import hashlib
    body = b'---\nname: find\ndescription: Find jobs\n---\nFind jobs.'
    digest = 'sha256:' + hashlib.sha256(body).hexdigest()
    seen = []
    entry = {'name': 'find', 'type': 'skill-md', 'url': '/skills/find', 'description': 'Find jobs', 'digest': digest}
    def handler(request):
        seen.append(request)
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'skill_index': {'$schema': 'https://schemas.agentskills.io/discovery/0.2.0/schema.json', 'skills': [entry]}})
        assert 'poppy-session' not in request.headers and 'authorization' not in request.headers and 'cookie' not in request.headers
        if request.url.path == '/skills/find':
            return httpx.Response(302, headers={'location': 'https://cdn.example/file', 'set-cookie': 'secret=bad'})
        return httpx.Response(200, content=body)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session(authorize_destination=lambda url: url == 'https://cdn.example/file') as s:
        coverage = await s.task_coverage()
        coverage['skill_index']['skills'][0]['url'] = 'https://attacker.example/'
        assert await s.read_skill('find') == body.decode()
        assert [str(r.url) for r in seen[1:]] == ['https://example.com/skills/find', 'https://cdn.example/file']
        s.sid = 'changed'
        with pytest.raises(ValueError, match='coverage'): await s.read_skill('find')


@run_async
async def test_read_skill_rejects_ambiguity_digest_limits_and_failed_refetch(setup, monkeypatch):
    import hashlib
    content = b'valid'
    entry = {'name': 'find', 'type': 'skill-md', 'url': '/skill', 'description': 'Find', 'digest': 'sha256:' + hashlib.sha256(content).hexdigest()}
    state = {'entries': [entry], 'body': content, 'status': 200}
    def handler(request):
        if request.url.path == '/tasks':
            return httpx.Response(state['status'], json={'skill_index': {'$schema': 'https://schemas.agentskills.io/discovery/0.2.0/schema.json', 'skills': state['entries']}})
        return httpx.Response(200, content=state['body'])
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        assert await s.read_skill('find') == 'valid'
        state['body'] = b'wrong'
        with pytest.raises(ValueError, match='digest'): await s.read_skill('find')
        state['body'] = b'x' * 16385
        with pytest.raises(ValueError, match='large'): await s.read_skill('find')
        state['entries'] = [entry, dict(entry, type='archive')]
        await s.task_coverage()
        with pytest.raises(ValueError, match='ambiguous'): await s.read_skill('find')
        state['status'] = 500
        with pytest.raises(ProtocolError): await s.task_coverage()
        with pytest.raises(ValueError, match='coverage'): await s.read_skill('find')

@run_async
async def test_skill_denied_redirect_and_compression(setup, monkeypatch):
    import hashlib
    entry = {'name': 'find', 'type': 'skill-md', 'url': '/skill', 'description': 'Find', 'digest': 'sha256:' + hashlib.sha256(b'yes').hexdigest()}
    state = {'redirect': True}
    seen = []
    def handler(request):
        seen.append(str(request.url))
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'skill_index': {'$schema': 'https://schemas.agentskills.io/discovery/0.2.0/schema.json', 'skills': [entry]}})
        if state['redirect']:
            return httpx.Response(302, headers={'location': 'https://other.example/skill'})
        return httpx.Response(200, headers={'content-encoding': 'gzip'}, content=__import__('gzip').compress(b'yes'))
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        with pytest.raises(ValueError, match='not authorized'): await s.read_skill('find')
        assert 'https://other.example/skill' not in seen
        state['redirect'] = False
        with pytest.raises(ValueError, match='Compressed'): await s.read_skill('find')


@run_async
async def test_skill_rejects_coverage_changed_during_fetch(setup, monkeypatch):
    import hashlib
    entry = {'name': 'find', 'type': 'skill-md', 'url': '/skill', 'description': 'Find', 'digest': 'sha256:' + hashlib.sha256(b'yes').hexdigest()}
    started, release = asyncio.Event(), asyncio.Event()
    async def handler(request):
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'skill_index': {'$schema': 'https://schemas.agentskills.io/discovery/0.2.0/schema.json', 'skills': [entry]}})
        started.set()
        await release.wait()
        return httpx.Response(200, content=b'yes')
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        pending = asyncio.create_task(s.read_skill('find'))
        await started.wait()
        await s.task_coverage()
        release.set()
        with pytest.raises(ValueError, match='changed'): await pending

@run_async
async def test_skill_available_after_coverage_recovers_session(setup, monkeypatch):
    import hashlib
    entry = {'name': 'find', 'type': 'skill-md', 'url': '/skill', 'description': 'Find', 'digest': 'sha256:' + hashlib.sha256(b'yes').hexdigest()}
    count = 0
    def handler(request):
        nonlocal count
        if request.url.path == '/tasks':
            count += 1
            if count == 1: return httpx.Response(400, json={'error': 'session_ended'})
            return httpx.Response(200, json={'skill_index': {'$schema': 'https://schemas.agentskills.io/discovery/0.2.0/schema.json', 'skills': [entry]}})
        return httpx.Response(200, content=b'yes')
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        old = s.sid
        await s.task_coverage()
        assert s.sid != old and await s.read_skill('find') == 'yes'

@run_async
async def test_skill_429_cools_down_origin(setup, monkeypatch):
    import hashlib
    entry = {'name': 'find', 'type': 'skill-md', 'url': '/skill', 'description': 'Find', 'digest': 'sha256:' + hashlib.sha256(b'yes').hexdigest()}
    calls = []
    def handler(request):
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'skill_index': {'$schema': 'https://schemas.agentskills.io/discovery/0.2.0/schema.json', 'skills': [entry]}})
        return httpx.Response(429, headers={'retry-after': '12'})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(module, '_rate_limited', lambda url, delay=None: calls.append((url, delay)) or (delay or 0))
    async with session() as s:
        await s.task_coverage()
        with pytest.raises(module.RetryLater) as exc: await s.read_skill('find')
        assert exc.value.retry_after == 12
        assert calls[-1] == ('https://example.com', 12)


@run_async
async def test_task_alternatives_keep_user_https_links_and_only_advertised_apis(setup, monkeypatch):
    setup.document['apis'].append({'type': 'openapi', 'url': 'https://example.com/schema.json'})
    references = [
        {'type': 'web', 'url': 'https://help.example:8443/change?from=account#step'},
        {'type': 'openapi', 'url': 'https://example.com/schema.json', 'operation_id': 'changePlan'},
        {'type': 'mcp', 'url': 'https://example.com/mcp', 'tool': 'change_plan'},
        {'type': 'mcp', 'url': 'https://other.example/mcp', 'tool': 'change_plan'},
        {'type': 'web', 'url': 'http://help.example/change'},
        {'type': 'web', 'url': 'https://user:secret@help.example/change'},
        {'type': 'web', 'url': 'https://help.example:99999/change'},
        {'type': 'web', 'url': 'https://help.example/\nchange'},
    ]
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={'excluded_tasks': [
            {'task': 'Change account', 'alternative': {'instructions': 'Use the help site.', 'references': references}},
            {'task': 'Cancel account', 'alternative': {'instructions': 'Call the company.', 'references': references[3:]}}]})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        coverage = await s.task_coverage()
        first, second = coverage['excluded_tasks']
        assert first['alternative']['instructions'] == 'Use the help site.'
        assert first['alternative']['references'] == references[:3]
        assert second['alternative'] == {'instructions': 'Call the company.', 'references': []}
        assert len(calls) == 1 and calls[0].url.path == '/tasks'


@run_async
async def test_feedback_authorized_uses_current_coverage_and_filters_alternative(setup, monkeypatch):
    setup.document['apis'].append({'type': 'openapi', 'url': 'https://example.com/schema.json'})
    seen, reviews = [], []
    def handler(request):
        seen.append(request)
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Close account'}], 'feedback': {'endpoint': 'https://example.com/feedback'}})
        return httpx.Response(200, json={'instructions': 'Open the help page.', 'references': [
            {'type': 'web', 'url': 'https://help.example:8443/page'},
            {'type': 'openapi', 'url': 'https://example.com/schema.json', 'operation_id': 'read'},
            {'type': 'mcp', 'url': 'https://evil.example/mcp', 'tool': 'bad'}]})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        coverage = await s.task_coverage()
        coverage['feedback']['endpoint'] = 'https://evil.example/'
        result = await s.send_feedback('  Find a store  ', '  No store lookup is available.  ',
            authorize_report=lambda *args: reviews.append(args) or True)
        assert reviews[0][:3] == ('https://example.com/feedback', 'Find a store', 'No store lookup is available.')
        assert reviews[0][3]['excluded_tasks'][0]['task'] == 'Close account'
        assert result['instructions'] == 'Open the help page.' and len(result['references']) == 2
        assert json.loads(seen[1].content) == {'task': 'Find a store', 'description': 'No store lookup is available.'}
        assert all(h not in seen[1].headers for h in ('cookie', 'authorization', 'dpop'))
        assert 'poppy-session' in seen[1].headers
        with pytest.raises(ValueError, match='already'): await s.send_feedback('find  a store', 'different', authorize_report=lambda *_: True)
        assert len(seen) == 2


@run_async
async def test_feedback_review_exclusion_and_absent_endpoint_fail_before_post(setup, monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={'excluded_tasks': [{'task': 'Close account'}], 'feedback': {'endpoint': 'https://example.com/feedback'}})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        with pytest.raises(ProtocolError): await s.send_feedback('Task', 'Description', authorize_report=lambda *_: True)
        await s.task_coverage()
        with pytest.raises(ValueError, match='Excluded'): await s.send_feedback(' close  account ', 'Description', authorize_report=lambda *_: True)
        from poppy_agent import FeedbackNotSent
        with pytest.raises(FeedbackNotSent, match='not authorized'): await s.send_feedback('Other', 'Description', authorize_report=lambda *_: False)
        assert len(calls) == 1


@pytest.mark.parametrize('outcome', ['timeout', 'server_error', 'malformed_accepted', 'unexpected_2xx'])
@run_async
async def test_feedback_uncertain_never_automatically_retries(setup, monkeypatch, outcome):
    from poppy_agent import FeedbackOutcomeUnknown
    calls = []
    def handler(request):
        calls.append(request)
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        if outcome == 'timeout': raise httpx.ReadTimeout('lost', request=request)
        if outcome == 'server_error': return httpx.Response(503)
        if outcome == 'unexpected_2xx': return httpx.Response(204)
        return httpx.Response(200, content=b'{')
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        with pytest.raises(FeedbackOutcomeUnknown): await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True)
        with pytest.raises(ValueError, match='already'): await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True)
        assert len(calls) == 2


@run_async
async def test_feedback_202_and_known_rejection(setup, monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        return httpx.Response(400) if len(calls) == 2 else httpx.Response(202)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        with pytest.raises(ProtocolError) as exc: await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True)
        assert exc.value.code == 'feedback_rejected'
        assert await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True) is None
        with pytest.raises(ValueError, match='already'): await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True)


@run_async
async def test_feedback_cross_host_and_429_never_replays(setup, monkeypatch):
    calls = []
    monkeypatch.setattr(module, '_rate_limited', lambda *args: args[1] if len(args) > 1 else 0)
    def handler(request):
        calls.append(request)
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://other.example/report'}})
        return httpx.Response(429, headers={'retry-after': '12'})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        with pytest.raises(ValueError, match='destination'): await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True)
        assert len(calls) == 1
    async with session(authorize_destination=lambda _: True) as s:
        await s.task_coverage()
        with pytest.raises(module.RetryLater) as exc: await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True)
        assert exc.value.retry_after == 12 and len(calls) == 3


@run_async
async def test_feedback_stale_review_cannot_dispatch(setup, monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        def approve(*_):
            s._feedback_coverage = None
            return True
        from poppy_agent import FeedbackNotSent
        with pytest.raises(FeedbackNotSent): await s.send_feedback('Find a shop', 'No shop found', authorize_report=approve)
        assert len(calls) == 1


@run_async
async def test_feedback_expired_during_review_is_provably_unsent(setup, monkeypatch):
    from poppy_agent import FeedbackNotSent
    calls = []
    def handler(request):
        calls.append(request)
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        return httpx.Response(202)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        def approve(*_):
            s.delegation.expires = 0
            return True
        with pytest.raises(FeedbackNotSent): await s.send_feedback('Find a shop', 'No shop found', authorize_report=approve)
        assert len(calls) == 1
        assert await s.send_feedback('Find a shop', 'No shop found', authorize_report=lambda *_: True) is None


@pytest.mark.parametrize('outcome', ['changed', 'same', 'different_issuer', 'discovery_error'])
@run_async
async def test_feedback_version_rejection_rediscovery_never_reposts(setup, monkeypatch, outcome):
    calls, discoveries, approvals = [], [], []
    def handler(request):
        calls.append((request.method, str(request.url)))
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        return httpx.Response(400, json={'error': 'version_unsupported'})
    async def discover(domain):
        discoveries.append(domain)
        if len(discoveries) == 1: return setup
        if outcome == 'discovery_error': raise OSError('offline')
        return SimpleNamespace(protocol_version='1.0' if outcome == 'same' else '1.1',
            organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
            identifier='https://other.example' if outcome == 'different_issuer' else setup.identifier, document=setup.document)
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        before = s.sid
        with pytest.raises(ProtocolError) as exc:
            await s.send_feedback('Find shop', 'No shop lookup', authorize_report=lambda *a: approvals.append(a) or True)
        assert exc.value.code == ('coverage_required' if outcome == 'changed' else 'feedback_rejected')
        assert len(discoveries) == 2 and len(approvals) == 1
        assert [method for method, _ in calls] == ['GET', 'POST']
        assert (s.sid != before) is (outcome == 'changed')
        assert s._feedback_coverage is None and not s._feedback_reports
        if outcome == 'changed':
            await s.task_coverage()
            assert len(approvals) == 1 and [method for method, _ in calls] == ['GET', 'POST', 'GET']


@run_async
async def test_feedback_definitive_rejection_survives_response_cleanup_failure(setup, monkeypatch):
    class FailingClose(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"error":"session_ended"}'
        async def aclose(self):
            raise httpx.ReadError('cleanup failed')
    def handler(request):
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        return httpx.Response(400, stream=FailingClose())
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session() as s:
        await s.task_coverage()
        before = s.sid
        with pytest.raises(ProtocolError) as exc:
            await s.send_feedback('Find shop', 'No shop lookup', authorize_report=lambda *_: True)
        assert exc.value.code == 'feedback_rejected' and s.sid == before and not s._feedback_reports


@run_async
async def test_feedback_version_rediscovery_uses_uncached_discovery_and_no_repost(setup, monkeypatch):
    import poppy_agent
    seen = []
    discoveries = 0
    def handler(request):
        nonlocal discoveries
        seen.append((request.method, request.url.path, request.headers.get('cache-control')))
        if request.url.path == '/.well-known/poppy.json':
            discoveries += 1
            return httpx.Response(200, json={'protocol_version': '1.0' if discoveries == 1 else '1.1',
                'organization': {'name': 'Example', 'domain': 'example.com'}, 'web': {},
                'tasks': {'endpoint': 'https://example.com/tasks'}})
        if request.url.path == '/.well-known/oauth-protected-resource': return httpx.Response(404)
        if request.url.path == '/tasks': return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        return httpx.Response(400, json={'error': 'version_unsupported'})
    def client(**kwargs): return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async def resolve(_): return ['93.184.216.34']
    monkeypatch.setattr(poppy_agent, '_safe_client', client)
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(module, '_safe_client', client)
    monkeypatch.setattr(module, 'discover_async', poppy_agent.discover_async)
    async with session() as s:
        await s.task_coverage()
        before = s.sid
        with pytest.raises(ProtocolError) as exc:
            await s.send_feedback('Find shop', 'No shop lookup', authorize_report=lambda *_: True)
        assert exc.value.code == 'coverage_required' and s.sid != before and s.selected_version == '1.1'
        await s.task_coverage()
    assert [(method, path) for method, path, _ in seen] == [
        ('GET', '/.well-known/poppy.json'), ('GET', '/.well-known/oauth-protected-resource'),
        ('GET', '/tasks'), ('POST', '/feedback'), ('GET', '/.well-known/poppy.json'),
        ('GET', '/.well-known/oauth-protected-resource'), ('GET', '/tasks')]
    assert all(cache == 'no-cache' for method, path, cache in seen if path.startswith('/.well-known/'))


@pytest.mark.parametrize('bad', ['', 'ucp', '"ucp";v=1', '"ucp";v="1", "ucp";v="2"', '"ucp";v="1",', 'bad\r\nheader'])
def test_session_rejects_malformed_extensions_header(bad):
    with pytest.raises(ValueError, match='Poppy-Extensions'):
        session(extensions=bad)


def test_parse_poppy_extensions_allows_rfc9651_parameter_spaces():
    assert module._parse_poppy_extensions('"ucp"; v="1"') == (('ucp', '1'),)
    assert module._parse_poppy_extensions('"ucp";  v="1", "operations"; v="3"') == (('ucp', '1'), ('operations', '3'))


@run_async
async def test_session_extensions_header_validation_and_consistency(setup, monkeypatch):
    with pytest.raises(ValueError, match='not advertised'):
        async with session(extensions='"ucp";v="1"'):
            pass
    setup.document['extensions'] = {'ucp': [{'version': '1'}]}
    seen = []
    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get('poppy-extensions')))
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        if request.url.path == '/page':
            return httpx.Response(200, headers={'content-type': 'text/html'}, text='<html><body>Hello</body></html>')
        if request.url.path == '/feedback':
            return httpx.Response(202)
        return httpx.Response(200, json={'ok': True})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session(extensions='"ucp";v="1"') as s:
        with pytest.raises(AttributeError):
            s.extensions = None
        await s.task_coverage()
        await s.request('GET', 'https://example.com/items', authorize_url=lambda _: True)
        await s.read_page('https://example.com/page', authorize_page=lambda _: True)
        await s.send_feedback('Find shop', 'Missing search', authorize_report=lambda *_: True)
    assert [(m, p) for m, p, _ in seen] == [('GET', '/tasks'), ('GET', '/items'), ('GET', '/page'), ('POST', '/feedback')]
    assert all(ext == '"ucp";v="1"' for _, _, ext in seen)


def test_extract_auth_challenge_handles_mixed_challenges_unquoted_and_case():
    headers = httpx.Headers([
        ('WWW-Authenticate', 'Basic realm="legacy, scope=wrong", scope="wrong"'),
        ('WWW-Authenticate', 'BEARER ERROR=insufficient_scope, Scope="orders:read", RESOURCE_METADATA="https://example.com/.well-known/oauth-protected-resource"'),
    ])
    assert module._extract_auth_challenge(headers) == (
        'insufficient_scope', 'orders:read', 'https://example.com/.well-known/oauth-protected-resource')
    mixed = httpx.Headers([('WWW-Authenticate', 'DPoP error="invalid_token", scope="dpop:read", Bearer error="insufficient_scope", scope="bearer:read"')])
    assert module._extract_auth_challenge(mixed, preferred_scheme='bearer') == ('insufficient_scope', 'bearer:read', None)
    assert module._extract_auth_challenge(mixed, preferred_scheme='dpop') == ('invalid_token', 'dpop:read', None)
    split_lines = httpx.Headers([
        ('WWW-Authenticate', 'Bearer error=insufficient_scope'),
        ('WWW-Authenticate', 'scope="orders:read", resource_metadata="https://example.com/meta"'),
    ])
    assert module._extract_auth_challenge(split_lines) == ('insufficient_scope', 'orders:read', 'https://example.com/meta')


@run_async
async def test_operator_signer_applies_to_all_session_requests_and_enforces_coverage(setup, monkeypatch):
    seen = []
    def op_sign(method, url, headers, body):
        comps = ['"@authority"', '"poppy-session"']
        if 'Authorization' in headers:
            comps.append('"authorization"')
        return {
            'Signature-Input': f'sig1=({" ".join(comps)});created=1700000000;tag="web-bot-auth"',
            'Signature': 'sig1=:AAAA:',
            'Signature-Agent': '"https://agent.example"',
        }
    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get('signature-input'), request.headers.get('signature'), request.headers.get('signature-agent')))
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'feedback': {'endpoint': 'https://example.com/feedback'}})
        if request.url.path == '/page':
            return httpx.Response(200, headers={'content-type': 'text/html'}, text='<html><body>Hi</body></html>')
        if request.url.path == '/feedback':
            return httpx.Response(202)
        return httpx.Response(200, json={'ok': True})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with session(operator_signer=op_sign) as s:
        await s.task_coverage()
        await s.request('GET', 'https://example.com/items', authorize_url=lambda _: True)
        await s.read_page('https://example.com/page', authorize_page=lambda _: True)
        await s.send_feedback('Find shop', 'Missing search', authorize_report=lambda *_: True)
    assert [(m, p) for m, p, *_ in seen] == [('GET', '/tasks'), ('GET', '/items'), ('GET', '/page'), ('POST', '/feedback')]
    assert all('"poppy-session"' in si and sig == 'sig1=:AAAA:' and sa == '"https://agent.example"' for _, _, si, sig, sa in seen)


@pytest.mark.parametrize('extra', [
    {'Signature-Input': 'sig1=("@authority");created=1', 'Signature': 'sig1=:AAAA:'},
    {'Signature-Input': 'sig1=("@authority");tag="x, sig2=(\\"poppy-session\\")"', 'Signature': 'sig1=:AAAA:, sig2=:BBBB:'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization");created=1', 'Signature': 'sig2=:AAAA:'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization"), sig2=("@authority")', 'Signature': 'sig1=:AAAA:'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization"), sig1=("@authority")', 'Signature': 'sig1=:AAAA:'},
    {'Signature-Input': 'sig1=("poppy-session";req "authorization");created=1', 'Signature': 'sig1=:AAAA:'},
    {'Signature-Input': 'sig1=("poppy-session";tr "authorization");created=1', 'Signature': 'sig1=:AAAA:'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization");created=1', 'Signature': 'sig1=:x:'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization");created=1', 'Signature': 'sig1=::'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization");created=1', 'Signature': 'sig1=:AAAA:', 'Authorization': 'Bearer evil'},
    {'Signature-Input': 'sig1=("poppy-session" "authorization");created=1'},
])
def test_operator_signer_rejects_invalid_or_spoofed_headers(extra):
    headers = {'Poppy-Session': 'jwt', 'Authorization': 'Bearer tok'}
    with pytest.raises(ValueError):
        module._sign_operator_request(lambda *_: extra, 'GET', 'https://example.com/x', headers)
    # Missing authorization coverage when Authorization is present
    with pytest.raises(ValueError, match='authorization'):
        module._sign_operator_request(
            lambda *_: {'Signature-Input': 'sig1=("poppy-session");created=1', 'Signature': 'sig1=:AAAA:'},
            'GET', 'https://example.com/x', headers,
        )
    # Valid ;bs parameter on request header component is accepted
    ok_headers = dict(headers)
    module._sign_operator_request(
        lambda *_: {'Signature-Input': 'sig1=("poppy-session";bs "authorization");created=1', 'Signature': 'sig1=:AAAA:'},
        'GET', 'https://example.com/x', ok_headers,
    )
    assert ok_headers['Signature'] == 'sig1=:AAAA:'
