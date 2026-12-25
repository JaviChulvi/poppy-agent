import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent
from poppy_agent.conversation import OutcomeUnknown, SignedOutConversation, Signer


def test_conversation_operation_user_consent_and_retry(monkeypatch):
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    operation = {'operation_id': 'op_1', 'revision': 'rev_1', 'terms': {'amount': '70'}, 'summary': 'Pay 70', 'expires_at': expiry}
    requests, reads = [], []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url):
        pass
    async def handler(request):
        if request.method == 'GET':
            reads.append(True)
            if len(reads) == 1:
                return httpx.Response(200, json={'conversation_id': 'conv', 'cursor': 'auth', 'has_more': False,
                    'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent', 'events': [
                        {'id': 'auth', 'type': 'authorization', 'created_at': '2026-01-01T00:00:00Z',
                         'error': 'account_required', 'scope': 'account'}]})
            return httpx.Response(200, json={'conversation_id': 'conv', 'cursor': 'evt_2', 'has_more': False,
                'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent', 'events': [
                    {'id': 'evt_2', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                     'message': {'id': 'msg_2', 'role': 'company', 'author': {'type': 'agent'},
                        'extensions': {'operations': {'declined': {'operation_id': 'op_1', 'revision': 'rev_1'}}}}}]})
        body = json.loads(request.content)
        requests.append(body)
        assert request.headers['poppy-extensions'] == '"operations";v="3"'
        if len(requests) == 2:
            raise httpx.ReadTimeout('unknown')
        events = []
        if len(requests) == 1:
            events = [{'id': 'evt_1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                       'message': {'id': 'msg_1', 'role': 'company', 'author': {'type': 'agent'},
                                   'extensions': {'operations': {'operation': operation}}}}]
        return httpx.Response(201 if len(requests) == 1 else 202, json={
            'conversation_id': 'conv', 'cursor': 'evt_1', 'events': events, 'has_more': False,
            'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            await conv.send('Exchange', wait=0)
            assert conv.pending_operation() is None
            conv.acknowledge_events()
            preview = conv.pending_operation()
            assert preview['company'] == 'Example' and preview['terms'] == {'amount': '70'}
            preview['terms']['amount'] = '0'
            assert conv.pending_operation()['terms']['amount'] == '70'
            with pytest.raises(ValueError):
                await conv.approve_operation('op_1', 'wrong', authorize=lambda _: True)
            with pytest.raises(ValueError):
                await conv.approve_operation('op_1', 'rev_1', authorize=lambda _: False)
            with pytest.raises(OutcomeUnknown):
                await conv.approve_operation('op_1', 'rev_1', authorize=lambda p: p['terms']['amount'] == '70', wait=0)
            assert conv.pending_operation() is None
            await conv.read_events(wait=0); conv.acknowledge_events()
            import poppy_agent.conversation as conversation_module
            class Later(datetime):
                @classmethod
                def now(cls, tz=None):
                    return datetime.now(tz) + timedelta(hours=2)
            monkeypatch.setattr(conversation_module, 'datetime', Later)
            await conv.retry_operation()
            assert requests[1] == requests[2]
            assert requests[1]['message']['extensions']['operations']['approval']['approver'] == 'user'
            conv.acknowledge_events()
            assert conv._uncertain_operations
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert not conv._uncertain_operations
    asyncio.run(run())


def test_operation_revision_pages_and_uncertain_decline(monkeypatch):
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    requests, pages = [], []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url):
        pass
    def event(n, revision=None, *, declined=None):
        content = {'declined': {'operation_id': 'op', 'revision': declined}} if declined else {'operation': {
            'operation_id': 'op', 'revision': revision, 'terms': {'amount': '70'}, 'expires_at': expiry}}
        return {'id': 'evt_' + str(n), 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                'message': {'id': 'msg_' + str(n), 'role': 'company', 'author': {'type': 'agent'},
                            'extensions': {'operations': content}}}
    def page(events, **fields):
        return dict({'conversation_id': 'conv', 'cursor': events[-1]['id'] if events else 'evt_1', 'events': events,
                     'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'}, **fields)
    async def handler(request):
        requests.append(request)
        if request.method == 'POST' and len(requests) > 1:
            raise httpx.ReadTimeout('unknown')
        return httpx.Response(201 if len(requests) == 1 else 200, json=pages.pop(0))
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            pages.append(page([event(1, 'A')], has_more=True))
            await conv.send('Exchange', wait=0)
            assert conv.pending_operation() is None
            conv.acknowledge_events()
            pages.append(page([event(2, 'B')]))
            await conv.read_events(wait=0)
            conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'B'
            pages.append(page([event(3, 'A')]))
            await conv.read_events(wait=0)
            conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'B'
            with pytest.raises(ValueError):
                await conv.approve_operation('op', 'A', authorize=lambda _: True)
            pages.append(page([event(4, 'C'), event(5, 'bad')]))
            pages[-1]['events'][1]['message']['extensions']['operations']['operation']['terms'] = []
            from poppy_agent.conversation import ProtocolError
            with pytest.raises(ProtocolError):
                await conv.read_events(wait=0)
            assert conv.pending_operation() is None
            pages.append(page([event(7, 'B')]))
            await conv.read_events(wait=0)
            conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'B'
            old_cursor = conv.cursor
            pages.append(page([event(8, 'C')]))
            await conv.read_events(wait=0)
            conv.discard_pending_events()
            conv.cursor = old_cursor
            assert conv.pending_operation() is None
            pages.append(page([event(8, 'C')]))
            await conv.read_events(wait=0)
            conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'C'
            with pytest.raises(ValueError):
                await conv.approve_operation('op', 'B', authorize=lambda _: True)
            with pytest.raises(OutcomeUnknown):
                await conv.approve_operation('op', 'C', authorize=lambda _: True, wait=0)
            pages.append(page([event(9, declined='other')]))
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert conv._uncertain_operations and conv.uncertain_message_id
            old_cursor = conv.cursor
            pages.append(page([event(6, declined='C')]))
            await conv.read_events(wait=0); conv.discard_pending_events(); conv.cursor = old_cursor
            assert conv._uncertain_operations and conv.uncertain_message_id
            pages.append(page([event(6, declined='C')]))
            await conv.read_events(wait=0); conv.acknowledge_events()
            with pytest.raises(ValueError, match='No uncertain'):
                await conv.retry_operation()
            assert not conv._uncertain_operations and conv.uncertain_message_id is None
            pages.append(page([event(10, 'D')]))
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'D'
    asyncio.run(run())


def test_operations_require_opt_in_and_are_not_declared_for_direct(monkeypatch):
    headers = []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url):
        pass
    async def handler(request):
        headers.append(request.headers.get('poppy-extensions'))
        return httpx.Response(201, json={'conversation_id': 'conv', 'cursor': None, 'events': [],
            'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        args = {'client_id': 'https://agent.example/id', 'pairwise_user_id': 'user', 'signer': signer}
        async with SignedOutConversation('example.com', **args) as conv:
            await conv.send('Hello', wait=0)
        async with SignedOutConversation('example.com', enable_operations=True, **args) as conv:
            await conv.start_direct('parent', text='Hello', wait=0)
        assert headers == [None, None]
    asyncio.run(run())


def test_accepted_operation_survives_discard_and_new_revision_is_reviewable(monkeypatch):
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    def event(n, revision, expires=expiry):
        return {'id': 'event_' + str(n), 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                'message': {'id': 'msg_' + str(n), 'role': 'company', 'author': {'type': 'agent'},
                            'extensions': {'operations': {'operation': {'operation_id': 'op', 'revision': revision,
                                'terms': {'amount': n}, 'expires_at': expires}}}}}
    def page(events, cursor):
        return {'conversation_id': 'conv', 'cursor': cursor, 'events': events, 'has_more': False,
                'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'}
    replies = [page([event(1, 'A')], 'event_1'), page([], 'event_2'),
               page([], 'event_2'), page([event(3, 'B')], 'event_3'),
               page([event(4, 'C', (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat())], 'event_4')]
    requests = []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def handler(request):
        requests.append(request)
        return httpx.Response(201 if len(requests) == 1 else (202 if request.method == 'POST' else 200), json=replies.pop(0))
    async def safe(url): pass
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            await conv.send('Request', wait=0); conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'A'
            old_cursor = conv.cursor
            await conv.approve_operation('op', 'A', authorize=lambda _: True, wait=0)
            conv.discard_pending_events(); conv.cursor = old_cursor
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert conv.pending_operation() is None
            with pytest.raises(ValueError):
                await conv.approve_operation('op', 'A', authorize=lambda _: pytest.fail('must not ask'))
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert conv.pending_operation()['revision'] == 'B'
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert conv.pending_operation() is None
        assert len([request for request in requests if request.method == 'POST']) == 2
    asyncio.run(run())


def test_operation_metadata_is_bounded_and_hashes_terms(monkeypatch):
    import poppy_agent.conversation as module
    monkeypatch.setattr(module, '_MAX_OPERATION_REVISIONS', 3)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    conv = SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True)
    conv.endpoint, conv.conversation_id, conv.issuer, conv.user_id, conv.sid = 'https://example.com', 'conv', 'issuer', 'user', 'sid'
    conv.company = SimpleNamespace(document={'organization': {'name': 'Example'}})
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    def proposed(revision):
        return {'extensions': {'operations': {'operation': {'operation_id': 'op', 'revision': revision,
                    'terms': {'large': 'x' * 10000}, 'expires_at': expiry}}}}
    conv._capture_operation(proposed('a'))
    terms_hash, context_hash = conv._operation_revisions[('op', 'a')]
    assert len(terms_hash) == len(context_hash) == 32
    for revision in ('b', 'c'):
        conv._capture_operation({'extensions': {'operations': {'declined': {'operation_id': 'op', 'revision': revision}}}})
    with pytest.raises(module.ProtocolError, match='limit'):
        conv._capture_operation(proposed('d'))
    with pytest.raises(module.ProtocolError, match='limit'):
        conv._capture_operation({'extensions': {'operations': {'declined': {'operation_id': 'op', 'revision': 'e'}}}})
    assert len(conv._operation_revisions.keys() | conv._completed_operations) == 3


def test_authorization_continuation_and_rejected_direct_start(monkeypatch):
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    def proposal(n, op):
        return {'id': f'evt_{n}', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                'message': {'id': f'msg_{n}', 'role': 'company', 'author': {'type': 'agent'},
                            'extensions': {'operations': {'operation': {'operation_id': op, 'revision': 'r',
                                'terms': {'amount': n}, 'expires_at': expiry}}}}}
    authorization = {'id': 'auth', 'type': 'authorization', 'created_at': '2026-01-01T00:00:00Z',
                     'error': 'account_required', 'scope': 'account'}
    pages = [[proposal(1, 'old'), authorization], [proposal(2, 'old')], [proposal(3, 'new')], []]
    requests = []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url): pass
    async def handler(request):
        requests.append(request)
        events = pages.pop(0)
        return httpx.Response(201 if len(requests) == 1 else (202 if request.method == 'POST' else 200), json={
            'conversation_id': 'conv', 'cursor': f'cursor_{len(requests)}', 'events': events,
            'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            await conv.send('First task', wait=0); conv.acknowledge_events()
            assert conv.pending_operation() is None
            with pytest.raises(ValueError, match='new instance'):
                await conv.start_direct('parent', text='Hello', wait=0)
            await conv.send_user('Continue signed out', wait=0); conv.acknowledge_events()
            assert conv.pending_operation() is None
            await conv.read_events(wait=0); conv.acknowledge_events()
            assert conv.pending_operation()['operation_id'] == 'new'
            await conv.approve_operation('new', 'r', authorize=lambda _: True, wait=0)
            assert all(r.headers.get('poppy-extensions') == '"operations";v="3"' for r in requests)
    asyncio.run(run())


def test_approval_expiring_during_preflight_is_not_retryable(monkeypatch):
    import poppy_agent.conversation as module
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    operation = {'operation_id': 'op', 'revision': 'r', 'terms': {}, 'expires_at': expiry}
    calls = []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url):
        if calls:
            class Later(datetime):
                @classmethod
                def now(cls, tz=None): return datetime.now(tz) + timedelta(hours=2)
            monkeypatch.setattr(module, 'datetime', Later)
    async def handler(request):
        calls.append(request)
        return httpx.Response(201, json={'conversation_id': 'conv', 'cursor': 'evt', 'has_more': False,
            'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent', 'events': [
                {'id': 'evt', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                 'message': {'id': 'msg', 'role': 'company', 'author': {'type': 'agent'},
                             'extensions': {'operations': {'operation': operation}}}}]})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            await conv.send('Task', wait=0); conv.acknowledge_events()
            with pytest.raises(ValueError, match='expired'):
                await conv.approve_operation('op', 'r', authorize=lambda _: True, wait=0)
            with pytest.raises(ValueError, match='No uncertain'):
                await conv.retry_operation()
            assert len(calls) == 1
    asyncio.run(run())


def test_operation_approval_binds_original_task_and_coverage(monkeypatch):
    import poppy_agent.session as sessions
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    exclusions = [{'task': 'Close account'}]
    posts = []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'tasks': {'endpoint': 'https://example.com/tasks'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url): pass
    async def handler(request):
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': exclusions})
        posts.append(json.loads(request.content))
        if len(posts) == 2:
            raise httpx.ReadTimeout('unknown')
        events = []
        if len(posts) == 1:
            events = [{'id': 'evt', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                       'message': {'id': 'msg', 'role': 'company', 'author': {'type': 'agent'},
                           'extensions': {'operations': {'operation': {'operation_id': 'op', 'revision': 'r',
                               'terms': {'action': 'transfer'}, 'expires_at': expiry}}}}}]
        return httpx.Response(201 if len(posts) == 1 else 202, json={'conversation_id': 'conv', 'cursor': 'evt',
            'events': events, 'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            await conv.task_coverage()
            conv.approve_task_coverage(lambda _: True, task='Transfer funds')
            await conv.send('Transfer funds', wait=0); conv.acknowledge_events()
            preview = conv.pending_operation()
            assert preview['task'] == 'Transfer funds' and preview['coverage']['excluded_tasks'] == exclusions
            preview['coverage']['excluded_tasks'].clear()
            assert conv.pending_operation()['coverage']['excluded_tasks'] == exclusions
            conv.approve_task_coverage(lambda _: True, task='Another task')
            assert conv.pending_operation() is None
            conv.approve_task_coverage(lambda _: True, task='Transfer funds')
            await conv.task_coverage()
            assert conv.pending_operation() is None
            conv.approve_task_coverage(lambda _: True, task='Transfer funds')
            exclusions.append({'task': 'Transfer'})
            await conv.task_coverage()
            conv.approve_task_coverage(lambda _: True, task='Transfer funds')
            assert conv.pending_operation() is None
            exclusions.pop()
            await conv.task_coverage()
            conv.approve_task_coverage(lambda _: True, task='Transfer funds')
            with pytest.raises(OutcomeUnknown):
                await conv.approve_operation('op', 'r', authorize=lambda p: p['task'] == 'Transfer funds' and p['coverage']['excluded_tasks'] == exclusions, wait=0)
            conv.approve_task_coverage(lambda _: True, task='Another task')
            with pytest.raises(Exception, match='host review'):
                await conv.retry_operation()
            conv.approve_task_coverage(lambda _: True, task='Transfer funds')
            await conv.retry_operation()
            assert posts[1] == posts[2]
    asyncio.run(run())


def test_operations_poppy_extensions_constant_across_tasks_and_rotates_sid_on_mode_change(monkeypatch):
    import base64

    import poppy_agent.oauth as oauth
    import poppy_agent.session as sessions
    from poppy_agent.oauth import Tokens

    seen = []
    def jwt_sid(request):
        payload = request.headers['poppy-session'].split('.')[1]
        return json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))['sid']

    async def discover(domain):
        return SimpleNamespace(identifier='https://issuer.example', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'tasks': {'endpoint': 'https://example.com/tasks'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url): pass
    async def resource(*args, **kwargs): return None
    async def handler(request):
        seen.append((request.url.path, jwt_sid(request), request.headers.get('poppy-extensions')))
        if request.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': []})
        return httpx.Response(201 if request.url.path == '/conversations' else 200, json={
            'conversation_id': 'conv', 'cursor': 'c1', 'events': [],
            'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(oauth, '_resource_for_server', resource)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        args = {'client_id': 'https://agent.example/id', 'pairwise_user_id': 'user', 'signer': signer}
        # 1. tasks + send share sid and both declare operations v3; attach_account keeps sid and extension.
        async with SignedOutConversation('example.com', enable_operations=True, **args) as conv:
            with pytest.raises(AttributeError):
                conv.enable_operations = False
            await conv.task_coverage()
            await conv.send('Hello', wait=0)
            sid_before = conv.sid
            token = Tokens('tok', 'Bearer', 'ref', frozenset({'orders:read'}), None,
                           issuer='https://issuer.example', client_id='https://agent.example/id', user_id='user')
            await conv.attach_account(token, account_key='acct', required_scopes={'orders:read'}, authorize_account=lambda *_: True)
            assert conv.sid == sid_before
            await conv.read_events(wait=0)
        # 2. tasks + start_direct rotates sid before direct coverage and send.
        async with SignedOutConversation('example.com', enable_operations=True, **args) as conv:
            await conv.task_coverage()
            sid_before = conv.sid
            await conv.start_direct('parent', text='Hello', wait=0)
            assert conv.sid != sid_before
        # 3. enable_operations=False keeps the same sid on attach_account.
        async with SignedOutConversation('example.com', enable_operations=False, **args) as conv:
            await conv.send('Hello', wait=0)
            sid_before = conv.sid
            token = Tokens('tok', 'Bearer', 'ref', frozenset({'orders:read'}), None,
                           issuer='https://issuer.example', client_id='https://agent.example/id', user_id='user')
            await conv.attach_account(token, account_key='acct', required_scopes={'orders:read'}, authorize_account=lambda *_: True)
            assert conv.sid == sid_before
    asyncio.run(run())

    by_sid = {}
    for _path, sid, ext in seen:
        by_sid.setdefault(sid, set()).add(ext)
    assert all(len(exts) == 1 for exts in by_sid.values())
    assert seen[0][0] == '/tasks' and seen[0][2] == '"operations";v="3"'
    assert seen[1][0] == '/conversations' and seen[1][1] == seen[0][1] and seen[1][2] == '"operations";v="3"'
    assert seen[2][0] == '/conversations/conv/events' and seen[2][1] == seen[0][1] and seen[2][2] == '"operations";v="3"'
    # start_direct rotates sid and drops operations v3
    assert seen[3][0] == '/tasks' and seen[3][2] == '"operations";v="3"'
    assert seen[4][0] == '/tasks' and seen[4][1] != seen[3][1] and seen[4][2] is None


def test_failed_coverage_blocks_checkpoint_restoration_on_used_sid(monkeypatch):
    import poppy_agent.session as sessions
    from poppy_agent.conversation import ProtocolError

    async def discover(domain):
        return SimpleNamespace(identifier='https://issuer.example', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'tasks': {'endpoint': 'https://example.com/tasks'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url): pass
    async def handler(request):
        return httpx.Response(500, json={'error': 'server_error'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_assert_safe_url', safe)
    monkeypatch.setattr(sessions, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    checkpoint = {'version': 2, 'domain': 'example.com', 'client_id': 'https://agent.example/id',
                  'issuer': 'https://issuer.example', 'endpoint': 'https://example.com/conversations',
                  'user_id': 'user', 'account_key': None, 'conversation_id': 'conv', 'cursor': 'c1',
                  'protocol_version': '1.0'}
    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer, enable_operations=True) as conv:
            with pytest.raises(ProtocolError):
                await conv.task_coverage()
            with pytest.raises(ValueError, match='fresh signed-out session'):
                conv.resume_checkpoint(checkpoint)
    asyncio.run(run())
