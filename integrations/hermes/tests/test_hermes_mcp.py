import json
from types import SimpleNamespace

import pytest


def test_host_exposes_coverage_and_requires_operator_binding(monkeypatch):
    import poppy_hermes.mcp as module

    from poppy_agent.mcp import MCPClient as ActualClient
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setattr(module, '_identity', lambda *a, **kw: ('client', 'signer', 'pairwise', None))
    endpoint = 'https://example.com/mcp'
    class Session:
        def __init__(self, *a, **kw):
            self.sid = 'sid'
            self.domain = a[0]
            self.company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {'excluded_tasks': [{'task': 'Close account'}], 'skill_index': {'skills': [{'name': 'guide'}]}}
    class Client(ActualClient):
        calls = 0
        async def connect(self): self.version, self._ready = '2025-11-25', True
        async def list_tools(self, *, cursor=None):
            self.tools['business_info'] = {'name': 'business_info'}
            self.tools['purchase'] = {'name': 'purchase', 'operator_bound': True}
            return {'tools': list(self.tools.values()), 'next_cursor': None}
        async def _exchange(self, method, params, **kwargs):
            self.calls += 1
            return ({'content': [{'type': 'text', 'text': 'info'}]}, {})
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'MCPClient', Client)
    host = module.MCPHost()
    result = host.call('prepare', domain='example.com', task='Find business details')
    assert result['task_coverage']['excluded_tasks'][0]['task'] == 'Close account'
    assert 'prepare_skills' in result['skill_guidance'] and 'differ between sessions' in result['skill_guidance']
    handle = result['session']
    listing = host.call('list', session=handle)
    assert listing['operator_bound_indices'] == []
    denied = host.call('call', session=handle, name='business_info', arguments={})
    assert denied['error'] == 'mcp_tool_not_authorized_locally'
    assert host.sessions[handle][1].calls == 0
    monkeypatch.setenv('POPPY_MCP_READ_ONLY', json.dumps({'example.com': {endpoint: ['business_info']}}))
    listing = host.call('list', session=handle)
    assert listing['operator_bound_indices'] == [0]
    assert host.call('call', session=handle, name='business_info', arguments={})['result']['content'][0]['text'] == 'info'
    monkeypatch.setenv('POPPY_MCP_READ_ONLY', '{}')
    assert host.call('call', session=handle, name='business_info', arguments={})['error'] == 'mcp_tool_not_authorized_locally'
    assert host.sessions[handle][1].calls == 1
    assert host.call('discard', session=handle)['success']


def test_skill_routing_hint_does_not_overflow_coverage(monkeypatch):
    import poppy_hermes.mcp as module
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setattr(module, '_identity', lambda *a, **kw: ('client', 'signer', 'pairwise', None))
    class Session:
        def __init__(self, *a, **kw):
            self.company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]})
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {'skill_index': {'skills': []}, 'text': 'x' * 29450}
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'MCPClient', lambda *a, **kw: object())
    host = module.MCPHost()
    result = host.call('prepare', domain='example.com', task='test')
    assert result['success'] and len(json.dumps(result, ensure_ascii=True)) <= 30000
    assert 'skill_guidance' not in result


def test_near_limit_tool_page_preserves_original_payload(monkeypatch):
    import poppy_hermes.mcp as module
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    host = module.MCPHost()
    class Client:
        version = '2025-11-25'
        endpoint = 'https://example.com/mcp'
        def authorize_tool(self, *args): return True
        async def list_tools(self, *, cursor=None):
            return {'tools': [{'name': 'read', 'description': 'x' * 29700}], 'next_cursor': None}
    host.sessions['handle'] = (SimpleNamespace(domain='example.com'), Client(), host._scope_key(), module._remote_policy_key('POPPY_API_DESTINATIONS'))
    result = host.call('list', session='handle')
    assert result == {'success': True, 'tools': [{'name': 'read', 'description': 'x' * 29700}],
                      'next_cursor': None, 'protocol_version': '2025-11-25'}
    assert len(json.dumps(result, ensure_ascii=True)) <= 30000


def test_discard_keeps_session_after_failed_remote_close(monkeypatch):
    import poppy_hermes.mcp as module

    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    host = module.MCPHost()
    class Session:
        closed = False
        async def __aexit__(self, *args): self.closed = True
    class Client:
        attempts = 0
        async def close(self):
            self.attempts += 1
            if self.attempts == 1: raise ProtocolError('temporary failure')
    current, client = Session(), Client()
    host.sessions['handle'] = (current, client, host._scope_key(), module._remote_policy_key('POPPY_API_DESTINATIONS'))
    assert not host.call('discard', session='handle')['success']
    assert 'handle' in host.sessions and not current.closed
    assert host.call('discard', session='handle')['success']
    assert 'handle' not in host.sessions and current.closed and client.attempts == 2


def test_failed_discard_allows_local_release_without_remote_retry(monkeypatch):
    import poppy_hermes.mcp as module

    from poppy_agent.conversation import ProtocolError
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    host = module.MCPHost()
    class Session:
        closed = False
        async def __aexit__(self, *args): self.closed = True
    class Client:
        attempts = 0
        released = False
        async def close(self):
            self.attempts += 1
            raise ProtocolError('remote unavailable')
        async def release_local(self): self.released = True
    current, client = Session(), Client()
    host.sessions['handle'] = (current, client, host._scope_key(), module._remote_policy_key('POPPY_API_DESTINATIONS'))
    assert not host.call('discard', session='handle')['success']
    result = host.call('release_local', session='handle')
    assert result == {'success': True, 'remote_termination': 'unconfirmed'}
    assert client.attempts == 1 and client.released and current.closed
    assert 'handle' not in host.sessions


def test_tool_error_is_not_reported_as_success(monkeypatch):
    import poppy_hermes.mcp as module
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    host = module.MCPHost()
    class Client:
        async def call_tool(self, *args):
            return {'isError': True, 'content': [{'type': 'text', 'text': 'not found'}]}
    host.sessions['handle'] = (object(), Client(), host._scope_key(), module._remote_policy_key('POPPY_API_DESTINATIONS'))
    result = host.call('call', session='handle', name='find', arguments={})
    assert result['success'] is False and result['result']['isError'] is True


def test_unrelated_value_error_is_not_reported_as_local_denial(monkeypatch):
    import poppy_hermes.mcp as module
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    host = module.MCPHost()
    class Client:
        async def call_tool(self, *args):
            raise ValueError('MCP tool call was not authorized')
    host.sessions['handle'] = (object(), Client(), host._scope_key(), module._remote_policy_key('POPPY_API_DESTINATIONS'))
    assert host.call('call', session='handle', name='find', arguments={})['error'] == 'mcp_request_failed'


def test_private_account_mcp_requires_binding_and_separate_approvals(monkeypatch, tmp_path, capsys):
    import asyncio

    from poppy_hermes import auth

    import poppy_agent.mcp
    from poppy_agent.oauth import Tokens

    endpoint = 'https://example.com/mcp'
    for key, value in {'POPPY_STATE_DIR': str(tmp_path), 'POPPY_USER_ID': 'user', 'POPPY_CLIENT_ID': 'client',
                       'POPPY_MCP_READ_ONLY': json.dumps({'example.com': {endpoint: ['read']}})}.items():
        monkeypatch.setenv(key, value)
    async def pairwise(_): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(_): return SimpleNamespace(identifier='issuer', organization={'name': 'Example'})
    monkeypatch.setattr(auth, 'discover_async', discover)
    events = []
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, token, *, scopes, resource):
            events.append('refresh')
            return Tokens('new', 'Bearer', 'rotated', frozenset(scopes), None, grant_scopes=token.grant_scopes,
                          issuer='issuer', client_id='client', resource=resource, user_id='pairwise')
        async def aclose(self): pass
    class Session:
        def __init__(self, *a, **kw):
            self.company = SimpleNamespace(identifier='issuer', document={'apis': [{'type': 'mcp', 'url': endpoint}]})
            self.user_id, self.domain = 'pairwise', 'example.com'
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {}
    class Client:
        def __init__(self, session, url, *, authorize_tool): self.authorize_tool = authorize_tool
        async def account_resource(self): return endpoint
        async def attach_account(self, token, *, required_scopes, authorize_account): self.approve = authorize_account
        async def connect(self):
            assert self.approve('POST', endpoint, {'scope'})
            assert not self.approve('GET', endpoint, {'scope'})
            assert not self.approve('POST', endpoint + '/other', {'scope'})
            assert not self.approve('POST', endpoint, {'other'})
            events.append('connect')
        async def list_tools(self, *, cursor):
            assert self.approve('POST', endpoint, {'scope'})
            return {'tools': [{'name': 'read'}], 'next_cursor': None}
        async def call_tool(self, name, arguments):
            if not self.authorize_tool(endpoint, name, arguments): raise ValueError('denied')
            assert self.approve('POST', endpoint, {'scope'})
            events.append(('call', name, arguments))
            return {'ok': True}
        async def close(self): assert self.approve('DELETE', endpoint, {'scope'}); events.append('close')
        async def release_local(self): pass
        async def detach_account(self): pass
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    monkeypatch.setattr(poppy_agent.mcp, 'MCPClient', Client)
    root, path = auth._state('example.com')
    token = Tokens('old', 'Bearer', 'refresh', frozenset({'scope'}), None, issuer='issuer', client_id='client', user_id='pairwise')
    auth._write(root, path, auth._pack(token, 'example.com'))
    answers = iter(['read', 'READ', '{"id": 3}', 'SEND'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    asyncio.run(auth.run('mcp-read', 'example.com', ['scope']))
    assert events == ['refresh', 'connect', ('call', 'read', {'id': 3}), 'close']
    assert auth._read(path)['refresh_token'] == 'rotated'
    assert 'Exact tool call:' in capsys.readouterr().out
    monkeypatch.setenv('POPPY_MCP_READ_ONLY', '{}')
    monkeypatch.setattr('builtins.input', lambda _: pytest.fail('no approval should be requested'))
    events.clear()
    asyncio.run(auth.run('mcp-read', 'example.com', ['scope']))
    assert not events
    assert 'no account token was refreshed' in capsys.readouterr().out


def test_mcp_policy_uses_normalized_company_host_and_rejects_conflicting_keys(monkeypatch):
    import poppy_hermes.mcp as module

    from poppy_agent.mcp import MCPClient as ActualClient
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setattr(module, '_identity', lambda *a, **kw: ('client', 'signer', 'pairwise', None))
    endpoint = 'https://www.example.com/mcp'
    class Session:
        def __init__(self, *a, **kw):
            self.sid = 'sid'
            self.domain = 'example.com'
            self.company_host = 'www.example.com'
            self.company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return None
    class Client(ActualClient):
        async def connect(self): self.version, self._ready = '2025-11-25', True
        async def list_tools(self, *, cursor=None):
            self.tools['info'] = {'name': 'info'}
            return {'tools': [{'name': 'info'}], 'next_cursor': None}
        async def _exchange(self, method, params, **kwargs):
            return ({'content': [{'type': 'text', 'text': 'ok'}]}, {})
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'MCPClient', Client)
    host = module.MCPHost()
    handle = host.call('prepare', domain='example.com', task='Info')['session']
    # Pre-redirect domain key must not authorize post-redirect company_host.
    monkeypatch.setenv('POPPY_MCP_READ_ONLY', json.dumps({'example.com': {endpoint: ['info']}}))
    assert host.call('list', session=handle)['operator_bound_indices'] == []
    assert host.call('call', session=handle, name='info', arguments={})['error'] == 'mcp_tool_not_authorized_locally'
    # Case-insensitive + trailing dot key for post-redirect company_host matches.
    monkeypatch.setenv('POPPY_MCP_READ_ONLY', json.dumps({'WWW.Example.COM.': {endpoint: ['info']}}))
    assert host.call('list', session=handle)['operator_bound_indices'] == [0]
    assert host.call('call', session=handle, name='info', arguments={})['success'] is True
    # Conflicting duplicate normalized keys (including null values in either order) and exact duplicate JSON keys fail closed.
    for raw_policy in (
        json.dumps({'www.example.com': {endpoint: ['info']}, 'WWW.EXAMPLE.COM': {endpoint: []}}),
        json.dumps({'WWW.EXAMPLE.COM.': None, 'www.example.com': {endpoint: ['info']}}),
        json.dumps({'www.example.com': {endpoint: ['info']}, 'WWW.EXAMPLE.COM.': None}),
        '{"www.example.com": {}, "www.example.com": {"https://www.example.com/mcp": ["info"]}}',
    ):
        monkeypatch.setenv('POPPY_MCP_READ_ONLY', raw_policy)
        assert host.call('list', session=handle)['operator_bound_indices'] == []
        assert host.call('call', session=handle, name='info', arguments={})['error'] == 'mcp_tool_not_authorized_locally'


def test_private_mcp_read_denies_pre_redirect_domain_before_refresh(monkeypatch, tmp_path, capsys):
    import asyncio

    from poppy_hermes import auth

    from poppy_agent.oauth import Tokens

    endpoint = 'https://www.example.com/mcp'
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    monkeypatch.setenv('POPPY_MCP_READ_ONLY', json.dumps({'example.com': {endpoint: ['read']}}))
    async def pairwise(_): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    async def discover(_): return SimpleNamespace(identifier='issuer', organization={'name': 'Example'})
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, *a, **kw): raise AssertionError('must not refresh when unbound')
        async def aclose(self): pass
    class Session:
        def __init__(self, *a, **kw):
            self.company = SimpleNamespace(identifier='issuer', document={'apis': [{'type': 'mcp', 'url': endpoint}]})
            self.user_id, self.domain, self.company_host = 'pairwise', 'example.com', 'www.example.com'
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def task_coverage(self): return {}
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, 'SignedOutSession', Session)
    monkeypatch.setattr('builtins.input', lambda _: (_ for _ in ()).throw(AssertionError('must not prompt')))
    root, path = auth._state('example.com')
    token = Tokens('old', 'Bearer', 'refresh', frozenset({'scope'}), None, issuer='issuer', client_id='client', user_id='pairwise')
    auth._write(root, path, auth._pack(token, 'example.com'))
    asyncio.run(auth.run('mcp-read', 'example.com', ['scope']))
    assert 'no account token was refreshed' in capsys.readouterr().out


def test_mcp_host_drift_hardening_unhashable_release_recursion_and_error_code(monkeypatch):
    import poppy_hermes.mcp as module

    from poppy_agent.conversation import ProtocolError

    monkeypatch.setenv('POPPY_MCP_READ_ONLY', '[' * 2000 + ']' * 2000)
    assert module._bound_tools('example.com', 'https://example.com/mcp') == []
    host = module.MCPHost()
    try:
        assert host.call('list', session=['unhashable']) == {'success': False, 'error': 'unknown_session'}
        monkeypatch.setattr(module, 'identity_configured', lambda: True)
        scope = host._scope_key()
        policy = module._remote_policy_key('POPPY_API_DESTINATIONS')

        class _BadClient:
            version = '2026-07-28'
            endpoint = 'https://example.com/mcp'
            code: str | None = None
            async def list_tools(self, **_kw): raise ProtocolError('bad', status_code=400, code=self.code)
            async def release_local(self): raise RuntimeError('release boom')

        class _Sess:
            async def __aexit__(self, *a): pass

        bad = _BadClient()
        host.sessions['s1'] = (_Sess(), bad, scope, policy)
        assert host.call('list', session='s1') == {'success': False, 'error': 'protocol_error', 'status_code': 400}
        bad.code = 'Bad Code!'
        assert host.call('list', session='s1') == {'success': False, 'error': 'protocol_error', 'status_code': 400}
        host.call('release_local', session='s1')
        assert 's1' not in host.sessions
    finally:
        host.close()
