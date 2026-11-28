import json
from types import SimpleNamespace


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


def test_near_limit_tool_page_preserves_original_payload():
    import poppy_hermes.mcp as module
    host = module.MCPHost()
    class Client:
        version = '2025-11-25'
        endpoint = 'https://example.com/mcp'
        def authorize_tool(self, *args): return True
        async def list_tools(self, *, cursor=None):
            return {'tools': [{'name': 'read', 'description': 'x' * 29700}], 'next_cursor': None}
    host.sessions['handle'] = (SimpleNamespace(domain='example.com'), Client())
    result = host.call('list', session='handle')
    assert result == {'success': True, 'tools': [{'name': 'read', 'description': 'x' * 29700}],
                      'next_cursor': None, 'protocol_version': '2025-11-25'}
    assert len(json.dumps(result, ensure_ascii=True)) <= 30000


def test_discard_keeps_session_after_failed_remote_close(monkeypatch):
    import poppy_hermes.mcp as module
    from poppy_agent.conversation import ProtocolError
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
    host.sessions['handle'] = (current, client)
    assert not host.call('discard', session='handle')['success']
    assert 'handle' in host.sessions and not current.closed
    assert host.call('discard', session='handle')['success']
    assert 'handle' not in host.sessions and current.closed and client.attempts == 2


def test_failed_discard_allows_local_release_without_remote_retry():
    import poppy_hermes.mcp as module
    from poppy_agent.conversation import ProtocolError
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
    host.sessions['handle'] = (current, client)
    assert not host.call('discard', session='handle')['success']
    result = host.call('release_local', session='handle')
    assert result == {'success': True, 'remote_termination': 'unconfirmed'}
    assert client.attempts == 1 and client.released and current.closed
    assert 'handle' not in host.sessions


def test_tool_error_is_not_reported_as_success():
    import poppy_hermes.mcp as module
    host = module.MCPHost()
    class Client:
        async def call_tool(self, *args):
            return {'isError': True, 'content': [{'type': 'text', 'text': 'not found'}]}
    host.sessions['handle'] = (object(), Client())
    result = host.call('call', session='handle', name='find', arguments={})
    assert result['success'] is False and result['result']['isError'] is True


def test_unrelated_value_error_is_not_reported_as_local_denial():
    import poppy_hermes.mcp as module
    host = module.MCPHost()
    class Client:
        async def call_tool(self, *args):
            raise ValueError('MCP tool call was not authorized')
    host.sessions['handle'] = (object(), Client())
    assert host.call('call', session='handle', name='find', arguments={})['error'] == 'mcp_request_failed'
