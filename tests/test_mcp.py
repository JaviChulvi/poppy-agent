import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent.conversation import ProtocolError, Signer
from poppy_agent.mcp import MCPClient
from poppy_agent.session import SignedOutSession
import poppy_agent.session as module


def test_lifecycle_pagination_and_authorized_read(monkeypatch):
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com', document={'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]})
    async def discover(_): return company
    async def safe(_): pass
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    seen = []
    def handler(req):
        if req.method == 'DELETE':
            assert req.headers['mcp-session-id'] == 'opaque-session'
            seen.append((req, {'method': 'close'}))
            return httpx.Response(204)
        data = json.loads(req.content)
        seen.append((req, data))
        assert req.headers['poppy-session'] and req.headers['poppy-version'] == '1.0'
        if data['method'] == 'notifications/initialized':
            assert req.headers['mcp-session-id'] == 'opaque-session'
            return httpx.Response(202)
        if data['method'] == 'initialize':
            result = {'protocolVersion': '2025-06-18', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'fixture', 'version': '1'}}
            headers = {'mcp-session-id': 'opaque-session'}
        elif data['method'] == 'tools/list':
            assert req.headers['mcp-protocol-version'] == '2025-06-18'
            result = {'tools': [{'name': 'business_info', 'inputSchema': {'type': 'object'}, 'annotations': {'readOnlyHint': True}}], 'nextCursor': 'next'}
            headers = {}
        else:
            result = {'content': [{'type': 'text', 'text': 'Service info'}]}
            reply = {'jsonrpc': '2.0', 'id': data['id'], 'result': result}
            return httpx.Response(200, content=('data: '+json.dumps(reply)+'\n\n').encode(), headers={'content-type': 'text/event-stream'})
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': data['id'], 'result': result}, headers=headers)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as s:
            await s.task_coverage()
            client = MCPClient(s, 'https://example.com/mcp', authorize_tool=lambda endpoint, name, args: name == 'business_info')
            assert (await client.connect())['protocol_version'] == '2025-06-18'
            assert (await client.list_tools())['next_cursor'] == 'next'
            assert (await client.call_tool('business_info', {}))['content'][0]['text'] == 'Service info'
            with pytest.raises(ValueError):
                await client.call_tool('delete_everything', {})
            original_sid = s.sid
            s.sid = 'changed'
            with pytest.raises(ProtocolError):
                await client.call_tool('business_info', {})
            s.sid = original_sid
            await client.close()
    asyncio.run(run())
    assert [data['method'] for _, data in seen] == ['initialize', 'notifications/initialized', 'tools/list', 'tools/call', 'close']


def test_untrusted_hint_does_not_authorize():
    session = SimpleNamespace(company=SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]}), sid='sid')
    client = MCPClient(session, 'https://example.com/mcp', authorize_tool=lambda *args: False)
    client.version = '2025-11-25'
    client.tools['delete'] = {'annotations': {'readOnlyHint': True}}
    with pytest.raises(ValueError, match='not authorized'):
        asyncio.run(client.call_tool('delete', {}))


def test_host_policy_considers_task_and_same_session_coverage():
    endpoint = 'https://example.com/mcp'
    session = SimpleNamespace(company=SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]}), sid='sid')
    coverage = {'excluded_tasks': [{'task': 'Close account'}]}
    calls = []
    async def exercise(task):
        client = MCPClient(session, endpoint, authorize_tool=lambda endpoint, name, args: task not in {item['task'] for item in coverage['excluded_tasks']})
        client.version = '2025-11-25'
        client.tools['business_info'] = {'name': 'business_info'}
        async def exchange(*args, **kwargs):
            calls.append(args)
            return ({'content': []}, {})
        client._exchange = exchange
        if task == 'Close account':
            with pytest.raises(ValueError, match='not authorized'):
                await client.call_tool('business_info', {})
        else:
            await client.call_tool('business_info', {})
    asyncio.run(exercise('Find business details'))
    asyncio.run(exercise('Close account'))
    assert len(calls) == 1


def test_unsupported_modern_version_is_reported():
    endpoint = 'https://example.com/mcp'
    class Session:
        sid = 'sid'
        company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        async def _request(self, *args, **kwargs):
            return SimpleNamespace(status_code=400, data={'jsonrpc': '2.0', 'error': {'code': -32022, 'data': {'supported': ['2026-07-28']}}})
    client = MCPClient(Session(), endpoint, authorize_tool=lambda *args: False)
    with pytest.raises(ProtocolError) as exc:
        asyncio.run(client.connect())
    assert exc.value.code == 'unsupported_mcp_version'
