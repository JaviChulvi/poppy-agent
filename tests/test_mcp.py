import asyncio
import importlib.metadata
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.session as module
from poppy_agent import __version__
from poppy_agent.conversation import ProtocolError, Signer
from poppy_agent.mcp import MCPClient
from poppy_agent.session import SignedOutSession

from .conftest import make_company, patch_sdk_http


def test_lifecycle_pagination_and_authorized_read(monkeypatch):
    company = make_company(with_conversation=False)
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    seen = []
    def handler(req):
        if req.method == 'DELETE':
            assert req.headers['mcp-session-id'] == 'opaque-session'
            seen.append((req, {'method': 'close'}))
            return httpx.Response(204)
        data = json.loads(req.content)
        seen.append((req, data))
        assert req.headers['poppy-session'] and req.headers['poppy-version'] == '1.0'
        if data['method'] == 'server/discover':
            return httpx.Response(400, json={})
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
    assert [data['method'] for _, data in seen] == ['server/discover', 'initialize', 'notifications/initialized', 'tools/list', 'tools/call', 'close']


def test_untrusted_hint_does_not_authorize():
    session = SimpleNamespace(company=SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]}), sid='sid')
    client = MCPClient(session, 'https://example.com/mcp', authorize_tool=lambda *args: False)
    client.version = '2025-11-25'
    client._ready = True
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
        client._ready = True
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
            return SimpleNamespace(status_code=400, data={'jsonrpc': '2.0', 'id': kwargs['mcp_body']['id'], 'error': {'code': -32022, 'data': {'supported': ['2026-07-28']}}})
    client = MCPClient(Session(), endpoint, authorize_tool=lambda *args: False)
    with pytest.raises(ProtocolError) as exc:
        asyncio.run(client.connect())
    assert exc.value.code == 'unsupported_mcp_version'


@pytest.mark.parametrize('failure', ['notification', 'unsupported', 'no_tools', 'cancelled'])
def test_failed_initialization_retains_session_when_cleanup_fails(failure):
    endpoint = 'https://example.com/mcp'
    class Session:
        sid = 'sid'
        company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        attempts = []
        async def _request(self, method, url, **kwargs):
            self.attempts.append(method)
            if method == 'DELETE':
                if self.attempts.count('DELETE') == 1:
                    raise ProtocolError('cleanup failed')
                return SimpleNamespace(status_code=204)
            body = kwargs['mcp_body']
            if body['method'] == 'server/discover':
                return SimpleNamespace(status_code=400, data={})
            if body['method'] == 'initialize':
                result = {'protocolVersion': '2026-07-28' if failure == 'unsupported' else '2025-11-25',
                          'capabilities': {} if failure == 'no_tools' else {'tools': {}}}
                return SimpleNamespace(status_code=200, data={'jsonrpc': '2.0', 'id': body['id'], 'result': result}, headers={'mcp-session-id': 'remote-id'})
            if failure == 'cancelled':
                raise asyncio.CancelledError()
            raise ProtocolError('original failure')
    async def run():
        session = Session()
        client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
        with pytest.raises(asyncio.CancelledError if failure == 'cancelled' else ProtocolError) as exc:
            await client.connect()
        if failure == 'notification':
            assert str(exc.value) == 'original failure'
        assert client.mcp_session == 'remote-id' and not client._ready
        with pytest.raises(ValueError):
            await client.list_tools()
        await client.close()
        assert session.attempts.count('DELETE') == 2 and client.mcp_session is None
    asyncio.run(run())


def test_sse_chunks_are_processed_once_and_bounded(monkeypatch):
    company = make_company(with_conversation=False, with_mcp=False)
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    original = json.loads
    parsed = []
    def loads(value, *a, **kw):
        parsed.append(1)
        return original(value, *a, **kw)
    ticks = []
    class Chunks(httpx.AsyncByteStream):
        def __init__(self, payload): self.payload = payload
        async def __aiter__(self):
            if self.payload.startswith(b':'):
                asyncio.get_running_loop().call_soon(lambda: ticks.append(True))
            for index in range(0, len(self.payload), 7):
                yield self.payload[index:index + 7]
    def handler(req):
        body = original(req.content)
        if req.url.path == '/oversize':
            return httpx.Response(200, stream=Chunks(b':' + b'x' * (1024 * 1024 + 1)), headers={'content-type': 'text/event-stream'})
        event = b'data: {"jsonrpc":"2.0","method":"notifications/progress"}\r\n\r\n'
        final = ('data: '+json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': {}})+'\r\n\r\n').encode()
        return httpx.Response(200, stream=Chunks(event * 300 + final), headers={'content-type': 'text/event-stream'})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(json, 'loads', loads)
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as s:
            await s.task_coverage()
            body = {'jsonrpc': '2.0', 'id': 'id', 'method': 'tools/list'}
            await s._request('POST', 'https://example.com/mcp', authorize_url=lambda _: True, mcp_body=body)
            assert len(parsed) == 301
            with pytest.raises(ProtocolError, match='too large'):
                await s._request('POST', 'https://example.com/oversize', authorize_url=lambda _: True, mcp_body=body)
            assert ticks
    asyncio.run(run())


def test_concurrent_close_waits_for_failed_connect_cleanup():
    endpoint = 'https://example.com/mcp'
    class Session:
        sid = 'sid'
        company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        def __init__(self): self.started = asyncio.Event(); self.release = asyncio.Event(); self.deletes = 0
        async def _request(self, method, url, **kwargs):
            if method == 'DELETE':
                self.deletes += 1
                return SimpleNamespace(status_code=204)
            body = kwargs['mcp_body']
            if body['method'] == 'server/discover':
                return SimpleNamespace(status_code=400, data={})
            if body['method'] == 'initialize':
                return SimpleNamespace(status_code=200, data={'jsonrpc': '2.0', 'id': body['id'], 'result': {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}}, headers={'mcp-session-id': 'remote-id'})
            self.started.set()
            await self.release.wait()
            raise ProtocolError('notification failed')
    async def run():
        session = Session()
        client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
        connecting = asyncio.create_task(client.connect())
        await session.started.wait()
        closing = asyncio.create_task(client.close())
        await asyncio.sleep(0)
        assert not closing.done()
        session.release.set()
        with pytest.raises(ProtocolError, match='notification failed'):
            await connecting
        await closing
        assert session.deletes == 1 and client.mcp_session is None
    asyncio.run(run())


@pytest.mark.parametrize('separator', [b'\r', b'\n', b'\r\n'])
def test_sse_bom_and_line_endings_split_across_chunks(monkeypatch, separator):
    company = make_company(with_conversation=False, with_mcp=False)
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    class SingleBytes(httpx.AsyncByteStream):
        async def __aiter__(self):
            data = b'\xef\xbb\xbfdata: {"jsonrpc":"2.0","id":"id","result":{}}' + separator * 2
            for byte in data:
                yield bytes([byte])
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=SingleBytes(), headers={'content-type': 'text/event-stream'}))))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as s:
            await s.task_coverage()
            reply = await s._request('POST', 'https://example.com/mcp', authorize_url=lambda _: True, mcp_body={'id': 'id'})
            assert reply.data['result'] == {}
    asyncio.run(run())


@pytest.mark.parametrize('failure', ['malformed', 'timeout', 'cancelled'])
def test_initialize_failure_after_headers_closes_remote_session(monkeypatch, failure):
    company = make_company(with_conversation=False)
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    seen = []
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            if failure == 'timeout': raise httpx.ReadTimeout('timeout')
            if failure == 'cancelled': raise asyncio.CancelledError()
            yield b'not json'
    def handler(req):
        seen.append(req)
        if req.method == 'DELETE':
            assert req.headers['mcp-session-id'] == 'remote-id'
            return httpx.Response(204)
        if json.loads(req.content)['method'] == 'server/discover':
            return httpx.Response(400, json={})
        return httpx.Response(200, stream=Broken(), headers={'content-type': 'application/json', 'mcp-session-id': 'remote-id'})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as s:
            await s.task_coverage()
            client = MCPClient(s, 'https://example.com/mcp', authorize_tool=lambda *args: False)
            with pytest.raises(asyncio.CancelledError if failure == 'cancelled' else ProtocolError):
                await client.connect()
            assert [req.method for req in seen] == ['POST', 'POST', 'DELETE']
            assert client.mcp_session is None
    asyncio.run(run())


@pytest.mark.parametrize('separator', [b'\n', b'\r'])
def test_sse_single_large_chunk_scans_forward_once(monkeypatch, separator):
    company = make_company(with_conversation=False, with_mcp=False)
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    compiled = module._SSE_LINE_END
    class CountingPattern:
        inspected = 0
        def search(self, content, offset):
            match = compiled.search(content, offset)
            self.inspected += (match.start() + 1 if match else len(content)) - offset
            return match
    counter = CountingPattern()
    monkeypatch.setattr(module, '_SSE_LINE_END', counter)
    payload = (b': heartbeat' + separator) * 20000 + b'data: {"jsonrpc":"2.0","id":"id","result":{}}' + separator * 2
    class OneChunk(httpx.AsyncByteStream):
        async def __aiter__(self): yield payload
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=OneChunk(), headers={'content-type': 'text/event-stream'}))))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as s:
            await s.task_coverage()
            result = await s._request('POST', 'https://example.com/mcp', authorize_url=lambda _: True, mcp_body={'id': 'id'})
            assert result.data['result'] == {}
            assert counter.inspected <= len(payload)
    asyncio.run(run())


def test_local_release_forgets_state_without_network():
    endpoint = 'https://example.com/mcp'
    session = SimpleNamespace(company=SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]}), sid='sid')
    client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
    client.version, client.mcp_session, client._ready = '2025-11-25', 'remote-id', True
    client.tools['read'] = {'name': 'read'}
    asyncio.run(client.release_local())
    assert client.version is None and client.mcp_session is None and not client._ready and not client.tools


def test_modern_stateless_negotiation_annotated_headers_and_cancel(monkeypatch):
    endpoint = 'https://example.com/mcp'
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com', document={'apis': [{'type': 'mcp', 'url': endpoint}]})
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    methods = []
    def handler(req):
        body = json.loads(req.content)
        method = body['method']
        methods.append(method)
        assert req.headers['mcp-protocol-version'] == '2026-07-28'
        assert req.headers['mcp-method'] == method and 'mcp-session-id' not in req.headers
        assert req.headers['poppy-session'] and req.headers['poppy-version'] == '1.0'
        assert body['params']['_meta']['io.modelcontextprotocol/protocolVersion'] == '2026-07-28'
        if method == 'server/discover':
            result = {'supportedVersions': ['2026-07-28'], 'capabilities': {'tools': {}}}
        elif method == 'tools/list':
            result = {'tools': [{'name': 'find', 'inputSchema': {'type': 'object', 'properties': {
                'country': {'type': 'string', 'x-mcp-header': 'Country'},
                'options': {'type': 'object', 'properties': {'page': {'type': 'integer', 'x-mcp-header': 'Page'}}}}}},
                {'name': 'bad', 'inputSchema': {'properties': {'v': {'type': 'number', 'x-mcp-header': 'V'}}}}]}
        else:
            assert req.headers['mcp-name'] == 'find'
            assert req.headers['mcp-param-country'] == '=?base64?5pel5pys?='
            page = body['params']['arguments']['options']['page']
            assert req.headers['mcp-param-page'] == str(page)
            result = ({'resultType': 'complete', 'content': [{'type': 'text', 'text': 'Remote Python jobs in Japan'}]}
                      if page == 2 else {'resultType': 'input_required', 'inputRequests': {'personal': {'method': 'elicitation/create', 'params': {'message': 'Share private info'}}}})
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': result})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            client = MCPClient(session, endpoint, authorize_tool=lambda *args: True)
            assert (await client.connect())['protocol_version'] == '2026-07-28'
            page = await client.list_tools()
            assert [tool['name'] for tool in page['tools']] == ['find'] and page['rejected_count'] == 1
            reply = await client.call_tool('find', {'country': '日本', 'options': {'page': 2}})
            assert reply['content'][0]['text'] == 'Remote Python jobs in Japan'
            with pytest.raises(ProtocolError) as exc:
                await client.call_tool('find', {'country': '日本', 'options': {'page': 3}})
            assert exc.value.code == 'mcp_input_required'
            await client.close()
    asyncio.run(run())
    assert methods == ['server/discover', 'tools/list', 'tools/call', 'tools/call']


@pytest.mark.parametrize('code', [-32020, -32021])
def test_modern_negotiation_errors_do_not_downgrade(code):
    endpoint = 'https://example.com/mcp'
    class Session:
        sid = 'sid'
        company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        calls = []
        async def _request(self, *args, **kwargs):
            self.calls.append(kwargs['mcp_body']['method'])
            return SimpleNamespace(status_code=400, data={'jsonrpc': '2.0', 'id': kwargs['mcp_body']['id'], 'error': {'code': code}})
    async def run():
        session = Session()
        client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
        with pytest.raises(ProtocolError): await client.connect()
        assert session.calls == ['server/discover']
    asyncio.run(run())


@pytest.mark.parametrize('status', [400, 404, 405])
def test_legacy_probe_can_fall_back_on_non_json_error(monkeypatch, status):
    company = make_company(with_conversation=False)
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    def handler(req):
        body = json.loads(req.content)
        if body['method'] == 'server/discover': return httpx.Response(status, text='legacy server')
        if body['method'] == 'notifications/initialized': return httpx.Response(202)
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            client = MCPClient(session, 'https://example.com/mcp', authorize_tool=lambda *args: False)
            assert (await client.connect())['protocol_version'] == '2025-11-25'
    asyncio.run(run())


@pytest.mark.parametrize('status', [200, 400, 404])
def test_legacy_probe_fallback_on_method_not_found(status):
    endpoint = 'https://example.com/mcp'
    class Session:
        sid = 'sid'
        company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        calls = []
        async def _request(self, method, url, **kwargs):
            body = kwargs['mcp_body']
            self.calls.append(body['method'])
            if body['method'] == 'server/discover':
                return SimpleNamespace(status_code=status, data={'jsonrpc': '2.0', 'id': body['id'], 'error': {'code': -32601, 'message': 'Method not found'}})
            if body['method'] == 'notifications/initialized':
                return SimpleNamespace(status_code=202)
            return SimpleNamespace(status_code=200, data={'jsonrpc': '2.0', 'id': body['id'], 'result': {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}}, headers={})
    async def run():
        session = Session()
        client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
        assert (await client.connect())['protocol_version'] == '2025-11-25'
        assert session.calls == ['server/discover', 'initialize', 'notifications/initialized']
    asyncio.run(run())


@pytest.mark.parametrize('status', [200, 400, 404])
def test_probe_rejects_method_not_found_with_wrong_id(status):
    endpoint = 'https://example.com/mcp'
    class Session:
        sid = 'sid'
        company = SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]})
        calls = []
        async def _request(self, *args, **kwargs):
            self.calls.append(kwargs['mcp_body']['method'])
            return SimpleNamespace(status_code=status, data={'jsonrpc': '2.0', 'id': 'wrong', 'error': {'code': -32601}})
    async def run():
        session = Session()
        client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
        with pytest.raises(ProtocolError, match='Invalid MCP response'): await client.connect()
        assert session.calls == ['server/discover']
    asyncio.run(run())


def test_account_mcp_binding_lifecycle_and_no_tool_nonce_retry(monkeypatch):
    import poppy_agent.oauth as oauth
    from poppy_agent.oauth import Tokens
    endpoint = 'https://example.com/mcp'
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        issuer_metadata={'protected_resources': [endpoint]}, document={'apis': [{'type': 'mcp', 'url': endpoint}]})
    async def discover(_): return company
    async def safe(_): pass
    async def resource(server, host, issuer, *, require_issuer=False):
        assert require_issuer and server == endpoint and issuer == company.identifier
        return endpoint
    monkeypatch.setattr(oauth, '_resource_for_server', resource)
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    seen, approvals = [], []
    def handler(req):
        assert req.headers['authorization'] == 'DPoP secret'
        assert req.headers['dpop'] and req.headers['poppy-session']
        body = json.loads(req.content) if req.method == 'POST' else {}
        method = body.get('method', 'close')
        seen.append(method)
        if method == 'server/discover':
            return httpx.Response(400, json={})
        if method == 'initialize' and seen.count('initialize') == 1:
            return httpx.Response(401, headers={'www-authenticate': 'DPoP error="use_dpop_nonce"', 'dpop-nonce': 'nonce'})
        if method == 'initialize':
            result = {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': result}, headers={'mcp-session-id': 'remote', 'set-cookie': 'secret-cookie'})
        if method == 'notifications/initialized': return httpx.Response(202)
        if method == 'tools/list':
            result = {'tools': [{'name': 'plan_trip_gear', 'inputSchema': {'type': 'object'}}]}
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': result})
        if method == 'tools/call':
            return httpx.Response(401, headers={'www-authenticate': 'DPoP error="use_dpop_nonce"', 'dpop-nonce': 'nonce'})
        assert req.headers['mcp-session-id'] == 'remote'
        return httpx.Response(204)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            client = MCPClient(session, endpoint, authorize_tool=lambda url, name, args: name == 'plan_trip_gear')
            token = Tokens('secret', 'DPoP', 'refresh', {'orders:read'}, ec.generate_private_key(ec.SECP256R1()), issuer=company.identifier, client_id=session.client_id, resource=endpoint, user_id='user')
            assert await client.account_resource() == endpoint
            await client.attach_account(token, required_scopes={'orders:read'}, authorize_account=lambda *args: approvals.append(args) or True)
            await client.connect()
            assert client.mcp_session == 'remote'
            with pytest.raises(ValueError): await client.detach_account()
            await client.list_tools()
            with pytest.raises(ProtocolError) as err:
                await client.call_tool('plan_trip_gear', {'weather': 'rain'})
            assert err.value.status_code == 401 and err.value.code == 'use_dpop_nonce'
            token.user_id = 'other'
            with pytest.raises(ProtocolError, match='binding changed'): await client.list_tools()
            token.user_id = 'user'
            await client.close()
            await client.detach_account()
    asyncio.run(run())
    assert seen == ['server/discover', 'initialize', 'initialize', 'notifications/initialized', 'tools/list', 'tools/call', 'tools/call', 'close']
    assert len(approvals) == len(seen)


@pytest.mark.parametrize('resource,issuers,issuer_resources', [
    ('https://example.com', ['https://example.com'], ['https://example.com/mcp']),
    ('https://example.com/mcp', [], ['https://example.com/mcp']),
    ('https://example.com/mcp', ['https://other.example'], ['https://example.com/mcp']),
])
def test_account_resource_rejects_mismatched_metadata(monkeypatch, resource, issuers, issuer_resources):
    import poppy_agent.oauth as oauth
    endpoint = 'https://example.com/mcp'
    company = SimpleNamespace(identifier='https://example.com', issuer_metadata={'protected_resources': issuer_resources},
                              document={'apis': [{'type': 'mcp', 'url': endpoint}]})
    session = SimpleNamespace(company=company, company_host='example.com', sid='sid')
    async def fetch(*args, **kwargs):
        return {'resource': resource, 'authorization_servers': issuers}, None
    monkeypatch.setattr(oauth, '_fetch', fetch)
    client = MCPClient(session, endpoint, authorize_tool=lambda *args: True)
    with pytest.raises((ValueError, oauth.OAuthError)):
        asyncio.run(client.account_resource())


def test_mcp_resource_uses_service_metadata_and_approves_cross_host_before_fetch(monkeypatch):
    import poppy_agent.oauth as oauth
    from poppy_agent import DiscoveryError
    endpoint = 'https://service.example/mcp'
    metadata_url = 'https://service.example/.well-known/oauth-protected-resource/mcp'
    company = SimpleNamespace(identifier='https://example.com',
        issuer_metadata={'protected_resources': ['https://example.com']},
        document={'apis': [{'type': 'mcp', 'url': endpoint}]})
    calls = []
    async def fetch(client, url, *args, **kwargs):
        calls.append(('fetch', url))
        return {'resource': endpoint, 'authorization_servers': [company.identifier]}, None
    monkeypatch.setattr(oauth, '_fetch', fetch)
    session = SimpleNamespace(company=company, company_host='example.com', sid='sid',
                              authorize_destination=lambda url: calls.append(('approve', url)) or False)
    client = MCPClient(session, endpoint, authorize_tool=lambda *args: True)
    with pytest.raises(DiscoveryError):
        asyncio.run(client.account_resource())
    assert calls == [('approve', metadata_url)]
    session.authorize_destination = lambda url: calls.append(('approve', url)) or True
    assert asyncio.run(client.account_resource()) == endpoint
    assert calls == [('approve', metadata_url), ('approve', metadata_url), ('fetch', metadata_url)]


def test_tool_call_owns_argument_snapshot_during_async_approval():
    endpoint = 'https://example.com/mcp'
    session = SimpleNamespace(company=SimpleNamespace(document={'apis': [{'type': 'mcp', 'url': endpoint}]}), sid='sid')
    arguments = {'weather': {'forecast': 'rain'}}
    seen = []
    def approve(url, name, submitted):
        seen.append(submitted)
        arguments['weather']['forecast'] = 'sun'
        submitted['weather']['forecast'] = 'snow'
        return True
    client = MCPClient(session, endpoint, authorize_tool=approve)
    client.version, client._ready = '2025-11-25', True
    client.tools['plan_trip_gear'] = {'inputSchema': {'type': 'object'}}
    async def exchange(method, params, **kwargs):
        assert params['arguments'] == {'weather': {'forecast': 'rain'}}
        return {}, None
    client._exchange = exchange
    asyncio.run(client.call_tool('plan_trip_gear', arguments))
    assert seen[0]['weather']['forecast'] == 'snow'
    assert arguments['weather']['forecast'] == 'sun'


def test_dpop_nonce_is_reused_across_mcp_requests_without_replaying_tools(monkeypatch):
    import base64

    import poppy_agent.oauth as oauth
    from poppy_agent.oauth import Tokens
    endpoint = 'https://example.com/mcp'
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'apis': [{'type': 'mcp', 'url': endpoint}]})
    async def discover(_): return company
    async def safe(_): pass
    async def resource(*args, **kwargs): return endpoint
    monkeypatch.setattr(oauth, '_resource_for_server', resource)
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    state = {'nonce': 'nonce-0', 'tools': 0, 'seen': []}
    def handler(req):
        payload = req.headers['dpop'].split('.')[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
        body = json.loads(req.content) if req.method == 'POST' else {}
        method = body.get('method', 'close')
        state['seen'].append(method)
        if claims.get('nonce') != state['nonce'] or (method == 'tools/call' and state['tools'] == 0):
            if method == 'tools/call': state['tools'] += 1
            state['nonce'] += 'x'
            return httpx.Response(401, headers={'www-authenticate': 'DPoP error="use_dpop_nonce"', 'dpop-nonce': state['nonce']})
        state['nonce'] += 'x'
        headers = {'dpop-nonce': state['nonce']}
        if method == 'server/discover': return httpx.Response(400, json={}, headers=headers)
        if method == 'initialize':
            result = {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}
            headers['mcp-session-id'] = 'session'
        elif method == 'notifications/initialized': return httpx.Response(202, headers=headers)
        elif method == 'tools/list': result = {'tools': [{'name': 'read', 'inputSchema': {'type': 'object'}}]}
        elif method == 'tools/call':
            state['tools'] += 1
            result = {'content': []}
        else: return httpx.Response(204, headers=headers)
        return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': result}, headers=headers)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            client = MCPClient(session, endpoint, authorize_tool=lambda *args: True)
            token = Tokens('secret', 'DPoP', 'refresh', {'read'}, ec.generate_private_key(ec.SECP256R1()), issuer=company.identifier, client_id=session.client_id, resource=endpoint, user_id='user')
            await client.attach_account(token, required_scopes={'read'}, authorize_account=lambda *args: True)
            await client.connect()
            await client.list_tools()
            assert await client.call_tool('read', {}) == {'content': []}
            assert state['tools'] == 2
            await client.close()
            await client.detach_account()
            assert client._account is None
    asyncio.run(run())
    assert state['seen'] == ['server/discover', 'server/discover', 'initialize', 'notifications/initialized', 'tools/list', 'tools/call', 'tools/call', 'close']


@pytest.mark.parametrize('phase', ['probe', 'notification', 'connected'])
@pytest.mark.parametrize('error_code', ['invalid_session', 'session_ended', 'version_unsupported'])
def test_mcp_preserves_poppy_session_errors_through_real_session(monkeypatch, phase, error_code):
    import base64
    endpoint = 'https://example.com/mcp'
    versions = ['1.0', '1.1']
    async def discover(_):
        version = versions.pop(0) if versions else '1.1'
        return SimpleNamespace(protocol_version=version, organization={'domain': 'example.com'},
            source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
            document={'tasks': {'endpoint': 'https://example.com/tasks'}, 'apis': [{'type': 'mcp', 'url': endpoint}]})
    async def safe(_): pass
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    seen = []
    def handler(req):
        payload = req.headers['poppy-session'].split('.')[1]
        sid = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))['sid']
        if req.url.path == '/tasks':
            seen.append(('tasks', sid))
            return httpx.Response(200, json={'excluded_tasks': []})
        body = json.loads(req.content)
        seen.append((body['method'], sid))
        if phase == 'probe' and body['method'] == 'server/discover':
            return httpx.Response(400, json={'error': error_code})
        if body['method'] == 'server/discover':
            return httpx.Response(400, json={})
        if body['method'] == 'initialize':
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}})
        if body['method'] == 'notifications/initialized':
            if phase == 'notification':
                return httpx.Response(400, json={'error': error_code})
            return httpx.Response(202)
        if body['method'] == 'tools/list':
            return httpx.Response(400, json={'error': error_code})
        return httpx.Response(500)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            old_sid = session.sid
            client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
            if phase == 'connected':
                await client.connect()
                with pytest.raises(ProtocolError) as exc:
                    await client.list_tools()
            else:
                with pytest.raises(ProtocolError) as exc:
                    await client.connect()
            assert (exc.value.status_code, exc.value.code) == (400, error_code)
            if error_code in ('session_ended', 'version_unsupported'):
                assert session._coverage_sid is None
                assert session.sid != old_sid
                assert not client._ready
                if error_code == 'version_unsupported':
                    assert session.selected_version == '1.1'
                await session.task_coverage()
                assert seen[-1] == ('tasks', session.sid) and seen[-1][1] != old_sid
                if phase == 'connected':
                    count_before = len(seen)
                    with pytest.raises(ValueError, match='not connected'):
                        await client.list_tools()
                    assert len(seen) == count_before
    asyncio.run(run())
    methods = [m for m, _ in seen if m != 'tasks']
    expected = {'probe': ['server/discover'], 'notification': ['server/discover', 'initialize', 'notifications/initialized'],
                'connected': ['server/discover', 'initialize', 'notifications/initialized', 'tools/list']}[phase]
    assert methods == expected


def test_mcp_failed_rediscovery_preserves_version_unsupported_and_invalidates_client(monkeypatch):
    from poppy_agent import DiscoveryError
    endpoint = 'https://example.com/mcp'
    calls = 0
    async def discover(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
                source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
                document={'tasks': {'endpoint': 'https://example.com/tasks'}, 'apis': [{'type': 'mcp', 'url': endpoint}]})
        raise DiscoveryError('network_error', 'Timed out')
    async def safe(_): pass
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    seen = []
    def handler(req):
        if req.url.path == '/tasks':
            seen.append('tasks')
            return httpx.Response(200, json={'excluded_tasks': []})
        body = json.loads(req.content)
        seen.append(body['method'])
        if body['method'] == 'server/discover':
            return httpx.Response(400, json={})
        if body['method'] == 'initialize':
            return httpx.Response(200, json={'jsonrpc': '2.0', 'id': body['id'], 'result': {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}}}})
        if body['method'] == 'notifications/initialized':
            return httpx.Response(202)
        return httpx.Response(400, json={'error': 'version_unsupported'})
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
            await client.connect()
            with pytest.raises(ProtocolError) as exc:
                await client.list_tools()
            assert (exc.value.status_code, exc.value.code) == (400, 'version_unsupported')
            assert isinstance(exc.value.__cause__, DiscoveryError)
            assert not client._ready and session._coverage_sid is None
            await session.task_coverage()
            count_before = len(seen)
            with pytest.raises(ValueError, match='not connected'):
                await client.list_tools()
            assert len(seen) == count_before
    asyncio.run(run())


@pytest.mark.parametrize('status,headers,body,expected_code,expected_ext,expected_scope,expected_meta', [
    (403, {}, json.dumps({'error': 'extension_required', 'extension': 'example.com/custom'}).encode(), 'extension_required', 'example.com/custom', None, None),
    (401, {'www-authenticate': 'Bearer error="invalid_token", scope="orders:read", resource_metadata="https://example.com/.well-known/oauth-protected-resource/mcp"'}, b'', 'invalid_token', None, 'orders:read', 'https://example.com/.well-known/oauth-protected-resource/mcp'),
    (403, {'www-authenticate': 'Bearer ERROR=insufficient_scope, Scope="orders:write"'}, b'denied', 'insufficient_scope', None, 'orders:write', None),
    (401, {'www-authenticate': 'Basic realm="legacy", scope="wrong", Bearer scope="right", resource_metadata="https://example.com/.well-known/oauth-protected-resource/mcp"'}, b'', 'insufficient_scope', None, 'right', 'https://example.com/.well-known/oauth-protected-resource/mcp'),
])
def test_mcp_surfaces_auth_challenges_and_extension_required(monkeypatch, status, headers, body, expected_code, expected_ext, expected_scope, expected_meta):
    endpoint = 'https://example.com/mcp'
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'apis': [{'type': 'mcp', 'url': endpoint}]})
    patch_sdk_http(monkeypatch, modules=(module,), company=company)
    def handler(req):
        return httpx.Response(status, headers=headers, content=body)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user', signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as session:
            await session.task_coverage()
            client = MCPClient(session, endpoint, authorize_tool=lambda *args: False)
            with pytest.raises(ProtocolError) as exc:
                await client.connect()
            assert exc.value.status_code == status
            assert exc.value.code == expected_code
            assert exc.value.extension == expected_ext
            assert exc.value.required_scope == expected_scope
            assert exc.value.resource_metadata == expected_meta
    asyncio.run(run())


def test_version_export_and_mcp_client_info_version(monkeypatch):
    """__version__ matches distribution metadata and is sent in MCP clientInfo.version."""
    assert __version__ == importlib.metadata.version("poppy-agent")

    seen_versions: list[str] = []
    company = make_company()

    async def safe(_url):
        return None

    def make_transport(modern: bool):
        def handle(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/tasks":
                return httpx.Response(200, json={"excluded_tasks": []})
            if req.method == "DELETE":
                return httpx.Response(204)
            msg = json.loads(req.content)
            method = msg.get("method")
            if method == "server/discover":
                meta = msg.get("params", {}).get("_meta", {})
                seen_versions.append(meta["io.modelcontextprotocol/clientInfo"]["version"])
                if modern:
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
                        },
                    )
                return httpx.Response(404, json={})
            if method == "initialize":
                seen_versions.append(msg["params"]["clientInfo"]["version"])
                return httpx.Response(
                    200,
                    headers={"Mcp-Session-Id": "sess-1"},
                    json={"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}},
                )
            if method == "notifications/initialized":
                return httpx.Response(202)
            raise AssertionError(f"Unexpected method {method}")

        return httpx.MockTransport(handle)

    monkeypatch.setattr(module, "_assert_safe_url", safe)
    monkeypatch.setattr(module, "_rate_limited", lambda *_: 0)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), "kid")

    async def run():
        for modern in (True, False):
            monkeypatch.setattr(
                module,
                "_safe_client",
                lambda modern=modern: httpx.AsyncClient(transport=make_transport(modern)),
            )
            async with SignedOutSession(
                "example.com",
                client_id="https://agent.example/client",
                pairwise_user_id="user",
                signer=signer,
                company=company,
            ) as sess:
                await sess.task_coverage()
                client = MCPClient(sess, "https://example.com/mcp", authorize_tool=lambda *_: True)
                await client.connect()
                await client.close()

    asyncio.run(run())
    assert seen_versions == [__version__, __version__, __version__]
