"""Bounded signed-out MCP tools over Poppy Sessions."""
import asyncio
import json
import re
import secrets

from .conversation import ProtocolError
from ._mcp_headers import argument_headers, encode_value, header_paths


class MCPClient:
    """A single advertised MCP endpoint; the host explicitly authorizes every tool call."""
    def __init__(self, session, endpoint, *, authorize_tool):
        apis = session.company.document.get('apis', [])
        if not any(isinstance(a, dict) and a.get('type') == 'mcp' and a.get('url') == endpoint for a in apis):
            raise ValueError('MCP endpoint is not advertised')
        if not callable(authorize_tool):
            raise ValueError('Tool authorization callback is required')
        self.session, self.endpoint, self.authorize_tool = session, endpoint, authorize_tool
        self.sid = session.sid
        self.version = self.mcp_session = None
        self._ready = False
        self.tools = {}
        self._lock = asyncio.Lock()

    async def _exchange(self, method, params, *, notification=False, probe=False, extra_headers=None):
        if self.sid != self.session.sid:
            raise ProtocolError('Poppy session changed; create a new MCP client', code='coverage_required')
        params = dict(params)
        if self.version == '2026-07-28':
            params['_meta'] = {'io.modelcontextprotocol/protocolVersion': self.version,
                               'io.modelcontextprotocol/clientInfo': {'name': 'poppy-agent', 'version': '0.1'},
                               'io.modelcontextprotocol/clientCapabilities': {}}
        body = {'jsonrpc': '2.0', 'method': method, 'params': params}
        if not notification:
            body['id'] = secrets.token_urlsafe(16)
        headers = {'Accept': 'application/json, text/event-stream'}
        if self.version:
            headers['MCP-Protocol-Version'] = self.version
        if self.version == '2026-07-28':
            headers['Mcp-Method'] = method
            if method == 'tools/call':
                headers['Mcp-Name'] = encode_value(params['name'])
            if extra_headers:
                headers.update(extra_headers)
        if self.mcp_session:
            headers['Mcp-Session-Id'] = self.mcp_session
        result = await self.session._request('POST', self.endpoint, authorize_url=lambda url: url == self.endpoint,
                                             mcp_body=body, mcp_headers=headers,
                                             mcp_on_headers=self._capture_session if method == 'initialize' else None)
        if notification:
            if result.status_code != 202:
                raise ProtocolError('MCP notification failed', status_code=result.status_code)
            return None
        if probe and result.status_code in (400, 404, 405):
            error = result.data.get('error') if isinstance(result.data, dict) else None
            code = error.get('code') if isinstance(error, dict) else None
            if code in (-32601, -32020, -32021, -32022):
                if result.data.get('jsonrpc') != '2.0' or result.data.get('id') != body['id']:
                    raise ProtocolError('Invalid MCP response')
                if code == -32601 and result.status_code in (400, 404):
                    return None, None
            if code == -32022:
                supported = error.get('data', {}).get('supported', []) if isinstance(error.get('data'), dict) else []
                if not isinstance(supported, list) or not any(v in ('2025-11-25', '2025-06-18') for v in supported):
                    raise ProtocolError('Unsupported MCP version', code='unsupported_mcp_version')
            elif code in (-32020, -32021, -32601):
                raise ProtocolError('MCP version negotiation failed', code='mcp_error')
            return None, None
        if result.status_code != 200:
            error = result.data.get('error') if isinstance(result.data, dict) else None
            code = 'unsupported_mcp_version' if isinstance(error, dict) and error.get('code') == -32022 else 'mcp_http_error'
            raise ProtocolError('MCP request failed', status_code=result.status_code, code=code)
        data = result.data
        if not isinstance(data, dict) or data.get('jsonrpc') != '2.0' or data.get('id') != body['id']:
            raise ProtocolError('Invalid MCP response')
        if 'error' in data:
            if probe and isinstance(data['error'], dict) and data['error'].get('code') == -32601:
                return None, None
            raise ProtocolError('MCP server rejected request', code='mcp_error')
        if not isinstance(data.get('result'), dict):
            raise ProtocolError('Invalid MCP result')
        return data['result'], result.headers

    def _capture_session(self, headers):
        session_id = headers.get('mcp-session-id')
        if session_id is not None and (not isinstance(session_id, str) or len(session_id) > 256 or not re.fullmatch(r'[\x21-\x7e]+', session_id)):
            raise ProtocolError('Invalid MCP session ID')
        if session_id is not None:
            self.version, self.mcp_session = '2025-11-25', session_id

    async def connect(self):
        """Negotiate MCP 2026-07-28 or a supported 2025 handshake version."""
        async with self._lock:
            if self.version is not None:
                raise ValueError('MCP client is already connected')
            try:
                self.version = '2026-07-28'
                modern, _ = await self._exchange('server/discover', {}, probe=True)
                if modern is not None:
                    supported = modern.get('supportedVersions')
                    if not isinstance(supported, list) or '2026-07-28' not in supported:
                        raise ProtocolError('Unsupported MCP version', code='unsupported_mcp_version')
                    if not isinstance(modern.get('capabilities'), dict) or 'tools' not in modern['capabilities']:
                        raise ProtocolError('MCP server does not advertise tools')
                    self._ready = True
                    return {'protocol_version': self.version, 'server_info': modern.get('_meta', {}).get('io.modelcontextprotocol/serverInfo') if isinstance(modern.get('_meta'), dict) else None}
                self.version = None
                result, headers = await self._exchange('initialize', {
                    'protocolVersion': '2025-11-25', 'capabilities': {},
                    'clientInfo': {'name': 'poppy-agent', 'version': '0.1'}})
                self._capture_session(headers)
                version = result.get('protocolVersion')
                self.version = version if version in ('2025-11-25', '2025-06-18') else '2025-11-25'
                if version not in ('2025-11-25', '2025-06-18'):
                    raise ProtocolError('Unsupported MCP version', code='unsupported_mcp_version')
                if not isinstance(result.get('capabilities'), dict) or 'tools' not in result['capabilities']:
                    raise ProtocolError('MCP server does not advertise tools')
                await self._exchange('notifications/initialized', {}, notification=True)
            except BaseException:
                try:
                    await self._close_locked()
                except BaseException:
                    pass
                raise
            self._ready = True
            return {'protocol_version': version, 'server_info': result.get('serverInfo')}

    async def _close_locked(self):
        self._ready = False
        if self.mcp_session and self.sid == self.session.sid:
            headers = {'Mcp-Session-Id': self.mcp_session, 'MCP-Protocol-Version': self.version}
            response = await self.session._request('DELETE', self.endpoint, authorize_url=lambda url: url == self.endpoint,
                                                   mcp_headers=headers, mcp_cleanup=True)
            if response.status_code not in (200, 204, 405):
                raise ProtocolError('MCP session termination failed', status_code=response.status_code)
        self.version = self.mcp_session = None
        self.tools.clear()

    async def close(self):
        """Ask the server to terminate its MCP transport session, if it created one."""
        async with self._lock:
            await self._close_locked()

    async def release_local(self):
        """Forget local MCP state without requesting remote session termination."""
        async with self._lock:
            self._ready = False
            self.version = self.mcp_session = None
            self.tools.clear()

    async def list_tools(self, *, cursor=None):
        """Return one bounded page; caller uses nextCursor to request another."""
        async with self._lock:
            if not self._ready:
                raise ValueError('MCP client is not connected')
            if cursor is not None and (not isinstance(cursor, str) or len(cursor) > 1024):
                raise ValueError('Invalid cursor')
            result, _ = await self._exchange('tools/list', {'cursor': cursor} if cursor is not None else {})
            tools = result.get('tools')
            if not isinstance(tools, list) or len(tools) > 100:
                raise ProtocolError('Invalid MCP tool page')
            if len(self.tools) + len(tools) > 1000:
                raise ProtocolError('MCP tool limit exceeded')
            original_count = len(tools)
            accepted, invalid_names = [], set()
            for tool in tools:
                if not isinstance(tool, dict) or not isinstance(tool.get('name'), str) or not tool['name'] or len(tool['name']) > 200 or not isinstance(tool.get('inputSchema'), dict):
                    raise ProtocolError('Invalid MCP tool')
                if self.version == '2026-07-28':
                    try:
                        header_paths(tool['inputSchema'])
                    except ValueError:
                        invalid_names.add(tool['name'])
                        continue
                accepted.append(tool)
            tools = accepted
            next_cursor = result.get('nextCursor')
            if next_cursor is not None and (not isinstance(next_cursor, str) or len(next_cursor) > 1024):
                raise ProtocolError('Invalid MCP cursor')
            for name in invalid_names:
                self.tools.pop(name, None)
            self.tools.update({tool['name']: tool for tool in tools if tool['name'] not in invalid_names})
            tools = [tool for tool in tools if tool['name'] not in invalid_names]
            return {'tools': tools, 'next_cursor': next_cursor, 'rejected_count': original_count - len(tools)}

    async def call_tool(self, name, arguments):
        """Call only a previously listed tool when the trusted host approves this call."""
        async with self._lock:
            if not self._ready or name not in self.tools or not isinstance(arguments, dict):
                raise ValueError('Listed MCP tool and object arguments required')
            if len(json.dumps(arguments, ensure_ascii=True)) > 32000:
                raise ValueError('MCP arguments too large')
            approved = await asyncio.to_thread(self.authorize_tool, self.endpoint, name, arguments)
            if approved is not True:
                raise ValueError('MCP tool call was not authorized')
            extra = argument_headers(header_paths(self.tools[name]['inputSchema']), arguments) if self.version == '2026-07-28' else None
            result, _ = await self._exchange('tools/call', {'name': name, 'arguments': arguments}, extra_headers=extra)
            if self.version == '2026-07-28' and result.get('resultType') == 'input_required':
                raise ProtocolError('MCP tool needs additional input; request was not continued', code='mcp_input_required')
            if self.version == '2026-07-28' and result.get('resultType') != 'complete':
                raise ProtocolError('Invalid MCP tool result')
            return result
