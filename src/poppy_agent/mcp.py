"""Bounded signed-out MCP tools over Poppy Sessions (handshake-era MCP)."""
import asyncio
import json
import re
import secrets

from .conversation import ProtocolError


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

    async def _exchange(self, method, params, *, notification=False):
        if self.sid != self.session.sid:
            raise ProtocolError('Poppy session changed; create a new MCP client', code='coverage_required')
        body = {'jsonrpc': '2.0', 'method': method, 'params': params}
        if not notification:
            body['id'] = secrets.token_urlsafe(16)
        headers = {'Accept': 'application/json, text/event-stream'}
        if self.version:
            headers['MCP-Protocol-Version'] = self.version
        if self.mcp_session:
            headers['Mcp-Session-Id'] = self.mcp_session
        result = await self.session._request('POST', self.endpoint, authorize_url=lambda url: url == self.endpoint,
                                             mcp_body=body, mcp_headers=headers,
                                             mcp_on_headers=self._capture_session if method == 'initialize' else None)
        if notification:
            if result.status_code != 202:
                raise ProtocolError('MCP notification failed', status_code=result.status_code)
            return None
        if result.status_code != 200:
            error = result.data.get('error') if isinstance(result.data, dict) else None
            code = 'unsupported_mcp_version' if isinstance(error, dict) and error.get('code') == -32022 else 'mcp_http_error'
            raise ProtocolError('MCP request failed', status_code=result.status_code, code=code)
        data = result.data
        if not isinstance(data, dict) or data.get('jsonrpc') != '2.0' or data.get('id') != body['id']:
            raise ProtocolError('Invalid MCP response')
        if 'error' in data:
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
        """Negotiate MCP 2025-11-25 or 2025-06-18 and start its transport session."""
        async with self._lock:
            if self.version is not None:
                raise ValueError('MCP client is already connected')
            try:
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
            for tool in tools:
                if not isinstance(tool, dict) or not isinstance(tool.get('name'), str) or not tool['name'] or len(tool['name']) > 200 or not isinstance(tool.get('inputSchema'), dict):
                    raise ProtocolError('Invalid MCP tool')
            next_cursor = result.get('nextCursor')
            if next_cursor is not None and (not isinstance(next_cursor, str) or len(next_cursor) > 1024):
                raise ProtocolError('Invalid MCP cursor')
            self.tools.update({tool['name']: tool for tool in tools})
            return {'tools': tools, 'next_cursor': next_cursor}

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
            result, _ = await self._exchange('tools/call', {'name': name, 'arguments': arguments})
            return result
