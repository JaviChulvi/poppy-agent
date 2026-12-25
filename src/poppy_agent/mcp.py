"""Bounded MCP tools over Poppy Sessions."""
from __future__ import annotations

import asyncio
import copy
import json
import secrets
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypedDict

import httpx

from . import (
    OutcomeUnknownError,
    __version__,
    _authorize_cross_host,
    _well_known_url,
)
from . import conversation as _conversation_module
from ._mcp_headers import argument_headers, encode_value, header_paths
from .conversation import ProtocolError, RetryLater, _canonical_json
from .oauth import _MCP_SESSION_ID
from .session import (
    _build_user_approval,
    _OperationState,
    _validate_user_approval_inputs,
)

if TYPE_CHECKING:
    from .oauth import ScopeInput, Tokens
    from .session import SignedOutSession

__all__ = [
    "MCPClient",
    "MCPConnectResult",
    "MCPToolPage",
    "OperationOutcomeUnknown",
]

_PRE_EXECUTION_REJECTIONS = frozenset({
    (400, "invalid_session"),
    (400, "session_ended"),
    (400, "version_unsupported"),
    (401, "invalid_token"),
    (401, "insufficient_scope"),
    (401, "use_dpop_nonce"),
    (403, "insufficient_scope"),
    (403, "extension_required"),
})


def _valid_content_block(item: Any, *, strict: bool = False) -> bool:
    if not isinstance(item, dict):
        return False
    btype = item.get('type')
    if not isinstance(btype, str) or not btype:
        return False
    if btype == 'text':
        return isinstance(item.get('text'), str)
    if btype in ('image', 'audio'):
        return isinstance(item.get('data'), str) and isinstance(item.get('mimeType'), str)
    if btype == 'resource_link':
        return isinstance(item.get('uri'), str) and isinstance(item.get('name'), str)
    if btype == 'resource':
        res = item.get('resource')
        if not isinstance(res, dict) or not isinstance(res.get('uri'), str):
            return False
        if 'mimeType' in res and not isinstance(res['mimeType'], str):
            return False
        has_text = 'text' in res and isinstance(res['text'], str)
        has_blob = 'blob' in res and isinstance(res['blob'], str)
        return (has_text != has_blob) and ('text' not in res or has_text) and ('blob' not in res or has_blob)
    return not strict


def _validate_complete_result(version: str | None, result: dict[str, Any], *, strict: bool = False) -> None:
    if version == '2026-07-28' and result.get('resultType') != 'complete':
        raise ProtocolError('Invalid MCP tool result')
    if 'isError' in result and not isinstance(result['isError'], bool):
        raise ProtocolError('Invalid MCP tool result')
    if 'content' in result:
        content = result['content']
        if not isinstance(content, list) or any(not _valid_content_block(item, strict=strict) for item in content):
            raise ProtocolError('Invalid MCP tool result')
    if version != '2026-07-28' and 'structuredContent' in result and not isinstance(result['structuredContent'], dict):
        raise ProtocolError('Invalid MCP tool result')
    if strict and 'content' not in result:
        raise ProtocolError('Invalid MCP tool result')


class OperationOutcomeUnknown(OutcomeUnknownError, ProtocolError):
    """An MCP operation approval may have been executed; retry only with retry_operation()."""

    def __init__(
        self,
        operation_id: str,
        revision: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        ProtocolError.__init__(
            self,
            "The MCP operation approval outcome is unknown; retry only with retry_operation()",
            status_code=status_code,
            code="operation_outcome_unknown",
        )
        self.operation_id = operation_id
        self.revision = revision
        self.retry_after = retry_after


class MCPConnectResult(TypedDict):
    protocol_version: str
    server_info: Any


class MCPToolPage(TypedDict):
    tools: list[dict[str, Any]]
    next_cursor: str | None
    rejected_count: int


class MCPClient:
    """A single advertised MCP endpoint; the host explicitly authorizes every tool call."""
    def __init__(
        self,
        session: SignedOutSession,
        endpoint: str,
        *,
        authorize_tool: Callable[[str, str, dict[str, Any]], bool],
        enable_operations: bool = False,
    ) -> None:
        apis = session.company.document.get('apis', [])
        if not any(isinstance(a, dict) and a.get('type') == 'mcp' and a.get('url') == endpoint for a in apis):
            raise ValueError('MCP endpoint is not advertised')
        if not callable(authorize_tool):
            raise ValueError('Tool authorization callback is required')
        session_ops = getattr(session, '_enable_operations', False) is True
        if (enable_operations is True) != session_ops:
            raise ValueError('MCPClient enable_operations must match SignedOutSession enable_operations')
        self.session, self.endpoint, self.authorize_tool = session, endpoint, authorize_tool
        self._enable_operations = enable_operations is True
        self.sid = session.sid
        self.version: str | None = None
        self.mcp_session: str | None = None
        self._ready = False
        self.tools: dict[str, Any] = {}
        self._lock = asyncio.Lock()
        self._account: tuple[Tokens, frozenset[str], Callable[[str, str, frozenset[str]], bool], tuple[Any, ...]] | None = None
        self._account_ids: weakref.WeakKeyDictionary[Tokens, int] = weakref.WeakKeyDictionary()
        self._account_id: int | None = None
        self._next_account_id = 0
        self._dpop_nonce: str | None = None
        self._verified_resource: tuple[str, str | None] | None = None
        self._ops_by_owner: dict[tuple[Any, ...], _OperationState] = {}
        self._uncertain_approval: tuple[
            tuple[str, str],
            str,
            dict[str, Any],
            dict[str, Any],
            dict[str, str] | None,
            tuple[Any, ...],
        ] | None = None

    async def account_resource(self) -> str:
        """Resolve the exact advertised MCP resource, requiring issuer agreement."""
        from .oauth import _resource_for_server, _url
        identity = (self.endpoint, self.session.company.identifier)
        if self._verified_resource is not None:
            if self._verified_resource != identity:
                raise ValueError('MCP resource identity changed')
            return self.endpoint
        parts = _url(self.endpoint)
        if parts.query or str(httpx.URL(self.endpoint)) != self.endpoint:
            raise ValueError('MCP endpoint must be canonical and have no query')
        await _authorize_cross_host(
            lambda: _well_known_url(self.endpoint, 'oauth-protected-resource'),
            self.session.company_host,
            getattr(self.session, 'authorize_destination', None),
            ValueError('MCP metadata destination is not authorized'),
            target_host=parts.hostname,
            strip_trailing_dot=True,
        )
        resource = await _resource_for_server(self.endpoint, self.session.company_host, self.session.company.identifier, require_issuer=True)
        if resource != self.endpoint:
            raise ValueError('MCP resource is not verified by the issuer')
        self._verified_resource = identity
        return resource

    async def attach_account(
        self,
        tokens: Tokens,
        *,
        required_scopes: ScopeInput,
        authorize_account: Callable[[str, str, frozenset[str]], bool],
    ) -> None:
        """Bind host-verified credentials to this client and explicitly approved scopes."""
        from .oauth import _scopes, _valid_session_tokens
        async with self._lock:
            if self.version is not None:
                raise ValueError('Close or release the MCP session before attaching an account')
            scopes = _scopes(required_scopes)
            if (not _valid_session_tokens(tokens, issuer=self.session.company.identifier,
                                          client_id=self.session.client_id, user_id=self.session.user_id)
                    or not callable(authorize_account)
                    or not scopes <= frozenset(tokens.scopes) or not scopes <= frozenset(tokens.grant_scopes)):
                raise ValueError('Credentials or approved scopes do not match this session')
            resource = await self.account_resource()
            if tokens.resource != resource:
                raise ValueError('Account token is for a different resource')
            self._dpop_nonce = None
            account_id = self._account_ids.get(tokens)
            if account_id is None:
                self._next_account_id += 1
                account_id = self._next_account_id
                self._account_ids[tokens] = account_id
            self._account_id = account_id
            self._account = (tokens, scopes, authorize_account, self._binding(tokens))

    def _binding(self, tokens):
        from .oauth import _token_binding
        return _token_binding(tokens, self.session, self.endpoint)

    async def detach_account(self) -> None:
        async with self._lock:
            if self.version is not None:
                raise ValueError('Close or release the MCP session before detaching the account')
            self._account = None
            self._account_id = None
            self._dpop_nonce = None

    async def _request(self, method, **kwargs):
        account = self._account
        try:
            if account is None:
                return await self.session._request(method, self.endpoint, **kwargs)
            tokens, scopes, authorize, binding = account
            def validate():
                if self._account is not account or self._binding(tokens) != binding or self.sid != self.session.sid:
                    self._dpop_nonce = None
                    raise ProtocolError('Account binding changed', code='account_preflight_failed')
            async def preflight():
                validate()
                if await asyncio.to_thread(authorize, method, self.endpoint, scopes) is not True:
                    raise ProtocolError('Account request was not authorized', code='account_preflight_failed')
                validate()
            def save_nonce(nonce):
                validate()
                self._dpop_nonce = nonce
            async with tokens._refresh_lock:
                return await self.session._request(method, self.endpoint, tokens=tokens, validate_binding=validate,
                                                   account_preflight=preflight, dpop_nonce=self._dpop_nonce, on_dpop_nonce=save_nonce, **kwargs)
        except ProtocolError as exc:
            if exc.code in ('session_ended', 'version_unsupported'):
                self._ready = False
            raise

    async def _exchange(self, method, params, *, notification=False, probe=False, extra_headers=None, on_dispatch=None):
        if self.sid != self.session.sid:
            raise ProtocolError('Poppy session changed; create a new MCP client', code='coverage_required')
        params = dict(params)
        if self.version == '2026-07-28':
            existing_meta = dict(params['_meta']) if isinstance(params.get('_meta'), dict) else {}
            existing_meta.update({
                'io.modelcontextprotocol/protocolVersion': self.version,
                'io.modelcontextprotocol/clientInfo': {'name': 'poppy-agent', 'version': __version__},
                'io.modelcontextprotocol/clientCapabilities': {},
            })
            params['_meta'] = existing_meta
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
        result = await self._request('POST', authorize_url=lambda url: url == self.endpoint,
                                             mcp_body=body, mcp_headers=headers,
                                             mcp_on_headers=self._capture_session if method == 'initialize' else None,
                                             on_dispatch=on_dispatch)
        def raise_http_error(message):
            err_data = result.data if isinstance(result.data, dict) else None
            error = err_data.get('error') if err_data is not None else None
            if result.status_code == 400 and isinstance(error, str) and error in ('invalid_session', 'session_ended', 'version_unsupported'):
                raise ProtocolError(message, status_code=400, code=error)
            if result.status_code == 403 and error == 'extension_required' and err_data is not None:
                ext = err_data.get('extension')
                raise ProtocolError('MCP request requires an extension', status_code=403, code='extension_required',
                                    extension=ext if isinstance(ext, str) and ext else None)
            auth_error = getattr(result, 'auth_error', None)
            required_scope = getattr(result, 'required_scope', None)
            resource_metadata = getattr(result, 'resource_metadata', None)
            if result.status_code in (401, 403) and (auth_error or required_scope or resource_metadata):
                raise ProtocolError(message, status_code=result.status_code,
                                    code=auth_error or ('insufficient_scope' if result.status_code == 401 else 'mcp_http_error'),
                                    required_scope=required_scope, resource_metadata=resource_metadata)
            code = 'unsupported_mcp_version' if isinstance(error, dict) and error.get('code') == -32022 else 'mcp_http_error'
            err = ProtocolError(message, status_code=result.status_code, code=code)
            err._retry_after = getattr(result, 'retry_after', None)  # type: ignore[attr-defined]
            raise err

        if notification:
            if result.status_code != 202:
                raise_http_error('MCP notification failed')
            return None
        if probe and result.status_code in (400, 404, 405):
            error = result.data.get('error') if isinstance(result.data, dict) else None
            if result.status_code == 400 and isinstance(error, str) and error in ('invalid_session', 'session_ended', 'version_unsupported'):
                raise ProtocolError('MCP request failed', status_code=400, code=error)
            code = error.get('code') if isinstance(error, dict) else None
            if code in (-32601, -32020, -32021, -32022):
                if not isinstance(result.data, dict) or result.data.get('jsonrpc') != '2.0' or result.data.get('id') != body['id']:
                    raise ProtocolError('Invalid MCP response')
                if code == -32601 and result.status_code in (400, 404):
                    return None, None
            if code == -32022:
                err_data = error.get('data') if isinstance(error, dict) else None
                supported = err_data.get('supported', []) if isinstance(err_data, dict) else []
                if not isinstance(supported, list) or not any(v in ('2025-11-25', '2025-06-18') for v in supported):
                    raise ProtocolError('Unsupported MCP version', code='unsupported_mcp_version')
            elif code in (-32020, -32021, -32601):
                raise ProtocolError('MCP version negotiation failed', code='mcp_error')
            return None, None
        if result.status_code != 200:
            raise_http_error('MCP request failed')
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
        if session_id is not None and (not isinstance(session_id, str) or not _MCP_SESSION_ID.fullmatch(session_id)):
            raise ProtocolError('Invalid MCP session ID')
        if session_id is not None:
            self.version, self.mcp_session = '2025-11-25', session_id

    async def connect(self) -> MCPConnectResult:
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
                    'clientInfo': {'name': 'poppy-agent', 'version': __version__}})
                if headers is not None:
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
            response = await self._request('DELETE', authorize_url=lambda url: url == self.endpoint,
                                                   mcp_headers=headers, mcp_cleanup=True)
            if response.status_code not in (200, 204, 405):
                raise ProtocolError('MCP session termination failed', status_code=response.status_code)
        self.version = self.mcp_session = None
        self.tools.clear()

    async def close(self) -> None:
        """Ask the server to terminate its MCP transport session, if it created one."""
        async with self._lock:
            await self._close_locked()

    async def release_local(self) -> None:
        """Forget local MCP state without requesting remote session termination."""
        async with self._lock:
            self._ready = False
            self.version = self.mcp_session = None
            self.tools.clear()

    async def list_tools(self, *, cursor: str | None = None) -> MCPToolPage:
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

    def _operation_owner(self):
        return (self.endpoint, self.version, self.session.client_id, self.session.company.identifier,
                self.session.user_id, self._account_id)

    def _ops_for(self, owner: tuple[Any, ...]) -> _OperationState:
        state = self._ops_by_owner.get(owner)
        if state is None:
            if len(self._ops_by_owner) >= _conversation_module._MAX_OPERATION_REVISIONS:
                raise ProtocolError('Too many MCP operation owners', code='protocol_error')
            state = _OperationState()
            self._ops_by_owner[owner] = state
        return state

    def _capture_operation_result(
        self,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        *,
        owner: tuple[Any, ...] | None = None,
    ) -> None:
        if not self._enable_operations or result.get('isError') is not True:
            return
        structured = result.get('structuredContent')
        if not isinstance(structured, dict):
            return
        is_decline = structured.get('error') == 'approval_declined'
        is_operation = 'operation' in structured
        if not is_decline and not is_operation:
            return
        max_revs = _conversation_module._MAX_OPERATION_REVISIONS
        effective_owner = self._operation_owner() if owner is None else owner
        ops = self._ops_for(effective_owner)
        if is_decline:
            try:
                _validate_complete_result(effective_owner[1], result, strict=True)
            except ProtocolError:
                return
            decline = ops.record_decline(structured, self.session.company, max_revisions=max_revs)
            if decline is not None and self._uncertain_approval is not None:
                saved_key, *_rest, saved_owner = self._uncertain_approval
                if (decline['operation_id'], decline['revision']) == saved_key and effective_owner == saved_owner:
                    self._uncertain_approval = None
                    ops.uncertain.discard(saved_key)
                    ops.mark_submitted(saved_key)
            return
        canonical_args = _canonical_json(arguments)
        call_payload = (name, canonical_args)
        ops.capture(
            structured['operation'],
            company_name=self.session.company.document['organization']['name'],
            owner=effective_owner,
            max_revisions=max_revs,
            context=call_payload,
            call_binding=call_payload,
            payload=call_payload,
            extra_preview={'tool': name},
        )

    def pending_operation(self) -> dict[str, Any] | None:
        """Return untrusted operation terms from the latest MCP tool challenge, if current."""
        if not self._enable_operations or not self._ready or self._lock.locked() or self._uncertain_approval is not None:
            return None
        owner = self._operation_owner()
        ops = self._ops_by_owner.get(owner)
        if ops is None:
            return None
        preview, payload = ops.pending_with_payload(
            owner=owner,
            block_if_any_uncertain=True,
        )
        return preview if payload is not None else None

    def _finish_approval_result(
        self,
        key: tuple[str, str],
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        *,
        is_retry: bool,
        owner: tuple[Any, ...],
    ) -> dict[str, Any]:
        ops = self._ops_for(owner)
        version = owner[1]
        if version == '2026-07-28' and result.get('resultType') == 'input_required':
            # This client advertises no MRTR input capabilities and does not continue input_required;
            # keep the approval uncertain rather than assuming a definitive outcome.
            raise ProtocolError('MCP tool needs additional input; request was not continued', code='mcp_input_required')
        _validate_complete_result(version, result, strict=True)
        if result.get('isError') is True:
            structured = result.get('structuredContent')
            if isinstance(structured, dict):
                if structured.get('error') == 'approval_declined':
                    declined_id = structured.get('operation_id')
                    declined_rev = structured.get('revision')
                    if not (isinstance(declined_id, str) and isinstance(declined_rev, str)
                            and (declined_id, declined_rev) == key):
                        raise ProtocolError('MCP approval decline did not match the approved operation')
                elif is_retry and 'operation' in structured:
                    # Operations v3 §7: a new operation returned to a retry does not say whether the
                    # original approval was performed — keep the first operation uncertain and blocked.
                    raise OperationOutcomeUnknown(key[0], key[1])
        self._uncertain_approval = None
        ops.uncertain.discard(key)
        ops.mark_submitted(key)
        self._capture_operation_result(name, arguments, result, owner=owner)
        return result

    async def approve_operation(
        self,
        operation_id: str,
        revision: str,
        *,
        authorize: Callable[[dict[str, Any]], bool],
        input_type: str | None = 'typed',
        reference: str | None = None,
    ) -> dict[str, Any]:
        """Resubmit the exact challenged MCP tool call with a host-approved Operations v3 approval."""
        if not self._enable_operations or not self._ready or self._lock.locked() or self._uncertain_approval is not None:
            raise ValueError('Operation preview or approval is invalid')
        expected_owner = self._operation_owner()
        ops = self._ops_by_owner.get(expected_owner)
        if ops is None:
            raise ValueError('Operation preview or approval is invalid')
        preview, call_snapshot = ops.pending_with_payload(
            owner=expected_owner,
            block_if_any_uncertain=True,
        )
        if (preview is None or call_snapshot is None
                or (operation_id, revision) != (preview['operation_id'], preview['revision'])
                or not callable(authorize)):
            raise ValueError('Operation preview or approval is invalid')
        _validate_user_approval_inputs(input_type=input_type, reference=reference)
        if await asyncio.to_thread(authorize, copy.deepcopy(preview)) is not True:
            raise ValueError('Operation was not approved')
        async with self._lock:
            if (not self._ready
                    or self._uncertain_approval is not None
                    or self._operation_owner() != expected_owner
                    or not ops.is_current(
                        preview,
                        owner=expected_owner,
                        expected_payload=call_snapshot,
                        check_payload=True,
                        block_if_any_uncertain=True,
                    )):
                raise ValueError('Operation changed or expired')
            name, canonical_args = call_snapshot
            if name not in self.tools:
                raise ValueError('Listed MCP tool and object arguments required')
            arguments = json.loads(canonical_args)
            extra = argument_headers(header_paths(self.tools[name]['inputSchema']), arguments) if expected_owner[1] == '2026-07-28' else None
            approval = _build_user_approval(operation_id, revision, input_type=input_type, reference=reference)
            dispatched = False
            def set_dispatched(state: bool = True) -> None:
                nonlocal dispatched
                if state and (
                    self._uncertain_approval is not None
                    or self._operation_owner() != expected_owner
                    or not ops.is_current(
                        preview,
                        owner=expected_owner,
                        expected_payload=call_snapshot,
                        check_payload=True,
                        block_if_any_uncertain=True,
                    )
                ):
                    raise ValueError('Operation changed or expired')
                dispatched = state
            key = (operation_id, revision)
            try:
                result, _ = await self._exchange('tools/call', {
                    'name': name,
                    'arguments': arguments,
                    '_meta': {'personalagentprotocol.org/approval': approval},
                }, extra_headers=extra, on_dispatch=set_dispatched)
                return self._finish_approval_result(key, name, arguments, result, is_retry=False, owner=expected_owner)
            except BaseException as exc:
                if dispatched and not isinstance(exc, RetryLater):
                    if isinstance(exc, ProtocolError) and (exc.status_code, exc.code) in _PRE_EXECUTION_REJECTIONS:
                        raise
                    ops.mark_uncertain(key)
                    self._uncertain_approval = (
                        key,
                        name,
                        copy.deepcopy(arguments),
                        copy.deepcopy(approval),
                        copy.deepcopy(extra),
                        expected_owner,
                    )
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    retry_after = getattr(exc, '_retry_after', None)
                    raise OperationOutcomeUnknown(
                        operation_id,
                        revision,
                        status_code=getattr(exc, 'status_code', None),
                        retry_after=retry_after if isinstance(retry_after, (int, float)) else None,
                    ) from exc
                raise

    async def retry_operation(self) -> dict[str, Any]:
        """Retry the exact same uncertain MCP operation approval, never a new operation."""
        if not self._enable_operations or not self._ready or self._lock.locked():
            raise ValueError('No uncertain MCP operation approval')
        async with self._lock:
            saved = self._uncertain_approval
            if not self._ready or saved is None:
                raise ValueError('No uncertain MCP operation approval')
            key, name, arguments, approval, extra, owner = saved
            ops = self._ops_by_owner.get(owner)
            if ops is None:
                raise ValueError('No uncertain MCP operation approval')
            if key in ops.completed:
                raise ValueError('Approval was declined; reconcile the outcome')
            if owner != self._operation_owner():
                raise ProtocolError('Cannot retry after MCP identity or endpoint changed', status_code=400, code='retry_identity_changed')
            if name not in self.tools:
                raise ValueError('Listed MCP tool and object arguments required')
            dispatched = False
            def set_dispatched(state: bool = True) -> None:
                nonlocal dispatched
                if state:
                    if key in ops.completed:
                        raise ValueError('Approval was declined; reconcile the outcome')
                    if owner != self._operation_owner():
                        raise ProtocolError('Cannot retry after MCP identity or endpoint changed', status_code=400, code='retry_identity_changed')
                dispatched = state
            try:
                result, _ = await self._exchange('tools/call', {
                    'name': name,
                    'arguments': copy.deepcopy(arguments),
                    '_meta': {'personalagentprotocol.org/approval': copy.deepcopy(approval)},
                }, extra_headers=copy.deepcopy(extra), on_dispatch=set_dispatched)
                return self._finish_approval_result(key, name, arguments, result, is_retry=True, owner=owner)
            except BaseException as exc:
                if not dispatched or isinstance(exc, (RetryLater, asyncio.CancelledError, OperationOutcomeUnknown)):
                    raise
                if isinstance(exc, ProtocolError) and (exc.status_code, exc.code) in _PRE_EXECUTION_REJECTIONS:
                    raise
                retry_after = getattr(exc, '_retry_after', None)
                raise OperationOutcomeUnknown(
                    key[0],
                    key[1],
                    status_code=getattr(exc, 'status_code', None),
                    retry_after=retry_after if isinstance(retry_after, (int, float)) else None,
                ) from exc

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call only a previously listed tool when the trusted host approves this call."""
        if not isinstance(arguments, dict):
            raise ValueError('Listed MCP tool and object arguments required')
        try:
            encoded = json.dumps(arguments, ensure_ascii=True, allow_nan=False)
            if len(encoded) > 32000:
                raise ValueError('MCP arguments too large')
            arguments = json.loads(encoded)
        except (TypeError, OverflowError, RecursionError) as exc:
            raise ValueError('Invalid MCP arguments') from exc
        async with self._lock:
            if not self._ready or name not in self.tools:
                raise ValueError('Listed MCP tool and object arguments required')
            target = (self.endpoint, self.version)
            call_owner = self._operation_owner() if self._enable_operations else None
            approved = await asyncio.to_thread(self.authorize_tool, target[0], name, json.loads(encoded))
            if approved is not True:
                raise ValueError('MCP tool call was not authorized')
            def _check_call_target(state: bool = True) -> None:
                if state and (
                    (self.endpoint, self.version) != target
                    or (call_owner is not None and self._operation_owner() != call_owner)
                ):
                    raise ValueError('MCP tool call target or identity changed')
            _check_call_target()
            extra = argument_headers(header_paths(self.tools[name]['inputSchema']), arguments) if target[1] == '2026-07-28' else None
            result, _ = await self._exchange(
                'tools/call',
                {'name': name, 'arguments': arguments},
                extra_headers=extra,
                on_dispatch=_check_call_target,
            )
            if target[1] == '2026-07-28' and result.get('resultType') == 'input_required':
                raise ProtocolError('MCP tool needs additional input; request was not continued', code='mcp_input_required')
            _validate_complete_result(target[1], result)
            self._capture_operation_result(name, arguments, result, owner=call_owner)
            return result
