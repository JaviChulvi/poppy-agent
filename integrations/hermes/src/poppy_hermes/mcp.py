"""Hermes adapter for signed-out MCP discovery and explicitly bound reads."""
from __future__ import annotations

import asyncio
import json
import secrets
import threading
from typing import Any

from poppy_agent.conversation import ProtocolError, RetryLater
from poppy_agent.mcp import MCPClient
from poppy_agent.session import SignedOutSession

from .host import (
    _fetch_task_coverage,
    _fit_optional,
    _identity,
    _load_domain_policy,
    _LoopHost,
    _mcp_endpoint,
    _remote_policy_key,
    _sanitize_error_code,
    _scope_matches,
    _valid_api_index,
    identity_configured,
    identity_error,
)

__all__ = ["MCPHost", "call_mcp", "close_host"]


class _ToolNotBound(Exception):
    pass


def _bound_tools(domain: str, endpoint: str) -> list[str]:
    by_domain = _load_domain_policy("POPPY_MCP_READ_ONLY", domain)
    allowed = by_domain.get(endpoint, []) if isinstance(by_domain, dict) else []
    return [item for item in allowed if isinstance(item, str)] if isinstance(allowed, list) else []


class MCPHost(_LoopHost):
    def __init__(self, *, profile_name: str | None = None, config_reader: Any = None,
        multi_profile_check: Any = None):
        super().__init__(profile_name=profile_name, config_reader=config_reader,
            multi_profile_check=multi_profile_check)
        self.lock = asyncio.Lock()

    async def _close_session_entry(self, entry):
        current, client = entry[0], entry[1]
        if hasattr(client, "release_local"):
            try:
                await client.release_local()
            except Exception:
                pass
        await super()._close_session_entry(current)

    async def _prepare(self, domain: Any, task: Any, api_index: Any) -> dict[str, Any]:
        if (not isinstance(domain, str) or not isinstance(task, str) or not task.strip()
                or len(task) > 1000 or not _valid_api_index(api_index) or len(self.sessions) >= 32):
            return {"success": False, "error": "invalid_input_or_session_limit"}
        if not identity_configured():
            return identity_error()
        client_id, signer, pairwise, authorize = _identity(domain, destinations_env="POPPY_API_DESTINATIONS")
        current = SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise, signer=signer, authorize_destination=authorize)
        unregistered: SignedOutSession | None = None
        try:
            await current.__aenter__()
            unregistered = current
            coverage, state = await _fetch_task_coverage(current)
            endpoint = _mcp_endpoint(current.company, api_index)

            def approve(url: str, tool: str, _args: dict[str, Any]) -> bool:
                host = getattr(current, "company_host", current.domain)
                if tool not in _bound_tools(host, url):
                    raise _ToolNotBound()
                return True

            client = MCPClient(current, endpoint, authorize_tool=approve)
            handle = secrets.token_urlsafe(24)
            payload: dict[str, Any] = {"success": True, "session": handle, "coverage_state": state,
                "task_coverage": coverage, "task": task,
                "message": "Judge whether the user task matches an excluded task before invoking a tool; report an exclusion and its alternative. Only operator-bound tools may be invoked. If a tool list has no operator_bound_indices, binding status is unknown."}
            if isinstance(coverage, dict) and isinstance(coverage.get("skill_index"), dict):
                _fit_optional(payload, "skill_guidance",
                    "Use poppy_api prepare_skills, then read_skill with a name from its new session's skill index; coverage can differ between sessions.",
                    limit=30000)
            if len(json.dumps(payload, ensure_ascii=True)) > 30000:
                raise ValueError("Task coverage too large")
            current_scope = self._scope_key()
            if current_scope is None:
                return identity_error()
            self.sessions[handle] = (current, client, current_scope, _remote_policy_key("POPPY_API_DESTINATIONS"))
            unregistered = None
            return payload
        finally:
            if unregistered is not None:
                try:
                    await unregistered.__aexit__(None, None, None)
                except Exception:
                    pass

    async def _call(self, action, *, domain=None, session=None, api_index=0, cursor=None, name=None, arguments=None, task=None):
        async with self.lock:
            try:
                if action == "prepare":
                    return await self._prepare(domain, task, api_index)
                if not isinstance(session, str) or session not in self.sessions:
                    return {"success": False, "error": "unknown_session"}
                current, client, scope_owner, remote_policy = self.sessions[session]
                if not _scope_matches(scope_owner, self._scope_key()):
                    return {"success": False, "error": "unknown_session"}
                if action == "release_local":
                    try:
                        await client.release_local()
                    finally:
                        try:
                            await current.__aexit__(None, None, None)
                        finally:
                            self.sessions.pop(session, None)
                    return {"success": True, "remote_termination": "unconfirmed"}
                if not identity_configured():
                    return identity_error()
                if remote_policy != _remote_policy_key("POPPY_API_DESTINATIONS"):
                    return {"success": False, "error": "session_policy_changed",
                            "message": "MCP configuration changed; release_local this session and prepare a new one."}
                if action == "discard":
                    await client.close()
                    await current.__aexit__(None, None, None)
                    del self.sessions[session]
                    return {"success": True}
                if action == "proceed_without_coverage":
                    current.continue_without_task_coverage()
                    return {"success": True, "coverage_state": "unavailable"}
                if action == "list":
                    if client.version is None:
                        await client.connect()
                    page = await client.list_tools(cursor=cursor)
                    payload: dict[str, Any] = {"success": True, **page, "protocol_version": client.version}
                    host = getattr(current, "company_host", current.domain)
                    allowed = _bound_tools(host, client.endpoint)
                    bound = [i for i, tool in enumerate(page["tools"]) if tool["name"] in allowed]
                    annotated = {**payload, "operator_bound_indices": bound,
                        "operator_binding_note": "Zero-based indices of locally bound tools on this page; other listed tools are unbound. Bindings are rechecked on every call."}
                    if len(json.dumps(annotated, ensure_ascii=True)) <= 30000:
                        payload = annotated
                elif action == "call":
                    try:
                        result = await client.call_tool(name, arguments)
                    except _ToolNotBound:
                        return {"success": False, "error": "mcp_tool_not_authorized_locally", "message": "The operator has not bound this tool for this endpoint; no tool call was sent."}
                    payload = {"success": result.get("isError") is not True, "result": result}
                else:
                    return {"success": False, "error": "invalid_input"}
                if len(json.dumps(payload, ensure_ascii=True)) > 30000:
                    return {"success": False, "error": "response_too_large"}
                return payload
            except Exception as exc:
                if isinstance(exc, RetryLater):
                    return {"success": False, "error": "retry_later", "retry_after": exc.retry_after}
                if isinstance(exc, ProtocolError):
                    return {"success": False, "error": _sanitize_error_code(exc.code, default="protocol_error"), "status_code": exc.status_code}
                return {"success": False, "error": "mcp_request_failed"}


_host: MCPHost | None = None
_guard = threading.Lock()


def _default_host() -> MCPHost:
    global _host
    with _guard:
        if _host is None:
            _host = MCPHost()
        return _host


def close_host(*, timeout: float = 5.0) -> None:
    global _host
    with _guard:
        host, _host = _host, None
    if host is not None:
        host.close(timeout=timeout)


def call_mcp(action: str, **params: Any) -> dict[str, Any]:
    return _default_host().call(action, **params)
