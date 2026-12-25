"""Tests for Poppy Operations v3 over MCP 2026-07-28 and MCP error/lifecycle hardening."""
from __future__ import annotations

import asyncio
import gc
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent
import poppy_agent.oauth as oauth_module
import poppy_agent.session as session_module
from poppy_agent import DiscoveryError, DiscoveryResult, OutcomeUnknownError
from poppy_agent.conversation import ProtocolError, RetryLater, Signer
from poppy_agent.mcp import MCPClient, OperationOutcomeUnknown
from poppy_agent.oauth import Tokens
from poppy_agent.openapi import ReadOnlyAPI
from poppy_agent.session import SignedOutSession

from .conftest import make_company


def _ops_company(*, extra_doc: dict[str, Any] | None = None, **kwargs: Any) -> DiscoveryResult:
    doc_extra: dict[str, Any] = {"extensions": {"operations": [{"version": "3"}]}}
    if extra_doc:
        doc_extra.update(extra_doc)
    return make_company("shop.example", with_conversation=False, document_extra=doc_extra, **kwargs)


def _patch_mcp_ops(monkeypatch, handler, *, resolve_fn=None, all_modules: bool = False) -> None:
    async def resolve(_host):
        return ["93.184.216.34"]
    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve_fn or resolve)
    factory = lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(session_module, "_safe_client", factory)
    if all_modules:
        monkeypatch.setattr(poppy_agent, "_safe_client", factory)
        monkeypatch.setattr(oauth_module, "_safe_client", factory)


def _rpc(rid: Any, result: dict[str, Any], *, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(200, headers=headers, json={"jsonrpc": "2.0", "id": rid, "result": result})


def _ops_discover_or_list(rid: Any, method: str, tool_name: str = "transfer") -> httpx.Response | None:
    if method == "server/discover":
        return _rpc(rid, {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}})
    if method == "tools/list":
        return _rpc(rid, {"tools": [{"name": tool_name, "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]})
    return None


def _op_challenge(rid: Any, op_id: str, exp_iso: str, *, summary: str = "Transfer", amount: int = 10, modern: bool = True) -> httpx.Response:
    res: dict[str, Any] = {
        "isError": True,
        "structuredContent": {"operation": {"operation_id": op_id, "revision": "r1", "summary": summary, "terms": {"amount": amount}, "expires_at": exp_iso}},
    }
    if modern:
        res["resultType"] = "complete"
    return _rpc(rid, res)


def test_mcp_operations_v3_uncertain_blocks_new_operation_and_supports_retry(monkeypatch, p256_key):
    """MCP Operations v3 §7: uncertain approval blocks new ops, pre-execution 401 preserves op, retry resends exact approval."""
    signer = Signer(p256_key, "k-mcp")
    company = _ops_company()
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    mode = {"step": "challenge_1"}
    seen_approvals: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if (base := _ops_discover_or_list(rid, method, "transfer")) is not None:
            return base
        approval = params.get("_meta", {}).get("personalagentprotocol.org/approval")
        if approval is not None:
            seen_approvals.append(approval)
            if mode["step"] == "pre_exec_401":
                return httpx.Response(401, headers={"WWW-Authenticate": 'Bearer error="invalid_token"'}, json={"error": "invalid_token"})
            if mode["step"] == "post_dispatch_503":
                return httpx.Response(503, headers={"Retry-After": "12"}, json={"error": "unavailable"})
            if mode["step"] == "retry_returns_new_op":
                return _rpc(rid, {"resultType": "complete", "content": [], "isError": True, "structuredContent": {"operation": {"operation_id": "op_2", "revision": "r1", "summary": "Duplicate $25 transfer", "terms": {"amount": 25}, "expires_at": exp_iso}}})
            if mode["step"] == "retry_ok":
                return _rpc(rid, {"resultType": "complete", "content": [{"type": "text", "text": "Transfer completed once"}]})
        op_id = "op_1" if mode["step"] == "challenge_1" else "op_2"
        return _op_challenge(rid, op_id, exp_iso, summary=f"Transfer $25 ({op_id})", amount=25)

    _patch_mcp_ops(monkeypatch, handler)

    async def exercise():
        async with SignedOutSession(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as sess:
            await sess.task_coverage()
            mcp = MCPClient(sess, "https://shop.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            await mcp.connect()
            await mcp.list_tools()

            # 1. Challenge op_1 (with 9-digit RFC 3339 nano timestamp!)
            await mcp.call_tool("transfer", {"amount": 25})
            assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_1"

            # 2. Pre-execution 401 invalid_token must NOT poison uncertain state and MUST preserve op_1
            mode["step"] = "pre_exec_401"
            with pytest.raises(ProtocolError) as auth_err:
                await mcp.approve_operation("op_1", "r1", authorize=lambda _: True, reference="ref-1")
            assert auth_err.value.status_code == 401 and auth_err.value.code == "invalid_token"
            assert not isinstance(auth_err.value, OutcomeUnknownError)
            assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_1"

            # 3. Genuine post-dispatch 503 with Retry-After marks uncertain & raises OperationOutcomeUnknown
            mode["step"] = "post_dispatch_503"
            with pytest.raises(OperationOutcomeUnknown) as unk_err:
                await mcp.approve_operation("op_1", "r1", authorize=lambda _: True, reference="ref-1")
            assert isinstance(unk_err.value, OutcomeUnknownError)
            assert isinstance(unk_err.value, ProtocolError)
            assert unk_err.value.operation_id == "op_1" and unk_err.value.revision == "r1"
            assert unk_err.value.retry_after == 12
            assert mcp.pending_operation() is None

            # 4. Immediate retry honors 503 Retry-After via RetryLater without dropping saved approval
            with pytest.raises(RetryLater):
                await mcp.retry_operation()
            poppy_agent._rate_limits.clear()

            # 5. Subsequent call_tool returning NEW op_2 MUST remain blocked while op_1 is uncertain!
            mode["step"] = "challenge_2"
            await mcp.call_tool("transfer", {"amount": 25})
            assert mcp.pending_operation() is None
            with pytest.raises(ValueError, match="invalid"):
                await mcp.approve_operation("op_2", "r1", authorize=lambda _: True)

            # 6. retry_operation() receiving a new operation does NOT clear uncertain state (direct OperationOutcomeUnknown, not validation error)
            mode["step"] = "retry_returns_new_op"
            with pytest.raises(OperationOutcomeUnknown) as new_op_err:
                await mcp.retry_operation()
            assert new_op_err.value.__cause__ is None
            assert mcp.pending_operation() is None
            # Exact same approval payload (including approved_at) was resent
            assert seen_approvals[-1] == seen_approvals[-2]

            # 7. retry_operation() succeeds -> clears uncertain state and returns result
            mode["step"] = "retry_ok"
            done = await mcp.retry_operation()
            assert done["content"][0]["text"] == "Transfer completed once"
            assert seen_approvals[-1] == seen_approvals[-2]
            with pytest.raises(ValueError, match="No uncertain"):
                await mcp.retry_operation()

    asyncio.run(exercise())


def test_mcp_malformed_approval_result_marks_uncertain_and_preserves_retry(monkeypatch, p256_key):
    """Malformed MCP approval results (missing/invalid resultType) mark uncertain on approve & retry and remain recoverable."""
    signer = Signer(p256_key, "k-mcp-mal")
    company = _ops_company()
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    step = {"mode": "challenge"}
    approvals: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if (base := _ops_discover_or_list(rid, method, "pay")) is not None:
            return base
        approval = params.get("_meta", {}).get("personalagentprotocol.org/approval")
        if approval is not None:
            approvals.append(approval)
            if step["mode"] == "missing_result_type":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {}})
            if step["mode"] == "invalid_result_type":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"resultType": "bogus"}})
            if step["mode"] == "bad_is_error_type":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "resultType": "complete", "isError": "true",
                        "structuredContent": {
                            "operation": {
                                "operation_id": "op_dup", "revision": "r1",
                                "summary": "Dup", "terms": {"amount": 5}, "expires_at": exp_iso,
                            }
                        },
                    },
                })
            if step["mode"] == "bad_input_required":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "input_required", "isError": "true"},
                })
            if step["mode"] == "valid_input_required":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "input_required", "requestState": "state-tok-1"},
                })
            if step["mode"] == "null_content_entry":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "content": [None]},
                })
            if step["mode"] == "incomplete_text_content":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "content": [{"type": "text"}]},
                })
            if step["mode"] == "unknown_content_block":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "content": [{"type": "custom_unknown"}]},
                })
            if step["mode"] == "missing_content_structured_null":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "structuredContent": None},
                })
            if step["mode"] == "structured_array_complete":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "content": [], "structuredContent": [1, 2, 3]},
                })
            if step["mode"] == "complete":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "content": [{"type": "text", "text": "Paid once"}]},
                })
        if step["mode"] == "call_structured_scalar":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"resultType": "complete", "content": [], "structuredContent": 42},
            })
        op_id = "op_mal" if step["mode"] == "challenge" else "op_mal_2"
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {
                    "operation": {
                        "operation_id": op_id, "revision": "r1",
                        "summary": "Pay $5", "terms": {"amount": 5}, "expires_at": exp_iso,
                    }
                },
            },
        })

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(session_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def exercise():
        async with SignedOutSession(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as sess:
            await sess.task_coverage()
            mcp = MCPClient(sess, "https://shop.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            await mcp.connect()
            await mcp.list_tools()
            await mcp.call_tool("pay", {"amount": 5})
            assert mcp.pending_operation() is not None

            # 1. Missing resultType on initial approval marks uncertain & saves exact approval
            step["mode"] = "missing_result_type"
            with pytest.raises(OperationOutcomeUnknown) as err1:
                await mcp.approve_operation("op_mal", "r1", authorize=lambda _: True, reference="ref-mal")
            assert err1.value.operation_id == "op_mal" and err1.value.revision == "r1"
            assert mcp.pending_operation() is None
            with pytest.raises(ValueError, match="invalid"):
                await mcp.approve_operation("op_mal", "r1", authorize=lambda _: True)

            # 2. Invalid resultType and non-boolean isError on retry_operation keep uncertain & exact approval intact
            step["mode"] = "invalid_result_type"
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.retry_operation()
            assert mcp.pending_operation() is None
            assert approvals[-1] == approvals[-2]

            step["mode"] = "bad_is_error_type"
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.retry_operation()
            assert mcp.pending_operation() is None
            assert approvals[-1] == approvals[-2]

            # Any input_required (not continued by this client), missing content, and malformed content blocks must NOT clear uncertainty
            for bad_mode in (
                "bad_input_required",
                "valid_input_required",
                "null_content_entry",
                "incomplete_text_content",
                "unknown_content_block",
                "missing_content_structured_null",
            ):
                step["mode"] = bad_mode
                with pytest.raises(OperationOutcomeUnknown):
                    await mcp.retry_operation()
                assert mcp.pending_operation() is None
                assert approvals[-1] == approvals[-2]

            # 3. Valid MCP 2026 non-dict structuredContent (array/scalar) with content succeeds on both retry and ordinary call_tool
            step["mode"] = "structured_array_complete"
            arr_done = await mcp.retry_operation()
            assert arr_done["structuredContent"] == [1, 2, 3]
            assert approvals[-1] == approvals[-2]

            step["mode"] = "call_structured_scalar"
            scalar_res = await mcp.call_tool("pay", {"amount": 5})
            assert scalar_res["structuredContent"] == 42

            # 4. Unsupported input_required on initial approval also preserves uncertainty (never clears) until a complete result arrives
            step["mode"] = "challenge_2"
            await mcp.call_tool("pay", {"amount": 5})
            step["mode"] = "valid_input_required"
            with pytest.raises(OperationOutcomeUnknown) as ir_err:
                await mcp.approve_operation("op_mal_2", "r1", authorize=lambda _: True)
            assert isinstance(ir_err.value.__cause__, ProtocolError) and ir_err.value.__cause__.code == "mcp_input_required"
            assert mcp._uncertain_approval is not None
            step["mode"] = "complete"
            done = await mcp.retry_operation()
            assert done["content"][0]["text"] == "Paid once"
            assert mcp._uncertain_approval is None

    asyncio.run(exercise())


def test_mcp_legacy_2025_malformed_empty_and_bad_is_error_results(monkeypatch, p256_key):
    """MCP 2025-11-25 rejects empty {} and non-boolean isError approval results on both initial approval and retry."""
    signer = Signer(p256_key, "k-mcp-2025")
    company = _ops_company()
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    step = {"mode": "challenge"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc.get("id"), rpc["method"], rpc.get("params", {})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "server/discover":
            return httpx.Response(404, json={"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not found"}})
        if method == "initialize":
            return _rpc(rid, {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "Shop", "version": "1"}}, headers={"Mcp-Session-Id": "sess-25"})
        if method == "tools/list":
            return _rpc(rid, {"tools": [{"name": "pay", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]})
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            if step["mode"] == "empty":
                return _rpc(rid, {})
            if step["mode"] == "bad_is_error":
                return _rpc(rid, {"content": [], "isError": "true"})
            return _rpc(rid, {"content": [{"type": "text", "text": "Legacy ok"}]})
        op_id = "op_25_a" if step["mode"] == "challenge" else "op_25_b"
        return _op_challenge(rid, op_id, exp_iso, summary="Pay $5", amount=5, modern=False)

    _patch_mcp_ops(monkeypatch, handler)

    async def exercise():
        async with SignedOutSession(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as sess:
            await sess.task_coverage()
            mcp = MCPClient(sess, "https://shop.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            await mcp.connect()
            assert mcp.version == "2025-11-25"
            await mcp.list_tools()

            # 1. Empty {} on initial approval marks uncertain; bad isError on retry keeps uncertain; valid result resolves
            await mcp.call_tool("pay", {"amount": 5})
            step["mode"] = "empty"
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.approve_operation("op_25_a", "r1", authorize=lambda _: True)
            assert mcp.pending_operation() is None
            step["mode"] = "bad_is_error"
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.retry_operation()
            step["mode"] = "ok"
            done1 = await mcp.retry_operation()
            assert done1["content"][0]["text"] == "Legacy ok"

            # 2. Bad isError on initial approval marks uncertain; empty {} on retry keeps uncertain; valid result resolves
            step["mode"] = "challenge_b"
            await mcp.call_tool("pay", {"amount": 5})
            step["mode"] = "bad_is_error"
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.approve_operation("op_25_b", "r1", authorize=lambda _: True)
            step["mode"] = "empty"
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.retry_operation()
            step["mode"] = "ok"
            done2 = await mcp.retry_operation()
            assert done2["content"][0]["text"] == "Legacy ok"

    asyncio.run(exercise())


@pytest.mark.parametrize("body,content_type", [(b"", "application/json"), (b"Service Unavailable", "text/plain")])
def test_mcp_signed_in_503_retry_after_empty_and_non_json_bodies(monkeypatch, p256_key, body, content_type):
    """Signed-in MCP 503 with empty or non-JSON body propagates Retry-After and enforces backoff without leaking headers."""
    dpop_key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(p256_key, "k-mcp-503")
    company = _ops_company(
        extra_doc={"auth": {"issuer": "https://shop.example"}},
        protected_resource_metadata={"resource": "https://shop.example", "authorization_servers": ["https://shop.example"]},
        issuer_metadata={
            "issuer": "https://shop.example", "protected_resources": ["https://shop.example", "https://shop.example/mcp"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "authorization_endpoint": "https://shop.example/authorize", "token_endpoint": "https://shop.example/token",
            "revocation_endpoint": "https://shop.example/revoke", "scopes_supported": ["mcp:tools"],
        },
    )
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    step = {"mode": "challenge"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={"resource": "https://shop.example/mcp", "authorization_servers": ["https://shop.example"]})
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if (base := _ops_discover_or_list(rid, method, "transfer")) is not None:
            return base
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            if step["mode"] == "503":
                return httpx.Response(503, headers={"Retry-After": "12", "Content-Type": content_type, "X-Secret-Header": "do-not-leak"}, content=body)
            return _rpc(rid, {"resultType": "complete", "content": [{"type": "text", "text": "ok"}]})
        return _op_challenge(rid, "op_503", exp_iso, amount=5)

    _patch_mcp_ops(monkeypatch, handler, all_modules=True)

    async def exercise():
        async with SignedOutSession(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as sess:
            await sess.task_coverage()
            mcp = MCPClient(sess, "https://shop.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            local_tokens: Tokens | None = Tokens(
                "tok-mcp", "DPoP", None, frozenset({"mcp:tools"}), dpop_key,
                issuer="https://shop.example", client_id="https://agent.example/client.json",
                resource="https://shop.example/mcp", user_id="user-1",
            )
            await mcp.attach_account(local_tokens, required_scopes={"mcp:tools"}, authorize_account=lambda *_: True)
            await mcp.connect()
            await mcp.list_tools()
            await mcp.call_tool("transfer", {"amount": 5})

            step["mode"] = "503"
            with pytest.raises(OperationOutcomeUnknown) as err:
                await mcp.approve_operation("op_503", "r1", authorize=lambda _: True)
            assert err.value.status_code == 503
            assert err.value.retry_after == 12
            assert "do-not-leak" not in str(err.value)

            # Backoff enforced immediately on signed-in retry
            with pytest.raises(RetryLater) as rl:
                await mcp.retry_operation()
            assert rl.value.retry_after is not None and rl.value.retry_after > 0

            poppy_agent._rate_limits.clear()
            step["mode"] = "ok"

            # Distinct replacement Tokens object rejects retry_operation() without dispatching
            other_tokens = Tokens(
                "tok-other", "DPoP", None, frozenset({"mcp:tools"}), dpop_key,
                issuer="https://shop.example", client_id="https://agent.example/client.json",
                resource="https://shop.example/mcp", user_id="user-1",
            )
            await mcp.close()
            await mcp.detach_account()
            await mcp.attach_account(other_tokens, required_scopes={"mcp:tools"}, authorize_account=lambda *_: True)
            await mcp.connect()
            await mcp.list_tools()
            with pytest.raises(ProtocolError) as other_err:
                await mcp.retry_operation()
            assert other_err.value.code == "retry_identity_changed"

            # Reattaching the exact same live Tokens preserves identity so retry_operation() succeeds
            await mcp.close()
            await mcp.detach_account()
            await mcp.attach_account(local_tokens, required_scopes={"mcp:tools"}, authorize_account=lambda *_: True)
            await mcp.connect()
            await mcp.list_tools()
            done = await mcp.retry_operation()
            assert done["content"][0]["text"] == "ok"

            # Detached Tokens must NOT be retained by _ops_by_owner or WeakKeyDictionary
            import weakref
            assert not any(isinstance(part, Tokens) for owner in mcp._ops_by_owner for part in owner)
            tok_ref = weakref.ref(local_tokens)
            await mcp.close()
            await mcp.detach_account()
            del err, rl, other_err, other_tokens
            local_tokens = None
            gc.collect()
            assert tok_ref() is None

    asyncio.run(exercise())


def test_mcp_mismatched_decline_and_in_flight_endpoint_mutation(monkeypatch, p256_key):
    """Mismatched/malformed approval_declined preserves uncertain op; in-flight endpoint mutation blocks retry without dispatching."""
    signer = Signer(p256_key, "k-mcp-r2")
    company = _ops_company()
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    step = {"mode": "challenge", "legacy_2025": False}
    approval_requests = 0
    mcp_ref: list[MCPClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal approval_requests
        if request.method == "DELETE":
            return httpx.Response(204)
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc.get("id"), rpc["method"], rpc.get("params", {})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "server/discover":
            if step["legacy_2025"]:
                return httpx.Response(404, json={"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not found"}})
            return _rpc(rid, {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}})
        if method == "initialize":
            return _rpc(rid, {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "Shop", "version": "1"}}, headers={"Mcp-Session-Id": "sess-2025"})
        if method == "tools/list":
            return _rpc(rid, {"tools": [{"name": "transfer", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]})
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            approval_requests += 1
            if step["mode"] == "mismatched_decline":
                return _rpc(rid, {"resultType": "complete", "content": [], "isError": True, "structuredContent": {"error": "approval_declined", "operation_id": "op_2", "revision": "r1"}})
            if step["mode"] == "malformed_decline":
                return _rpc(rid, {"resultType": "complete", "content": [], "isError": True, "structuredContent": {"error": "approval_declined", "operation_id": "op_1"}})
            if step["mode"] == "matching_decline":
                return _rpc(rid, {"resultType": "complete", "content": [], "isError": True, "structuredContent": {"error": "approval_declined", "operation_id": "op_1", "revision": "r1", "reason": "expired"}})
            if step["mode"] == "mutate_endpoint_and_replace":
                mcp_ref[0].endpoint = "https://other.example/mcp"
                return _rpc(rid, {"resultType": "complete", "content": [], "isError": True, "structuredContent": {"operation": {"operation_id": "op_repl", "revision": "r1", "summary": "Replacement op from A", "terms": {"amount": 20}, "expires_at": exp_iso}}})
            if step["mode"] == "mutate_endpoint_and_timeout":
                mcp_ref[0].endpoint = "https://other.example/mcp"
                raise httpx.ReadTimeout("in-flight timeout")
            if step["mode"] == "timeout_for_version_check":
                raise httpx.ReadTimeout("timeout before reconnect")
        op_id = {"challenge": "op_1", "challenge_op2": "op_2b", "challenge_op3": "op_3", "challenge_op4": "op_4"}[step["mode"]]
        return _op_challenge(rid, op_id, exp_iso, summary=f"Transfer ({op_id})")

    _patch_mcp_ops(monkeypatch, handler)

    async def exercise():
        async with SignedOutSession(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as sess:
            await sess.task_coverage()
            mcp = MCPClient(sess, "https://shop.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            mcp_ref.append(mcp)
            await mcp.connect()
            await mcp.list_tools()

            # 1. Mismatched approval_declined on initial approval marks op_1 uncertain (via decline-match check, not content check)
            await mcp.call_tool("transfer", {"amount": 10})
            owner_a = mcp._operation_owner()
            step["mode"] = "mismatched_decline"
            with pytest.raises(OperationOutcomeUnknown) as err1:
                await mcp.approve_operation("op_1", "r1", authorize=lambda _: True)
            assert err1.value.operation_id == "op_1" and err1.value.revision == "r1"
            assert "did not match" in str(err1.value.__cause__)
            assert ("op_2", "r1") not in mcp._ops_by_owner[owner_a].completed
            assert mcp.pending_operation() is None

            # 2. Mismatched & malformed approval_declined on retry_operation preserve uncertain op_1
            with pytest.raises(OperationOutcomeUnknown) as err2:
                await mcp.retry_operation()
            assert "did not match" in str(err2.value.__cause__)
            assert ("op_2", "r1") not in mcp._ops_by_owner[owner_a].completed
            step["mode"] = "malformed_decline"
            with pytest.raises(OperationOutcomeUnknown) as err3:
                await mcp.retry_operation()
            assert "did not match" in str(err3.value.__cause__)

            # 3. Matching approval_declined for op_1/r1 resolves uncertain state cleanly
            step["mode"] = "matching_decline"
            declined = await mcp.retry_operation()
            assert declined["structuredContent"]["operation_id"] == "op_1"
            assert ("op_1", "r1") in mcp._ops_by_owner[owner_a].completed
            with pytest.raises(ValueError, match="No uncertain"):
                await mcp.retry_operation()

            # 4. In-flight endpoint mutation + replacement challenge binds replacement op to original endpoint A (NOT B)
            step["mode"] = "challenge_op2"
            await mcp.call_tool("transfer", {"amount": 10})
            step["mode"] = "mutate_endpoint_and_replace"
            await mcp.approve_operation("op_2b", "r1", authorize=lambda _: True)
            assert mcp.endpoint == "https://other.example/mcp"
            assert mcp.pending_operation() is None
            with pytest.raises(ValueError, match="invalid"):
                await mcp.approve_operation("op_repl", "r1", authorize=lambda _: True)
            mcp.endpoint = "https://shop.example/mcp"
            assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_repl"

            # 5. In-flight endpoint mutation before transport error captures pre-dispatch owner -> retry rejects without dispatching
            step["mode"] = "challenge_op3"
            await mcp.call_tool("transfer", {"amount": 10})
            assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_3"
            step["mode"] = "mutate_endpoint_and_timeout"
            before_count = approval_requests
            with pytest.raises(OperationOutcomeUnknown) as err_mut:
                await mcp.approve_operation("op_3", "r1", authorize=lambda _: True)
            assert err_mut.value.operation_id == "op_3"
            assert approval_requests == before_count + 1
            with pytest.raises(ProtocolError) as retry_err:
                await mcp.retry_operation()
            assert retry_err.value.code == "retry_identity_changed"
            assert approval_requests == before_count + 1

            # 6. Reconnecting under legacy 2025-11-25 MCP version rejects retry_operation() without dispatching and preserves uncertainty
            mcp.endpoint = "https://shop.example/mcp"
            step["legacy_2025"] = True
            await mcp.close()
            await mcp.connect()
            await mcp.list_tools()
            assert mcp.version == "2025-11-25"
            with pytest.raises(ProtocolError) as ver_err:
                await mcp.retry_operation()
            assert ver_err.value.code == "retry_identity_changed"
            assert approval_requests == before_count + 1
            assert ("op_3", "r1") in mcp._ops_by_owner[owner_a].uncertain
            assert mcp._uncertain_approval is not None

    asyncio.run(exercise())


def test_mcp_call_tool_and_retry_block_async_owner_races(monkeypatch, p256_key):
    """call_tool rejects endpoint mutation inside authorize_tool; retry_operation rejects identity mutation during async URL resolution."""
    signer = Signer(p256_key, "k-mcp-race")
    company = _ops_company(extra_doc={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}, {"type": "mcp", "url": "https://shop.example/mcp-b"}]})
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    requests_by_path: list[str] = []
    approval_dispatches = 0
    hooks: dict[str, Any] = {
        "mutate_endpoint_on_auth": False, "mutate_user_on_resolve": False,
        "return_decline_on_call": False, "return_decline_without_content": False, "return_unrelated_error": False,
    }
    refs: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal approval_dispatches
        requests_by_path.append(request.url.path)
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if (base := _ops_discover_or_list(rid, method, "transfer")) is not None:
            return base
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            approval_dispatches += 1
            raise httpx.ReadTimeout("timeout making op uncertain")
        if hooks["return_unrelated_error"]:
            return _rpc(rid, {"resultType": "complete", "isError": True, "structuredContent": {"error": "insufficient_funds"}})
        if hooks["return_decline_without_content"]:
            return _rpc(rid, {"resultType": "complete", "isError": True, "structuredContent": {"error": "approval_declined", "operation_id": "op_race", "revision": "r1"}})
        if hooks["return_decline_on_call"]:
            return _rpc(rid, {"resultType": "complete", "content": [], "isError": True, "structuredContent": {"error": "approval_declined", "operation_id": "op_race", "revision": "r1"}})
        return _op_challenge(rid, "op_race", exp_iso)

    async def resolve(_host):
        if hooks["mutate_user_on_resolve"]:
            refs["sess"].user_id = "user-mutated"
        return ["93.184.216.34"]

    def authorize_tool(endpoint, _name, _args):
        assert endpoint == "https://shop.example/mcp"
        if hooks["mutate_endpoint_on_auth"]:
            refs["mcp"].endpoint = "https://shop.example/mcp-b"
        return True

    _patch_mcp_ops(monkeypatch, handler, resolve_fn=resolve)

    async def exercise():
        async with SignedOutSession(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as sess:
            refs["sess"] = sess
            await sess.task_coverage()
            mcp = MCPClient(sess, "https://shop.example/mcp", authorize_tool=authorize_tool, enable_operations=True)
            refs["mcp"] = mcp
            await mcp.connect()
            await mcp.list_tools()

            # 1. Mutating mcp.endpoint during authorize_tool must fail with ZERO requests to /mcp-b
            hooks["mutate_endpoint_on_auth"] = True
            with pytest.raises(ValueError, match="changed"):
                await mcp.call_tool("transfer", {"amount": 10})
            assert "/mcp-b" not in requests_by_path

            # 2. Foreign-owner decline BEFORE A sees op_race/r1 MUST NOT suppress A's future challenge (while suppressing B's own);
            #    foreign-owner decline while op_race/r1 is PENDING also preserves A's pending op;
            #    and concurrent identical challenge under owner B while A is authorizing rejects with 0 dispatches!
            mcp.endpoint = "https://shop.example/mcp"
            hooks["mutate_endpoint_on_auth"] = False
            owner_a = mcp._operation_owner()

            # Pre-challenge foreign decline by owner B
            sess.user_id = "user-B"
            hooks["return_decline_on_call"] = True
            await mcp.call_tool("transfer", {"amount": 10})
            hooks["return_decline_on_call"] = False
            # B's own future challenge for op_race/r1 IS suppressed by B's decline
            await mcp.call_tool("transfer", {"amount": 10})
            assert mcp.pending_operation() is None
            # Owner A's future challenge for op_race/r1 is NOT suppressed by B's earlier decline!
            sess.user_id = "user-1"
            await mcp.call_tool("transfer", {"amount": 10})
            assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_race"

            # Foreign owner C receives matching decline while A's op_race/r1 is pending -> A's pending op survives untouched
            sess.user_id = "user-C"
            hooks["return_decline_on_call"] = True
            await mcp.call_tool("transfer", {"amount": 10})
            assert ("op_race", "r1") not in mcp._ops_by_owner[owner_a].completed
            sess.user_id = "user-1"
            hooks["return_decline_on_call"] = False
            assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_race"

            # Unrelated structured tool errors must NOT allocate entries in _ops_by_owner
            sess.user_id = "user-err-only"
            hooks["return_unrelated_error"] = True
            before_owners = len(mcp._ops_by_owner)
            await mcp.call_tool("transfer", {"amount": 10})
            assert len(mcp._ops_by_owner) == before_owners
            hooks["return_unrelated_error"] = False
            sess.user_id = "user-1"

            # Concurrent owner transfer during authorize(): use fresh owner D so BOTH A and D hold pending op_race/r1 simultaneously
            import threading
            import time as _time
            auth_entered = threading.Event()
            auth_release = threading.Event()

            def slow_authorize(_preview):
                auth_entered.set()
                auth_release.wait(timeout=5)
                return True

            approve_task = asyncio.create_task(mcp.approve_operation("op_race", "r1", authorize=slow_authorize))
            try:
                deadline = _time.monotonic() + 2.0
                while not auth_entered.is_set():
                    if approve_task.done():
                        await approve_task
                    assert _time.monotonic() < deadline, "Timed out waiting for authorize callback entry"
                    await asyncio.sleep(0.005)
                sess.user_id = "user-D"
                await mcp.call_tool("transfer", {"amount": 10})
                assert mcp.pending_operation() is not None and mcp.pending_operation()["operation_id"] == "op_race"
            finally:
                auth_release.set()
            with pytest.raises(ValueError, match="changed"):
                await approve_task
            assert approval_dispatches == 0

            # Restore owner A and re-challenge cleanly, then induce uncertainty + test retry race + decline reconciliation
            sess.user_id = "user-1"
            await mcp.call_tool("transfer", {"amount": 10})
            with pytest.raises(OperationOutcomeUnknown):
                await mcp.approve_operation("op_race", "r1", authorize=lambda _: True)
            assert approval_dispatches == 1

            hooks["mutate_user_on_resolve"] = True
            with pytest.raises(ProtocolError) as retry_err:
                await mcp.retry_operation()
            assert retry_err.value.code == "retry_identity_changed"
            assert approval_dispatches == 1
            assert ("op_race", "r1") in mcp._ops_by_owner[owner_a].uncertain
            assert mcp._uncertain_approval is not None

            # 3. A decline for op_race/r1 from a DIFFERENT user/owner must NOT clear uncertainty;
            #    an authoritative matching decline from the SAME owner reconciles it and prevents any further retry dispatch.
            hooks["mutate_user_on_resolve"] = False
            hooks["return_decline_on_call"] = True
            await mcp.call_tool("transfer", {"amount": 10})
            assert ("op_race", "r1") in mcp._ops_by_owner[owner_a].uncertain
            assert mcp._uncertain_approval is not None

            sess.user_id = "user-1"
            # Malformed decline (missing required content) received via call_tool() MUST NOT reconcile uncertainty
            hooks["return_decline_on_call"] = False
            hooks["return_decline_without_content"] = True
            await mcp.call_tool("transfer", {"amount": 10})
            assert ("op_race", "r1") in mcp._ops_by_owner[owner_a].uncertain
            assert mcp._uncertain_approval is not None
            hooks["return_decline_without_content"] = False
            hooks["return_decline_on_call"] = True

            await mcp.call_tool("transfer", {"amount": 10})
            assert ("op_race", "r1") in mcp._ops_by_owner[owner_a].completed
            assert ("op_race", "r1") not in mcp._ops_by_owner[owner_a].uncertain
            assert mcp._uncertain_approval is None
            with pytest.raises(ValueError, match="No uncertain"):
                await mcp.retry_operation()
            assert approval_dispatches == 1

    asyncio.run(exercise())


def test_mcp_operation_binding_dispatch_boundary_and_approval_timestamp(monkeypatch):
    """Regression coverage for #1 (call-arg binding), #2 (pre-dispatch preserve vs post-dispatch uncertain), #5 (no bogus DPoP replay), #11 (approved_at after authorize)."""
    exp = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    company = SimpleNamespace(
        protocol_version="1.0", organization={"name": "Shop", "domain": "example.com"},
        source_url="https://example.com/.well-known/poppy.json", identifier="https://issuer.example",
        document={
            "organization": {"name": "Shop", "domain": "example.com"},
            "extensions": {"operations": [{"version": "3"}]},
            "apis": [{"type": "mcp", "url": "https://example.com/mcp"}],
        },
    )
    async def discover(_): return company
    fail_dns = {"on": False}
    async def safe(_):
        if fail_dns["on"]:
            raise DiscoveryError("unsafe_address", "transient dns")

    state = {"mode": "challenge", "tool_calls": [], "seen_approvals": []}

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        method = body.get("method")
        if method == "server/discover":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}})
        if method == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                "tools": [{"name": "transfer", "inputSchema": {"type": "object"}}],
            }})
        if method == "tools/call":
            state["tool_calls"].append(body["params"])
            approval = body["params"].get("_meta", {}).get("personalagentprotocol.org/approval")
            if state["mode"] == "bogus_dpop_401":
                return httpx.Response(401, headers={
                    "www-authenticate": 'Bearer error="invalid_token", error_description="use_dpop_nonce"',
                    "dpop-nonce": "ignored-nonce",
                })
            if state["mode"] == "post_dispatch_error":
                raise httpx.ReadError("connection reset after dispatch")
            if approval is not None:
                state["seen_approvals"].append(approval)
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                    "resultType": "complete", "content": [{"type": "text", "text": "transferred"}],
                }})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {"operation": {
                    "operation_id": state.get("op_id", "op1"), "revision": "r1",
                    "summary": "Transfer funds", "terms": {"amount": 10}, "expires_at": exp,
                }},
            }})
        return httpx.Response(404)

    monkeypatch.setattr(session_module, "discover_async", discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *a: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    now_clock = {"t": 1000.0}
    monkeypatch.setattr(session_module.time, "time", lambda: now_clock["t"])
    key = ec.generate_private_key(ec.SECP256R1())
    dpop_tok = Tokens(
        "tok", "DPoP", "ref", frozenset({"pay"}), ec.generate_private_key(ec.SECP256R1()),
        issuer=company.identifier, client_id="https://agent.example/c.json",
        resource="https://example.com/mcp", user_id="u1",
    )

    async def run():
        async with SignedOutSession(
            "example.com", client_id=dpop_tok.client_id, pairwise_user_id="u1",
            signer=Signer(key, "k"), enable_operations=True,
        ) as s:
            await s.task_coverage()
            mcp = MCPClient(s, "https://example.com/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            await mcp.connect()
            await mcp.list_tools()

            # 1. Challenge for amount=10; same (op1, r1) for amount=9999 MUST be rejected (#1)
            await mcp.call_tool("transfer", {"amount": 10})
            assert mcp.pending_operation() is not None
            with pytest.raises(ProtocolError, match="changed terms"):
                await mcp.call_tool("transfer", {"amount": 9999})

            # 2. Pre-dispatch DNS failure during approve_operation MUST preserve pending_operation (#2)
            fail_dns["on"] = True
            with pytest.raises(DiscoveryError):
                await mcp.approve_operation("op1", "r1", authorize=lambda _: True)
            fail_dns["on"] = False
            assert mcp.pending_operation() is not None

            # 3. approved_at MUST be captured AFTER authorize returns True (#11)
            def slow_approve(_preview):
                now_clock["t"] = 1350.0
                return True

            res = await mcp.approve_operation("op1", "r1", authorize=slow_approve)
            assert res["content"][0]["text"] == "transferred"
            assert state["seen_approvals"][-1]["approved_at"] == 1350
            assert state["tool_calls"][-1]["arguments"] == {"amount": 10}

            # 4. Post-dispatch error marks revision uncertain and blocks recapture (#2)
            state["op_id"] = "op2"
            await mcp.call_tool("transfer", {"amount": 25})
            assert mcp.pending_operation()["operation_id"] == "op2"
            state["mode"] = "post_dispatch_error"
            with pytest.raises(ProtocolError):
                await mcp.approve_operation("op2", "r1", authorize=lambda _: True)
            assert mcp.pending_operation() is None
            state["mode"] = "challenge"
            await mcp.call_tool("transfer", {"amount": 25})
            assert mcp.pending_operation() is None

        # 5. Bogus Bearer error_description="use_dpop_nonce" MUST NOT replay MCP tools/call (#5)
        async with SignedOutSession(
            "example.com", client_id=dpop_tok.client_id, pairwise_user_id="u1",
            signer=Signer(key, "k"),
        ) as s2:
            await s2.task_coverage()
            mcp2 = MCPClient(s2, "https://example.com/mcp", authorize_tool=lambda *_: True)
            async def fake_res(): return "https://example.com/mcp"
            mcp2.account_resource = fake_res  # type: ignore[method-assign]
            await mcp2.attach_account(dpop_tok, required_scopes={"pay"}, authorize_account=lambda *_: True)
            await mcp2.connect()
            await mcp2.list_tools()
            before = len(state["tool_calls"])
            state["mode"] = "bogus_dpop_401"
            with pytest.raises(ProtocolError) as err:
                await mcp2.call_tool("transfer", {"amount": 5})
            assert err.value.status_code == 401
            assert len(state["tool_calls"]) - before == 1  # Strictly 1 attempt, zero replay!

    asyncio.run(run())


def test_mcp_expiry_during_preflight_double_nonce_and_session_guards(monkeypatch):
    """Regression coverage for R2 #1 (expiry during preflight/retry), #2 (2x 401 use_dpop_nonce preserves pending), #3 (enable_operations guards)."""
    base_now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    fake_now = {"dt": base_now}

    class _FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_now["dt"]

    exp = (base_now + timedelta(seconds=30)).isoformat()
    company = SimpleNamespace(
        protocol_version="1.0", organization={"name": "Shop", "domain": "example.com"},
        source_url="https://example.com/.well-known/poppy.json", identifier="https://issuer.example",
        document={
            "organization": {"name": "Shop", "domain": "example.com"},
            "extensions": {"operations": [{"version": "3"}]},
            "apis": [
                {"type": "mcp", "url": "https://example.com/mcp"},
                {"type": "openapi", "url": "https://example.com/openapi.json"},
            ],
        },
    )
    async def discover(_): return company
    async def safe(_): pass

    state = {"mode": "challenge", "op_id": "op_a", "approval_hits": 0}

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        method = body.get("method")
        if method == "server/discover":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}})
        if method == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                "tools": [{"name": "transfer", "inputSchema": {"type": "object"}}],
            }})
        if method == "tools/call":
            approval = body["params"].get("_meta", {}).get("personalagentprotocol.org/approval")
            if approval is not None:
                state["approval_hits"] += 1
                if state["mode"] in ("double_nonce", "expire_on_retry_preflight"):
                    return httpx.Response(401, headers={
                        "www-authenticate": 'DPoP error="use_dpop_nonce"',
                        "dpop-nonce": f"nonce-{state['approval_hits']}",
                    })
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                    "resultType": "complete", "content": [{"type": "text", "text": "ok"}],
                }})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {"operation": {
                    "operation_id": state["op_id"], "revision": "r1",
                    "summary": "Transfer", "terms": {"amount": 5}, "expires_at": exp,
                }},
            }})
        return httpx.Response(404)

    monkeypatch.setattr(session_module, "datetime", _FakeDateTime)
    monkeypatch.setattr(session_module, "discover_async", discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *a: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    key = ec.generate_private_key(ec.SECP256R1())
    dpop_tok = Tokens(
        "tok", "DPoP", "ref", frozenset({"pay"}), ec.generate_private_key(ec.SECP256R1()),
        issuer=company.identifier, client_id="https://agent.example/c.json",
        resource="https://example.com/mcp", user_id="u1",
    )
    preflight_calls = {"n": 0, "expire_on": 0}

    def preflight(_method, _url, _scopes):
        preflight_calls["n"] += 1
        if preflight_calls["expire_on"] and preflight_calls["n"] == preflight_calls["expire_on"]:
            fake_now["dt"] = base_now + timedelta(seconds=60)
        return True

    async def run():
        async with SignedOutSession(
            "example.com", client_id=dpop_tok.client_id, pairwise_user_id="u1",
            signer=Signer(key, "k"), enable_operations=True,
        ) as s:
            await s.task_coverage()
            # #3: enable_operations=True blocks ReadOnlyAPI, send_feedback, and mismatched MCPClient
            api = ReadOnlyAPI(s, {"openapi": "3.1.0", "servers": [{"url": "https://example.com"}],
                                  "paths": {"/x": {"get": {"operationId": "x"}}}}, "https://example.com/openapi.json")
            with pytest.raises(ValueError, match="enable_operations=True"):
                await api.get("x")
            with pytest.raises(ValueError, match="enable_operations=True"):
                await s.send_feedback("task", "desc", authorize_report=lambda *_: True)
            with pytest.raises(ValueError, match="must match"):
                MCPClient(s, "https://example.com/mcp", authorize_tool=lambda *_: True, enable_operations=False)

            mcp = MCPClient(s, "https://example.com/mcp", authorize_tool=lambda *_: True, enable_operations=True)
            async def fake_res(): return "https://example.com/mcp"
            mcp.account_resource = fake_res  # type: ignore[method-assign]
            await mcp.attach_account(dpop_tok, required_scopes={"pay"}, authorize_account=preflight)
            await mcp.connect()
            await mcp.list_tools()

            # #2: Two consecutive 401 use_dpop_nonce challenges preserve pending_operation()
            await mcp.call_tool("transfer", {"amount": 5})
            state["mode"] = "double_nonce"
            with pytest.raises(ProtocolError) as err:
                await mcp.approve_operation("op_a", "r1", authorize=lambda _: True)
            assert err.value.code == "use_dpop_nonce"
            assert mcp.pending_operation() is not None

            # #1a: Expiry during attempt-1 account preflight blocks dispatch completely
            state["approval_hits"] = 0
            state["mode"] = "ok"
            preflight_calls["expire_on"] = preflight_calls["n"] + 1
            with pytest.raises(ValueError, match="expired"):
                await mcp.approve_operation("op_a", "r1", authorize=lambda _: True)
            assert state["approval_hits"] == 0

            # #1b: Expiry during DPoP nonce retry preflight blocks attempt 2
            fake_now["dt"] = base_now
            state["mode"] = "expire_on_retry_preflight"
            preflight_calls["expire_on"] = preflight_calls["n"] + 2
            with pytest.raises(ValueError, match="expired"):
                await mcp.approve_operation("op_a", "r1", authorize=lambda _: True)
            assert state["approval_hits"] == 1  # Only attempt 1 reached transport, not retry

    asyncio.run(run())
