"""Post-audit hardening regression tests for RFC 3339, MCP Operations v3 §7, DPoP 401, UCP registry, and return types."""
from __future__ import annotations

import asyncio
import gc
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent
import poppy_agent.catalog as catalog_module
import poppy_agent.oauth as oauth_module
import poppy_agent.session as session_module
from poppy_agent import DiscoveryResult, OutcomeUnknownError, _parse_rfc3339
from poppy_agent._ask_result import parse_ask_response
from poppy_agent.conversation import (
    ProtocolError,
    Response,
    RetryLater,
    SignedOutConversation,
    Signer,
)
from poppy_agent.mcp import MCPClient, OperationOutcomeUnknown
from poppy_agent.oauth import Tokens
from poppy_agent.session import SignedOutSession, _parse_operation_expiry


def test_rfc3339_fractional_seconds_and_lowercase_tz():
    """Python 3.10–3.14 RFC 3339 parser handles 1–9 fractional digits and lowercase t/z."""
    for raw in (
        "2026-10-08T19:03:00Z",
        "2026-10-08t19:03:00z",
        "2026-10-08T19:03:00.5Z",
        "2026-10-08T19:03:00.12z",
        "2026-10-08T19:03:00.1234Z",
        "2026-10-08T19:03:00.12345Z",
        "2026-10-08T19:03:00.1234567Z",
        "2026-10-08T19:03:00.123456789Z",
        "2026-10-08t19:03:00.987654321+02:30",
        "2026-10-08T19:03:00-05:00",
    ):
        dt = _parse_rfc3339(raw)
        assert dt.tzinfo is not None
        assert _parse_operation_expiry(raw) == dt

    assert _parse_rfc3339("2026-10-08T19:03:00.5Z").microsecond == 500000
    assert _parse_rfc3339("2026-10-08T19:03:00.123456789Z").microsecond == 123456

    for bad in (
        "2026-10-08T19:03:00",
        "2026-10-08 19:03:00Z",
        "2026-10-08T19:03:00+25:00",
        "2026-10-08T19:03:00+00:60",
        "2026-02-30T19:03:00Z",
        "2026-10-08T19:03:00.Z",
        "\uff12\uff10\uff12\uff16-10-08T19:03:00Z",
        "",
        123,
    ):
        with pytest.raises(ValueError):
            _parse_rfc3339(bad)

    # Verify Ask continuation expiry parses Go-style RFC3339Nano and lowercase z
    future_nano = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.123456789z")
    ask_res = parse_ask_response(
        {"answer": {"plain": "Yes"}, "conversation": {"id": "c-1", "expires_at": future_nano}},
        binding=("b",),
    )
    assert ask_res.continuation is not None


def test_mcp_operations_v3_uncertain_blocks_new_operation_and_supports_retry(monkeypatch):
    """MCP Operations v3 §7: uncertain approval blocks new ops, pre-execution 401 preserves op, retry resends exact approval."""
    key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-mcp")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}]},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "apis": [{"type": "mcp", "url": "https://shop.example/mcp"}],
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
    )

    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    mode = {"step": "challenge_1"}
    seen_approvals: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if method == "server/discover":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
            })
        if method == "tools/list":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{"name": "transfer", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]},
            })
        approval = params.get("_meta", {}).get("personalagentprotocol.org/approval")
        if approval is not None:
            seen_approvals.append(approval)
            if mode["step"] == "pre_exec_401":
                return httpx.Response(401, headers={"WWW-Authenticate": 'Bearer error="invalid_token"'}, json={"error": "invalid_token"})
            if mode["step"] == "post_dispatch_503":
                return httpx.Response(503, headers={"Retry-After": "12"}, json={"error": "unavailable"})
            if mode["step"] == "retry_returns_new_op":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "resultType": "complete", "content": [], "isError": True,
                        "structuredContent": {
                            "operation": {
                                "operation_id": "op_2", "revision": "r1",
                                "summary": "Duplicate $25 transfer", "terms": {"amount": 25}, "expires_at": exp_iso,
                            }
                        },
                    },
                })
            if mode["step"] == "retry_ok":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"resultType": "complete", "content": [{"type": "text", "text": "Transfer completed once"}]},
                })
        op_id = "op_1" if mode["step"] == "challenge_1" else "op_2"
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {
                    "operation": {
                        "operation_id": op_id, "revision": "r1",
                        "summary": f"Transfer $25 ({op_id})", "terms": {"amount": 25}, "expires_at": exp_iso,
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


def test_conversation_double_use_dpop_nonce_does_not_mark_outcome_unknown(monkeypatch):
    """Two consecutive 401 DPoP error='use_dpop_nonce' responses raise ProtocolError and preserve pending_operation."""
    key = ec.generate_private_key(ec.SECP256R1())
    dpop_key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-conv")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conversations"}]}},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conversations"}]},
            "auth": {"issuer": "https://shop.example"},
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
        protected_resource_metadata={
            "resource": "https://shop.example",
            "authorization_servers": ["https://shop.example"],
        },
        issuer_metadata={
            "issuer": "https://shop.example",
            "protected_resources": ["https://shop.example"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "authorization_endpoint": "https://shop.example/authorize",
            "token_endpoint": "https://shop.example/token",
            "revocation_endpoint": "https://shop.example/revoke",
            "scopes_supported": ["orders:write"],
        },
    )
    tokens = Tokens(
        "tok-1", "DPoP", None, frozenset({"orders:write"}), dpop_key,
        issuer="https://shop.example", client_id="https://agent.example/client.json",
        resource=None, user_id="user-1",
    )
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.5z")
    nonce_mode = {"always_401": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/.well-known/oauth-protected-resource"):
            return httpx.Response(404)
        if request.url.path == "/conversations" and request.method == "POST":
            return httpx.Response(201, json={
                "conversation_id": "cnv_1", "cursor": "c1",
                "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
                "events": [{
                    "id": "e1", "type": "message", "created_at": "2026-10-08T19:03:00.123456789z",
                    "message": {
                        "id": "m1", "role": "company", "author": {"type": "agent"}, "text": "Approve?",
                        "extensions": {
                            "operations": {
                                "operation": {
                                    "operation_id": "op_conv", "revision": "r1",
                                    "summary": "Refund", "terms": {"amount": 10}, "expires_at": exp_iso,
                                }
                            }
                        },
                    },
                }],
            })
        if request.url.path == "/conversations/cnv_1/messages" and nonce_mode["always_401"]:
            return httpx.Response(
                401,
                headers={"WWW-Authenticate": 'DPoP error="use_dpop_nonce"', "DPoP-Nonce": "fresh-nonce"},
                json={"error": "use_dpop_nonce"},
            )
        return httpx.Response(202, json={
            "conversation_id": "cnv_1", "cursor": "c2",
            "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent", "events": [],
        })

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(oauth_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(session_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def exercise():
        async with SignedOutConversation(
            "shop.example",
            client_id="https://agent.example/client.json",
            pairwise_user_id="user-1",
            signer=signer,
            company=company,
            enable_operations=True,
        ) as conv:
            await conv.task_coverage()
            await conv.attach_account(tokens, account_key="acct-1", required_scopes={"orders:write"}, authorize_account=lambda *_: True)
            page = await conv.send("Refund please", wait=0)
            assert isinstance(page, Response)
            conv.acknowledge_events()
            assert conv.pending_operation() is not None

            nonce_mode["always_401"] = True
            with pytest.raises(ProtocolError) as err:
                await conv.approve_operation("op_conv", "r1", authorize=lambda _: True)
            assert err.value.status_code == 401 and err.value.code == "use_dpop_nonce"
            assert not isinstance(err.value, OutcomeUnknownError)
            assert conv.uncertain_message_id is None
            assert conv.pending_operation() is not None

    asyncio.run(exercise())


def test_cached_schema_registry_cancelled_waiter_emits_no_unretrieved_exception(monkeypatch):
    """A cancelled waiter on _cached_schema_registry never triggers 'Future exception was never retrieved'."""
    owner_started = asyncio.Event()
    release_owner = asyncio.Event()
    unhandled: list[dict[str, Any]] = []

    async def failing_schema_registry(_client, _key):
        owner_started.set()
        await release_owner.wait()
        raise RuntimeError("upstream schema load failed")

    monkeypatch.setattr(catalog_module, "_schema_registry", failing_schema_registry)
    monkeypatch.setattr(catalog_module, "_registry_cache", {})
    monkeypatch.setattr(catalog_module, "_registry_pending", {})

    async def exercise():
        loop = asyncio.get_running_loop()
        prev_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))
        try:
            owner_task = asyncio.create_task(catalog_module._cached_schema_registry(object(), ("https://schema.example/a.json",)))
            await owner_started.wait()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    catalog_module._cached_schema_registry(object(), ("https://schema.example/a.json",)),
                    timeout=0.02,
                )
            release_owner.set()
            with pytest.raises(RuntimeError, match="upstream schema load failed"):
                await owner_task
            gc.collect()
            await asyncio.sleep(0)
        finally:
            loop.set_exception_handler(prev_handler)

    asyncio.run(exercise())
    assert unhandled == [], f"Unexpected unhandled loop exceptions: {unhandled}"


def test_mcp_malformed_approval_result_marks_uncertain_and_preserves_retry(monkeypatch):
    """Malformed MCP approval results (missing/invalid resultType) mark uncertain on approve & retry and remain recoverable."""
    key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-mcp-mal")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}]},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "apis": [{"type": "mcp", "url": "https://shop.example/mcp"}],
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
    )
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    step = {"mode": "challenge"}
    approvals: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if method == "server/discover":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
            })
        if method == "tools/list":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{"name": "pay", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]},
            })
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


def test_mcp_legacy_2025_malformed_empty_and_bad_is_error_results(monkeypatch):
    """MCP 2025-11-25 rejects empty {} and non-boolean isError approval results on both initial approval and retry."""
    key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-mcp-2025")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}]},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "apis": [{"type": "mcp", "url": "https://shop.example/mcp"}],
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
    )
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
            return httpx.Response(200, headers={"Mcp-Session-Id": "sess-25"}, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "Shop", "version": "1"}},
            })
        if method == "tools/list":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{"name": "pay", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]},
            })
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            if step["mode"] == "empty":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {}})
            if step["mode"] == "bad_is_error":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"content": [], "isError": "true"}})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "Legacy ok"}]}})
        op_id = "op_25_a" if step["mode"] == "challenge" else "op_25_b"
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "isError": True,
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
def test_mcp_signed_in_503_retry_after_empty_and_non_json_bodies(monkeypatch, body, content_type):
    """Signed-in MCP 503 with empty or non-JSON body propagates Retry-After and enforces backoff without leaking headers."""
    key = ec.generate_private_key(ec.SECP256R1())
    dpop_key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-mcp-503")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}]},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "apis": [{"type": "mcp", "url": "https://shop.example/mcp"}],
            "auth": {"issuer": "https://shop.example"},
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
        protected_resource_metadata={
            "resource": "https://shop.example",
            "authorization_servers": ["https://shop.example"],
        },
        issuer_metadata={
            "issuer": "https://shop.example",
            "protected_resources": ["https://shop.example", "https://shop.example/mcp"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "authorization_endpoint": "https://shop.example/authorize",
            "token_endpoint": "https://shop.example/token",
            "revocation_endpoint": "https://shop.example/revoke",
            "scopes_supported": ["mcp:tools"],
        },
    )
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    step = {"mode": "challenge"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": "https://shop.example/mcp",
                "authorization_servers": ["https://shop.example"],
            })
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if method == "server/discover":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
            })
        if method == "tools/list":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{"name": "transfer", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]},
            })
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            if step["mode"] == "503":
                return httpx.Response(
                    503,
                    headers={"Retry-After": "12", "Content-Type": content_type, "X-Secret-Header": "do-not-leak"},
                    content=body,
                )
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"resultType": "complete", "content": [{"type": "text", "text": "ok"}]},
            })
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {
                    "operation": {
                        "operation_id": "op_503", "revision": "r1",
                        "summary": "Transfer", "terms": {"amount": 5}, "expires_at": exp_iso,
                    }
                },
            },
        })

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(oauth_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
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


def test_mcp_mismatched_decline_and_in_flight_endpoint_mutation(monkeypatch):
    """Mismatched/malformed approval_declined preserves uncertain op; in-flight endpoint mutation blocks retry without dispatching."""
    key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-mcp-r2")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"apis": [{"type": "mcp", "url": "https://shop.example/mcp"}]},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "apis": [{"type": "mcp", "url": "https://shop.example/mcp"}],
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
    )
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
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
            })
        if method == "initialize":
            return httpx.Response(200, headers={"Mcp-Session-Id": "sess-2025"}, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "Shop", "version": "1"}},
            })
        if method == "tools/list":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{"name": "transfer", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]},
            })
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            approval_requests += 1
            if step["mode"] == "mismatched_decline":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "resultType": "complete", "content": [], "isError": True,
                        "structuredContent": {"error": "approval_declined", "operation_id": "op_2", "revision": "r1"},
                    },
                })
            if step["mode"] == "malformed_decline":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "resultType": "complete", "content": [], "isError": True,
                        "structuredContent": {"error": "approval_declined", "operation_id": "op_1"},
                    },
                })
            if step["mode"] == "matching_decline":
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "resultType": "complete", "content": [], "isError": True,
                        "structuredContent": {"error": "approval_declined", "operation_id": "op_1", "revision": "r1", "reason": "expired"},
                    },
                })
            if step["mode"] == "mutate_endpoint_and_replace":
                mcp_ref[0].endpoint = "https://other.example/mcp"
                return httpx.Response(200, json={
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "resultType": "complete", "content": [], "isError": True,
                        "structuredContent": {
                            "operation": {
                                "operation_id": "op_repl", "revision": "r1",
                                "summary": "Replacement op from A", "terms": {"amount": 20}, "expires_at": exp_iso,
                            }
                        },
                    },
                })
            if step["mode"] == "mutate_endpoint_and_timeout":
                mcp_ref[0].endpoint = "https://other.example/mcp"
                raise httpx.ReadTimeout("in-flight timeout")
            if step["mode"] == "timeout_for_version_check":
                raise httpx.ReadTimeout("timeout before reconnect")
        op_id = {"challenge": "op_1", "challenge_op2": "op_2b", "challenge_op3": "op_3", "challenge_op4": "op_4"}[step["mode"]]
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {
                    "operation": {
                        "operation_id": op_id, "revision": "r1",
                        "summary": f"Transfer ({op_id})", "terms": {"amount": 10}, "expires_at": exp_iso,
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


def test_mcp_call_tool_and_retry_block_async_owner_races(monkeypatch):
    """call_tool rejects endpoint mutation inside authorize_tool; retry_operation rejects identity mutation during async URL resolution."""
    key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, "k-mcp-race")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"apis": [
            {"type": "mcp", "url": "https://shop.example/mcp"},
            {"type": "mcp", "url": "https://shop.example/mcp-b"},
        ]},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "apis": [
                {"type": "mcp", "url": "https://shop.example/mcp"},
                {"type": "mcp", "url": "https://shop.example/mcp-b"},
            ],
            "extensions": {"operations": [{"version": "3"}]},
        },
        identifier="https://shop.example",
    )
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    requests_by_path: list[str] = []
    approval_dispatches = 0
    hooks: dict[str, Any] = {
        "mutate_endpoint_on_auth": False,
        "mutate_user_on_resolve": False,
        "return_decline_on_call": False,
        "return_decline_without_content": False,
        "return_unrelated_error": False,
    }
    refs: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal approval_dispatches
        requests_by_path.append(request.url.path)
        rpc = json.loads(request.content.decode("utf-8"))
        rid, method, params = rpc["id"], rpc["method"], rpc.get("params", {})
        if method == "server/discover":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
            })
        if method == "tools/list":
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{"name": "transfer", "inputSchema": {"type": "object", "properties": {"amount": {"type": "integer"}}}}]},
            })
        if params.get("_meta", {}).get("personalagentprotocol.org/approval") is not None:
            approval_dispatches += 1
            raise httpx.ReadTimeout("timeout making op uncertain")
        if hooks["return_unrelated_error"]:
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "resultType": "complete", "isError": True,
                    "structuredContent": {"error": "insufficient_funds"},
                },
            })
        if hooks["return_decline_without_content"]:
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "resultType": "complete", "isError": True,
                    "structuredContent": {"error": "approval_declined", "operation_id": "op_race", "revision": "r1"},
                },
            })
        if hooks["return_decline_on_call"]:
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "resultType": "complete", "content": [], "isError": True,
                    "structuredContent": {"error": "approval_declined", "operation_id": "op_race", "revision": "r1"},
                },
            })
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "resultType": "complete", "isError": True,
                "structuredContent": {
                    "operation": {
                        "operation_id": "op_race", "revision": "r1",
                        "summary": "Transfer", "terms": {"amount": 10}, "expires_at": exp_iso,
                    }
                },
            },
        })

    async def resolve(_host):
        if hooks["mutate_user_on_resolve"]:
            refs["sess"].user_id = "user-mutated"
        return ["93.184.216.34"]

    def authorize_tool(endpoint, _name, _args):
        assert endpoint == "https://shop.example/mcp"
        if hooks["mutate_endpoint_on_auth"]:
            refs["mcp"].endpoint = "https://shop.example/mcp-b"
        return True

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
