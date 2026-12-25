"""End-to-end SDK recipe for OAuth, OpenAPI, MCP, UCP Ask/Catalog, and error handling.

This module shows how a host application composes `poppy_agent` modules while keeping
keys, OAuth tokens, destination allowlists, and exact-terms approvals outside
model-visible tool output. Its helpers are exercised directly in `tests/test_cli.py`.

Usage:
    python examples/authenticated_tools_recipe.py --check
"""
from __future__ import annotations

import argparse
import asyncio
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any

from poppy_agent import DiscoveryResult, OutcomeUnknownError, PoppyError
from poppy_agent.ask import AskContinuation, ask_business
from poppy_agent.catalog import search_catalog
from poppy_agent.conversation import (
    EventPage,
    OutcomeUnknown,
    Response,
    SignedOutConversation,
    Signer,
)
from poppy_agent.mcp import MCPClient
from poppy_agent.oauth import (
    DeviceSignIn,
    DirectSignIn,
    OAuthError,
    ScopeInput,
    Tokens,
    company_scopes,
    parse_scopes,
)
from poppy_agent.openapi import ReadOnlyAPI
from poppy_agent.session import SignedOutSession


def _safe(value: Any, *, limit: int = 200) -> str:
    text = str(value)
    rendered = "".join(
        f"\\u{ord(ch):04x}"
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp")
        else ch
        for ch in text[:limit]
    )
    return rendered + ("..." if len(text) > limit else "")


def _select_mcp_endpoint(company: DiscoveryResult, *, preferred: str | None = None) -> str:
    apis = company.interfaces.get("apis", [])
    endpoints = [
        entry["url"]
        for entry in apis
        if isinstance(entry, dict) and entry.get("type") == "mcp" and isinstance(entry.get("url"), str)
    ]
    if preferred is not None:
        if preferred not in endpoints:
            raise ValueError(f"Preferred MCP endpoint is not advertised: {preferred}")
        return preferred
    if not endpoints:
        raise ValueError("Company does not advertise an MCP endpoint")
    if len(endpoints) > 1:
        raise ValueError("Company advertises multiple MCP endpoints; pass mcp_endpoint explicitly")
    return endpoints[0]


async def sign_in_with_device_flow(
    company: DiscoveryResult,
    *,
    client_id: str,
    signer: Signer,
    pairwise_user_id: str,
    scopes: ScopeInput,
    authorize_destination: Callable[[str], bool] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Tokens:
    """Run OAuth 2.0 Device Authorization + DPoP in a private operator terminal."""
    advertised = company_scopes(company)
    print("Advertised scopes:", ", ".join(_safe(s) for s in sorted(advertised)))

    client = DeviceSignIn(company, client_id, signer, authorize_destination=authorize_destination)
    try:
        details = await client.start(scopes)
        print(f"Visit {_safe(details['verification_uri'])} and enter code {_safe(details['user_code'])}")
        while True:
            if client.poll_after:
                await sleep(client.poll_after)
            try:
                polled = await client.poll()
                if polled is not None:
                    tokens = polled
                    break
            except OAuthError as exc:
                if exc.code not in ("authorization_pending", "slow_down", "poll_too_early", "retry_later"):
                    raise
                if exc.retry_after:
                    await sleep(exc.retry_after)
        tokens.bind_user(pairwise_user_id)
        return tokens
    finally:
        await client.aclose()


async def refresh_and_persist_tokens(
    oauth_client: DeviceSignIn | DirectSignIn,
    *,
    load_tokens: Callable[[], Tokens],
    persist_tokens: Callable[[Tokens, str | None], None],
    scopes: ScopeInput,
    resource: str | None,
    pairwise_user_id: str,
    refresh_lock: asyncio.Lock,
) -> Tokens:
    """Refresh the authoritative stored OAuth credential with crash-safe state transitions.

    The caller supplies a per-credential ``refresh_lock`` and ``load_tokens`` / ``persist_tokens``
    store callbacks. Loading the authoritative credential *inside* ``refresh_lock`` ensures
    concurrent callers never replay a stale deserialized refresh token or overwrite a newer
    persisted replacement.

    1. Acquires ``refresh_lock`` and loads the latest durable ``Tokens`` snapshot.
    2. Validates user binding, readiness, and granted scopes BEFORE mutating durable state.
    3. Persists ``refresh_status="unknown"`` BEFORE dispatch so a crash or indeterminate network
       outcome prevents replaying a potentially consumed refresh token after restart.
    4. Restores ``"ready"`` on pre-dispatch errors/cancellation where the SDK rolled back
       ``refresh_status``, or persists the replacement immediately on success.
    """
    async with refresh_lock:
        current_tokens = load_tokens()
        current_tokens.bind_user(pairwise_user_id)
        if current_tokens.refresh_status == "replaced":
            raise OAuthError("refresh_token_replaced")
        if current_tokens.refresh_status == "revoked":
            raise OAuthError("refresh_token_revoked")
        if current_tokens.refresh_status != "ready":
            raise OAuthError("refresh_outcome_unknown")
        needed = parse_scopes(scopes)
        if not needed <= current_tokens.grant_scopes:
            raise ValueError("Granted scopes do not cover the requested scopes; sign in again")
        persist_tokens(current_tokens, "unknown")
        try:
            refreshed = await oauth_client.refresh(current_tokens, scopes=scopes, resource=resource)
        except BaseException as exc:
            if current_tokens.refresh_status == "ready":
                persist_tokens(current_tokens, "ready")
            elif isinstance(exc, OAuthError) and exc.code == "refresh_outcome_unknown":
                persist_tokens(current_tokens, "unknown")
                print("OAuth refresh outcome unknown; durable credential kept in 'unknown' state until reconciled.")
            raise
        persist_tokens(refreshed, None)
        return refreshed


async def read_openapi_and_mcp(
    domain: str,
    *,
    company: DiscoveryResult,
    client_id: str,
    signer: Signer,
    pairwise_user_id: str | Callable[[str], Awaitable[str]],
    account_tokens: Tokens,
    openapi_operation_id: str,
    openapi_scopes: ScopeInput,
    openapi_parameters: dict[str, Any] | None = None,
    mcp_scopes: ScopeInput,
    refresh_for_resource: Callable[[ScopeInput, str | None], Awaitable[Tokens]],
    authorize_openapi_account: Callable[[str], bool],
    authorize_mcp_account: Callable[[str, str, frozenset[str]], bool],
    authorize_mcp_tool: Callable[[str, str, dict[str, Any]], bool],
    authorize_destination: Callable[[str], bool] | None = None,
    mcp_endpoint: str | None = None,
) -> dict[str, Any]:
    """Reuse a validated DiscoveryResult for read-only OpenAPI and resource-bound MCP reads.

    Host contract:
    - Keep `enable_operations=False` (the default) on sessions that perform read-only OpenAPI GETs.
    - Check `task_coverage()` before issuing requests.
    - `refresh_for_resource` MUST persist rotated credentials immediately inside the host layer;
      credentials are never returned in the tool-facing result dictionary.
    """
    current_tokens = account_tokens
    async with SignedOutSession(
        domain,
        client_id=client_id,
        pairwise_user_id=pairwise_user_id,
        signer=signer,
        company=company,
        authorize_destination=authorize_destination,
    ) as session:
        coverage = await session.task_coverage()
        if coverage is not None and coverage.get("excluded_tasks"):
            print("Excluded tasks:", ", ".join(_safe(t) for t in coverage["excluded_tasks"]))

        # 1. Signed-in read-only OpenAPI GET (verify both resource and active scope subset)
        api = await ReadOnlyAPI.load(session, authorize_destination=authorize_destination)
        available_ops = [op["operation_id"] for op in api.account_operations()]
        openapi_resource = await api.resource_for(openapi_operation_id, authorize_destination=authorize_destination)
        needed_openapi = parse_scopes(openapi_scopes)
        if openapi_resource != current_tokens.resource or not needed_openapi <= current_tokens.scopes:
            if not needed_openapi <= current_tokens.grant_scopes:
                raise ValueError("Granted scopes do not cover required OpenAPI scopes; sign in again")
            current_tokens = await refresh_for_resource(openapi_scopes, openapi_resource)
        openapi_resp = await api.signed_in_get(
            openapi_operation_id,
            current_tokens,
            parameters=openapi_parameters,
            authorize_account=authorize_openapi_account,
            authorize_destination=authorize_destination,
        )

        # 2. Resource-bound MCP connection with explicit host-owned callbacks
        selected_mcp = _select_mcp_endpoint(company, preferred=mcp_endpoint)
        mcp = MCPClient(session, selected_mcp, authorize_tool=authorize_mcp_tool)
        try:
            mcp_resource = await mcp.account_resource()
            needed_mcp = parse_scopes(mcp_scopes)
            if mcp_resource != current_tokens.resource or not needed_mcp <= current_tokens.scopes:
                if not needed_mcp <= current_tokens.grant_scopes:
                    raise ValueError("Granted scopes do not cover required MCP scopes; sign in again")
                current_tokens = await refresh_for_resource(mcp_scopes, mcp_resource)
            await mcp.attach_account(
                current_tokens,
                required_scopes=mcp_scopes,
                authorize_account=authorize_mcp_account,
            )
            connect_info = await mcp.connect()
            tools_page = await mcp.list_tools()
        finally:
            await mcp.close()

        return {
            "openapi_account_operations": available_ops,
            "openapi_data": openapi_resp.data,
            "mcp_protocol_version": connect_info["protocol_version"],
            "mcp_tools": [t["name"] for t in tools_page["tools"]],
        }


async def ucp_ask_and_catalog(
    domain: str,
    *,
    platform_profile_url: str,
    client_id: str,
    signer: Signer,
    pairwise_user_id: str | Callable[[str], Awaitable[str]],
    authorize_destination: Callable[[str], bool] | None = None,
) -> tuple[str, AskContinuation | None, dict[str, Any]]:
    """Query UCP Ask (preserving the latest single-use continuation) and UCP Catalog."""
    first = await ask_business(
        domain,
        "What is your return window for outerwear?",
        platform_profile_url=platform_profile_url,
        client_id=client_id,
        pairwise_user_id=pairwise_user_id,
        signer=signer,
        authorize_destination=authorize_destination,
    )
    latest_continuation: AskContinuation | None = first.continuation
    if latest_continuation is not None:
        follow_up = await ask_business(
            domain,
            "Does that include sale items?",
            platform_profile_url=platform_profile_url,
            client_id=client_id,
            pairwise_user_id=pairwise_user_id,
            signer=signer,
            authorize_destination=authorize_destination,
            continuation=latest_continuation,
        )
        answer_text = follow_up.answer
        latest_continuation = follow_up.continuation
    else:
        answer_text = first.answer

    catalog = await search_catalog(
        domain,
        "waterproof shell jacket",
        platform_profile_url=platform_profile_url,
        client_id=client_id,
        pairwise_user_id=pairwise_user_id,
        signer=signer,
        authorize_destination=authorize_destination,
    )
    return answer_text, latest_continuation, catalog


async def send_with_outcome_guard(
    conv: SignedOutConversation,
    text: str,
    *,
    deliver_events: Callable[[Response], None],
) -> str:
    """Send a conversation message, acknowledge only after host delivery, and guard OutcomeUnknown."""
    try:
        page = await conv.send(text)
    except OutcomeUnknown as exc:
        print(f"Delivery unknown; retry only with message_id={_safe(exc.message_id)}")
        return f"unknown:{exc.message_id}"
    except OutcomeUnknownError as exc:
        print(f"Remote outcome unknown (do not blindly retry): {_safe(exc)}")
        return "unknown"
    except PoppyError as exc:
        print(f"Poppy SDK error: {_safe(exc)}")
        return "error"
    deliver_events(page)
    conv.acknowledge_events()
    count = len(page.events) if isinstance(page, EventPage) else 0
    return f"delivered:{count}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Authenticated Poppy SDK recipe (import & structure check).")
    parser.add_argument("--check", action="store_true", help="Verify all SDK imports and helper definitions")
    args = parser.parse_args()
    if args.check:
        print("Recipe imports and definitions verified.")
        return 0
    print("Reference recipe; run tests/test_cli.py to exercise its helpers or examples/local_conversation_demo.py for an offline TLS walkthrough.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
