"""Local TLS Poppy 1.0 wire-conformance suite and Milestone 1 hardening regression tests."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

import poppy_agent
import poppy_agent.ask as ask_module
import poppy_agent.catalog as catalog_module
import poppy_agent.mcp as mcp_module
import poppy_agent.oauth as oauth_module
import poppy_agent.openapi as openapi_module
import poppy_agent.session as session_module
from poppy_agent import DiscoveryError, discover_async
from poppy_agent._ask_result import parse_ask_response
from poppy_agent._page_content import extract_page_content
from poppy_agent.browser import join_browser
from poppy_agent.conversation import OutcomeUnknown, ProtocolError, RetryLater, SignedOutConversation, Signer
from poppy_agent.mcp import MCPClient
from poppy_agent.oauth import DeviceSignIn, DirectSignIn, OAuthError, Tokens, company_scopes
from poppy_agent.openapi import OpenAPIError, ReadOnlyAPI
from poppy_agent.session import SignedOutSession

from ._conformance_company import ConformanceTLSServer, make_ed25519_operator_signer


@pytest.fixture(scope="module")
def rsa_identity_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _BrowserPage:
    def __init__(self, url: str, code: str) -> None:
        self.url = url
        self._code = code
        self.submitted = False
        self.closed = False

    async def read_code(self) -> str:
        return self._code

    async def submit(self) -> None:
        self.submitted = True

    async def aclose(self) -> None:
        self.closed = True


class _Browser:
    def __init__(self, code: str) -> None:
        self._code = code
        self.page: _BrowserPage | None = None
        self.discarded = False

    async def open_join(self, endpoint: str) -> _BrowserPage:
        self.page = _BrowserPage(endpoint, self._code)
        return self.page

    async def discard(self) -> None:
        self.discarded = True


@pytest.mark.parametrize("alg", ["ES256", "PS384"])
def test_conformance_wire_es256_and_ps384(monkeypatch, tmp_path, rsa_identity_key, alg):
    """Exercise full Poppy 1.0 wire lifecycle over real TLS and grade against conformance oracle."""
    identity_key = ec.generate_private_key(ec.SECP256R1()) if alg == "ES256" else rsa_identity_key
    op_key = ed25519.Ed25519PrivateKey.generate()
    op_signer = make_ed25519_operator_signer(op_key)
    server = ConformanceTLSServer(tmp_path, identity_key, f"key-{alg.lower()}", operator_pub=op_key.public_key())

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", server.make_client)
    monkeypatch.setattr(session_module, "_safe_client", server.make_client)
    monkeypatch.setattr(oauth_module, "_safe_client", server.make_client)
    monkeypatch.setattr(openapi_module, "_safe_client", server.make_client)

    client_id = "https://agent.example/client.json"
    signer = Signer(identity_key, f"key-{alg.lower()}")
    allow_all = lambda _url: True

    async def pairwise(issuer: str) -> str:
        return f"user-for-{issuer}"

    async def exercise():
        await server.start()
        try:
            # 1. Discovery + scope merge (§3, §4.7)
            company_a = await discover_async("company-a.example", authorize_url=allow_all)
            assert company_a.protocol_version == "1.0"
            merged = company_scopes(company_a)
            assert merged["orders:read"]["description"] == "Read your orders"
            assert merged["orders:read"]["hint"] == {"changes": "none", "personal_data": True}

            # 2. Direct Sign-In (PAR + PKCE + DPoP + DPoP-Nonce persistence) + Refresh + Revoke
            direct = DirectSignIn(
                company_a, client_id, signer,
                redirect_uri="http://127.0.0.1:8765/callback",
                registered_redirect_uris=["http://127.0.0.1/callback"],
                authorize_callback=lambda prov: prov == "trusted",
                authorize_destination=allow_all,
            )
            started = await direct.start(["orders:read", "poppy:browser-sign-in"])
            q = dict(parse_qsl(urlsplit(started["authorization_url"]).query))
            assert "request_uri" in q
            par_form = server.par_requests[q["request_uri"]]
            callback = f"http://127.0.0.1:8765/callback?code=auth-code-1&state={par_form['state']}&iss={company_a.identifier}"
            default_tokens = await direct.finish(callback, provenance="trusted")
            default_tokens.bind_user(await pairwise(company_a.identifier))
            assert default_tokens.dpop_nonce("https://auth.company-a.example/token") is not None

            mcp_tokens = await direct.refresh(default_tokens, scopes=["orders:read"], resource="https://company-a.example/mcp")
            assert mcp_tokens.resource == "https://company-a.example/mcp"
            await direct.aclose()

            # 3. Device Sign-In
            device = DeviceSignIn(company_a, client_id, signer, authorize_destination=allow_all)
            dev_start = await device.start(["orders:read"])
            assert dev_start["user_code"] == "ABCD-EFGH"
            device._next_poll = 0.0
            with pytest.raises(OAuthError) as pending:
                await device.poll()
            assert pending.value.code == "authorization_pending"
            device._next_poll = 0.0
            dev_tokens = await device.poll()
            assert dev_tokens is not None
            await device.revoke(dev_tokens)
            await device.aclose()

            # Issue fresh tokens cleanly via a single DirectSignIn
            d2 = DirectSignIn(
                company_a, client_id, signer,
                redirect_uri="http://127.0.0.1:8765/callback",
                registered_redirect_uris=["http://127.0.0.1/callback"],
                authorize_callback=lambda prov: prov == "trusted",
                authorize_destination=allow_all,
            )
            s2 = await d2.start(["orders:read", "poppy:browser-sign-in", "mcp:tools"])
            q2 = dict(parse_qsl(urlsplit(s2["authorization_url"]).query))
            par2 = server.par_requests[q2["request_uri"]]
            acct_tokens = await d2.finish(
                f"http://127.0.0.1:8765/callback?code=c2&state={par2['state']}&iss={company_a.identifier}",
                provenance="trusted",
            )
            acct_tokens.bind_user(await pairwise(company_a.identifier))
            mcp_service_tokens = await d2.refresh(acct_tokens, scopes=["mcp:tools", "orders:read"], resource="https://company-a.example/mcp")
            s3 = await d2.start(["orders:read", "poppy:browser-sign-in"])
            q3 = dict(parse_qsl(urlsplit(s3["authorization_url"]).query))
            par3 = server.par_requests[q3["request_uri"]]
            live_default = await d2.finish(
                f"http://127.0.0.1:8765/callback?code=c3&state={par3['state']}&iss={company_a.identifier}",
                provenance="trusted",
            )
            live_default.bind_user(await pairwise(company_a.identifier))
            await d2.aclose()

            # 4. SignedOutSession: tasks, skill, page (HTML5 optional-end hidden fix), OpenAPI (optional header + signed-in DPoP), feedback, browser join
            async with SignedOutSession(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, operator_signer=op_signer,
            ) as sess:
                cov = await sess.task_coverage()
                assert cov is not None
                skill = await sess.read_skill("returns")
                assert "30 days" in skill
                page = await sess.read_page("https://company-a.example/help", authorize_page=allow_all)
                assert "Shipping takes 2 business days." in page["text"]
                assert "Menu 1" not in page["text"]

                api = await ReadOnlyAPI.load(sess, authorize_destination=allow_all)
                assert [op["operation_id"] for op in api.operations()] == ["list_items"]
                r_anon = await api.get("list_items")
                assert r_anon.data == {"items": ["jacket"]}
                r_acct = await api.signed_in_get("list_orders", live_default, authorize_account=allow_all)
                assert r_acct.data == {"orders": ["ord-1"]}
                # Second signed-in call must reuse cached DPoP-Nonce without extra 401
                r_acct2 = await api.signed_in_get("list_orders", live_default, authorize_account=allow_all)
                assert r_acct2.data == {"orders": ["ord-1"]}

                fb = await sess.send_feedback("Track parcel", "Need live parcel tracking", authorize_report=lambda *_: True)
                assert fb is None

                browser = _Browser(server.browser_code)
                await join_browser(sess, browser, tokens=live_default, authorize_account=lambda *_: True)
                assert browser.page is not None and browser.page.submitted and browser.page.closed

            # 5. MCP 2026-07-28 + Operations v3 + subset scopes + DPoP nonce retry on tools/call
            async with SignedOutSession(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, enable_operations=True, operator_signer=op_signer,
            ) as mcp_sess:
                await mcp_sess.task_coverage()
                mcp = MCPClient(mcp_sess, "https://company-a.example/mcp", authorize_tool=lambda *_: True, enable_operations=True)
                # Subset scope: mcp_service_tokens carries {mcp:tools, orders:read}; require only {mcp:tools}
                await mcp.attach_account(mcp_service_tokens, required_scopes={"mcp:tools"}, authorize_account=lambda *_: True)
                info = await mcp.connect()
                assert info["protocol_version"] == "2026-07-28"
                await mcp.list_tools()
                challenge = await mcp.call_tool("cancel_order", {"order_id": "ord-1"})
                assert challenge["isError"] is True
                pending_op = mcp.pending_operation()
                assert pending_op is not None and pending_op["operation_id"] == "mcp_op_1"
                approved = await mcp.approve_operation(
                    "mcp_op_1", "rev_1", authorize=lambda _: True, input_type="biometric", reference="ledger_1"
                )
                assert approved["content"][0]["text"] == "Order cancelled"
                assert server.op_approved_mcp is True
                await mcp.close()

            # 6. SignedOutConversation: wait=None bare {conversation_id}, cursor="", signed-in Operations v3 + session_ended survival, links/disclosures, handoff, close
            async with SignedOutConversation(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, operator_signer=op_signer,
            ) as nowait_conv:
                r = await nowait_conv.send("Quick note", wait=None)
                assert r.conversation_id == "cnv_nowait"
                ep = await nowait_conv.read_events(wait=0)
                assert ep.cursor is None and ep.events == []

            async with SignedOutConversation(
                "company-a.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all,
                enable_operations=True, enable_links=True, enable_disclosures=True, operator_signer=op_signer,
            ) as conv:
                await conv.task_coverage()
                await conv.attach_account(live_default, account_key="acct-1", required_scopes={"orders:read"}, authorize_account=lambda *_: True)
                p = await conv.send(
                    "Please refund ord-1",
                    context={"locale": "en-US", "time_zone": "America/New_York", "user_available": True},
                    wait=0,
                )
                assert p.events[0]["message"]["extensions"]["links"]["items"][0]["title"] == "Policy"
                assert p.events[0]["message"]["extensions"]["disclosures"]["items"][0]["text"] == "Automated assistant"
                conv.acknowledge_events()
                op = conv.pending_operation()
                assert op is not None and op["operation_id"] == "conv_op_1"
                # Server injects 400 session_ended on first approval -> SDK rotates sid and retries once!
                await conv.approve_operation("conv_op_1", "rev_1", authorize=lambda _: True, input_type="tap", reference="ref_99")
                assert server.op_approved_conv is True
                await conv.request_handoff()
                await conv.close()

            # 7. Company B for 2-Company pairwise User ID & delegated-key isolation check
            async with SignedOutConversation(
                "company-b.example", client_id=client_id, pairwise_user_id=pairwise,
                signer=signer, authorize_destination=allow_all, operator_signer=op_signer,
            ) as conv_b:
                await conv_b.send("Hello Company B", wait=0)
        finally:
            await server.close()

    asyncio.run(exercise())
    verdicts = server.oracle.grade()
    assert not server.oracle.failures, f"Conformance violations: {server.oracle.failures}"
    for key in (
        "session.valid", "delegation.verified-jwks", "session.ath",
        "session.extensions-constant", "session.not-on-documents",
        "session.operator-signature-covers", "client-assertion.valid",
        "dpop.valid", "tasks.token", "skills.credentials",
        "pairwise.user-id", "pairwise.delegated-key",
        "schema.conversation-request", "schema.conversation-message-request",
        "schema.conversation-action-request", "schema.approval",
        "schema.feedback-report", "schema.browser-session-authorize",
        "conversation.request-id-unique",
    ):
        assert verdicts.get(key) == "PASS", f"Rule {key} verdict was {verdicts.get(key)}"
    # Verify DPoP-Nonce was cached and sent on every subsequent resource/MCP request after the initial challenge!
    for bucket in ("company-a", "mcp"):
        seen_nonces = server.dpop_nonce_seen_by_bucket.get(bucket, [])
        assert len(seen_nonces) >= 2 and all(n is not None for n in seen_nonces), f"Dropped DPoP nonce on {bucket}: {seen_nonces}"


def test_well_known_traversal_and_trailing_slash_hardening(monkeypatch):
    """P0: Prevent /.well-known/ path traversal and strip trailing slashes per RFC 8414/9728 §3.1."""
    from poppy_agent import _well_known_url

    assert _well_known_url("https://auth.example.com/", "oauth-authorization-server") == (
        "https://auth.example.com/.well-known/oauth-authorization-server"
    )
    assert _well_known_url("https://auth.example.com/tenant/", "oauth-authorization-server") == (
        "https://auth.example.com/.well-known/oauth-authorization-server/tenant"
    )
    for bad in (
        "https://shared.example/../../user/evil-as.json",
        "https://shared.example/%2e%2e/evil.json",
        "https://shared.example/%252e%252e/evil.json",
        "https://shared.example/a//b",
        "https://shared.example/a\\b",
        "https://shared.example/a\r\nb",
        "https://shared.example/\x00bad",
    ):
        with pytest.raises(ValueError):
            _well_known_url(bad, "oauth-authorization-server")


def test_discovery_validates_logo_tasks_extensions_urls(monkeypatch):
    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)

    for bad_doc in (
        {"protocol_version": "1.0", "organization": {"name": "X", "domain": "example.com", "logo_uri": "http://example.com/a.png"}, "web": {}},
        {"protocol_version": "1.0", "organization": {"name": "X", "domain": "example.com"}, "web": {}, "tasks": {"endpoint": "javascript:alert(1)"}},
        {"protocol_version": "1.0", "organization": {"name": "X", "domain": "example.com"}, "web": {}, "extensions": {"operations": [{"version": "3", "endpoint": "http://example.com/ops"}]}},
    ):
        monkeypatch.setattr(
            poppy_agent, "_safe_client",
            lambda doc=bad_doc, **kw: httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=doc))),
        )
        with pytest.raises(DiscoveryError) as err:
            asyncio.run(discover_async("example.com"))
        assert err.value.code == "invalid_document"


def test_oauth_pre_dispatch_error_preserves_refresh_status_and_blocks_browser_scope(monkeypatch):
    """P1: Pre-dispatch DNS/policy errors must not brick refresh_status='unknown'; block poppy:browser-sign-in without endpoint."""
    key = ec.generate_private_key(ec.SECP256R1())
    company = SimpleNamespace(
        identifier="https://auth.example.com",
        organization={"name": "Ex", "domain": "example.com"},
        document={"web": {}},
        issuer_metadata={
            "issuer": "https://auth.example.com",
            "authorization_endpoint": "https://auth.example.com/authorize",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "revocation_endpoint": "https://auth.example.com/revoke",
            "grant_types_supported": ["authorization_code", "urn:ietf:params:oauth:grant-type:device_code", "refresh_token"],
        },
    )
    tokens = Tokens(
        "acc", "Bearer", "ref", frozenset({"orders:read"}), None,
        issuer="https://auth.example.com", client_id="https://agent.example/c.json", user_id="u1",
    )

    async def fail_dns(_url):
        raise DiscoveryError("unsafe_address", "DNS outage")

    monkeypatch.setattr(oauth_module, "_assert_safe_url", fail_dns)
    client = DeviceSignIn(company, "https://agent.example/c.json", Signer(key, "k1"))
    with pytest.raises(DiscoveryError):
        asyncio.run(client.refresh(tokens))
    assert tokens.refresh_status == "ready"
    with pytest.raises(DiscoveryError):
        asyncio.run(client.revoke(tokens))
    assert tokens.refresh_status == "ready"

    # poppy:browser-sign-in without web.browser_session_endpoint is rejected
    with pytest.raises(OAuthError) as err:
        asyncio.run(client.start(["poppy:browser-sign-in"]))
    assert err.value.code == "invalid_scope"

    direct = DirectSignIn(
        company, "https://agent.example/c.json", Signer(key, "k1"),
        redirect_uri="http://127.0.0.1/callback", registered_redirect_uris=["http://127.0.0.1/callback"],
        authorize_callback=lambda _: True,
    )
    with pytest.raises(OAuthError) as err2:
        asyncio.run(direct.start(["poppy:browser-sign-in"]))
    assert err2.value.code == "invalid_scope"
    asyncio.run(client.aclose())
    asyncio.run(direct.aclose())


def test_strict_remote_json_rejects_nan_and_deep_nesting():
    """P1: Reject NaN/Infinity and overly nested JSON before RecursionError or deepcopy crash."""
    from poppy_agent import _parse_json_strict

    with pytest.raises(ValueError):
        _parse_json_strict(b'{"x": NaN}')
    with pytest.raises(ValueError):
        _parse_json_strict(b'{"x": Infinity}')
    with pytest.raises(ValueError, match="nesting"):
        _parse_json_strict(b"[" * 100 + b"]" * 100)
    with pytest.raises(ValueError, match="nesting"):
        _parse_json_strict(b"[" * 5000 + b"]" * 5000)


def test_conversation_cursor_expired_on_post_unwedges_on_retry(monkeypatch):
    """P0: 410 cursor_expired on POST drops stale query cursor on retry while keeping id + as_of_cursor."""
    calls: list[tuple[dict[str, str], dict[str, object]]] = []
    page = {"conversation_id": "cnv_1", "cursor": "cur_1", "events": [],
            "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent"}

    async def discover(_domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"name": "Ex", "domain": "example.com"},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]},
        })

    async def safe(_url):
        pass

    async def handler(req: httpx.Request):
        if req.url.path == "/conversations":
            return httpx.Response(201, json=page)
        calls.append((dict(req.url.params), json.loads(req.content)))
        if len(calls) == 1:
            return httpx.Response(410, json={"error": "cursor_expired"})
        assert "cursor" not in req.url.params
        return httpx.Response(202, json={**page, "cursor": "cur_2"})

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u1", signer=Signer(ec.generate_private_key(ec.SECP256R1()), "k1"),
        ) as conv:
            await conv.send("hi", wait=0)
            with pytest.raises(OutcomeUnknown) as unk:
                await conv.send("follow up", wait=0, message_id="m2")
            assert unk.value.message_id == "m2"
            res = await conv.retry_message()
            assert res.cursor == "cur_2" and conv.uncertain_message_id is None

    asyncio.run(run())
    assert len(calls) == 2
    assert calls[0][0]["cursor"] == "cur_1"
    assert "cursor" not in calls[1][0]
    assert calls[0][1] == calls[1][1]  # Body (including id & as_of_cursor) unchanged!


def test_conversation_hardening_context_direct_mode_and_sanitization(monkeypatch):
    """Verify strict BCP 47/IANA context, direct-mode send guard, author.image/links/declined/summary sanitization."""
    key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(ValueError, match="HTTPS"):
        SignedOutConversation("example.com", client_id="not-a-url", pairwise_user_id="u", signer=Signer(key, "k"))
    with pytest.raises(ValueError, match="HTTPS"):
        SignedOutSession("example.com", client_id="http://agent.example/c.json", pairwise_user_id="u", signer=Signer(key, "k"))
    with pytest.raises(ValueError, match="browser-control"):
        SignedOutSession("example.com", client_id="https://agent.example/c.json", pairwise_user_id="u", signer=Signer(key, "k"), extensions='"browser-control";v="1"')
    with pytest.raises(ValueError, match="enable_operations"):
        SignedOutSession("example.com", client_id="https://agent.example/c.json", pairwise_user_id="u", signer=Signer(key, "k"), extensions='"operations";v="3"')

    now = datetime.now(timezone.utc).isoformat()
    exp = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    direct_page = {"conversation_id": "cnv_d", "cursor": "c1", "events": [],
                   "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "human"}
    msg_page = {
        "conversation_id": "cnv_1", "cursor": "c1",
        "events": [{
            "id": "e1", "type": "message", "created_at": now,
            "message": {
                "id": "m1", "role": "company",
                "author": {"type": "agent", "image": "javascript:alert(1)"},
                "text": "Hi",
                "extensions": {
                    "links": {"items": [{"url": "https://example.com/a", "title": "   "}]},
                    "operations": {
                        "declined": {
                            "operation_id": "op1", "revision": "r1", "reason": "",
                            "alternative": {"references": [{"type": "web", "url": "javascript:bad"}, {"type": "web", "url": "https://example.com/alt"}]},
                        },
                        "operation": {"operation_id": "op2", "revision": "r1", "summary": "", "terms": {}, "expires_at": exp},
                    },
                },
            },
        }],
        "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
    }

    async def discover(_domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"name": "Ex", "domain": "example.com"},
            "extensions": {"links": [{"version": "1"}], "operations": [{"version": "3"}]},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]},
        })

    async def safe(_url):
        pass

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe)
    monkeypatch.setattr(
        poppy_agent, "_safe_client",
        lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(201, json=direct_page if b"parent_conversation_id" in req.content else msg_page)
        )),
    )

    async def run():
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u", signer=Signer(key, "k"), enable_links=True, enable_operations=True,
        ) as conv:
            for bad_ctx in ({"locale": "---"}, {"locale": "123"}, {"locale": "en-u-a-u-b"}, {"time_zone": "Mars/Olympus"}):
                with pytest.raises(ValueError):
                    await conv.send("hi", context=bad_ctx, wait=0)
            # Empty operation.summary triggers ProtocolError during capture
            with pytest.raises(OutcomeUnknown):
                await conv.send("hi", wait=0)

        # Without operations enabled, extensions.operations is stripped, bad author.image & empty link title stripped
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u", signer=Signer(key, "k"), enable_links=True, enable_operations=False,
        ) as conv2:
            p = await conv2.send("hi", wait=0)
            msg = p.events[0]["message"]
            assert "image" not in msg["author"]
            assert msg["extensions"]["links"]["items"] == [{"url": "https://example.com/a"}]
            assert "operations" not in msg["extensions"]

        # Direct conversation blocks agent send() after opening
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u", signer=Signer(key, "k"),
        ) as dconv:
            await dconv.start_direct("parent_1", text="user hello", wait=0)
            with pytest.raises(ValueError, match="send_user"):
                await dconv.send("agent intrusion", wait=0)

    asyncio.run(run())


def test_session_04_upgrade_operator_multi_label_and_feedback_dedup(monkeypatch):
    """Verify 0.4->1.0 version upgrade, multi-label operator signature check, and cross-sid feedback dedup."""
    from poppy_agent.session import _OperatorSignatureError, _sign_operator_request

    # Multi-label operator signature: if ANY label omits poppy-session, reject
    bad_signer = lambda m, u, h, b: {
        "Signature-Input": 'sig1=("@method"), sig2=("poppy-session")',
        "Signature": "sig1=:AAAA:, sig2=:BBBB:",
    }
    with pytest.raises(_OperatorSignatureError):
        _sign_operator_request(bad_signer, "GET", "https://example.com/x", {"Poppy-Session": "tok"})

    # 0.4 -> 1.0 upgrade on version_unsupported
    versions = iter(["0.4", "1.0"])
    seen_versions: list[str] = []

    async def discover(_domain):
        ver = next(versions)
        return SimpleNamespace(
            protocol_version=ver, identifier="https://example.com",
            source_url="https://example.com/.well-known/poppy.json",
            organization={"name": "Ex", "domain": "example.com"},
            document={"apis": [{"type": "openapi", "url": "https://example.com/openapi.json"}]},
        )

    async def safe(_url):
        pass

    def handler(req: httpx.Request):
        seen_versions.append(req.headers["poppy-version"])
        if req.headers["poppy-version"] == "0.4":
            return httpx.Response(400, json={"error": "version_unsupported"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(session_module, "discover_async", discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *a: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        async with SignedOutSession(
            "example.com", client_id="https://agent.example/c.json", pairwise_user_id="u",
            signer=Signer(ec.generate_private_key(ec.SECP256R1()), "k"), allow_legacy_openapi=True,
        ) as s:
            await s.task_coverage()
            with pytest.raises(ProtocolError) as err:
                await s._request("GET", "https://example.com/api", authorize_url=lambda _: True, legacy_openapi=True)
            assert err.value.code == "coverage_required"
            assert s.selected_version == "1.0"
            await s.task_coverage()
            res = await s.request("GET", "https://example.com/api", authorize_url=lambda _: True)
            assert res.data == {"ok": True}

    asyncio.run(run())
    assert seen_versions == ["0.4", "1.0"]


def test_ucp_cancelled_owner_does_not_cancel_waiters_and_ask_hardening(monkeypatch):
    """Verify _cached_schema_registry owner cancellation recovery, Ask HTTPS link filter, and HTML5 hidden extraction."""
    monkeypatch.setattr(catalog_module, "_registry_cache", {})
    monkeypatch.setattr(catalog_module, "_registry_pending", {})
    entered = asyncio.Event()
    calls = 0

    async def slow_load(_client, _roots):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await asyncio.sleep(5)
        return ("registry", {})

    monkeypatch.setattr(catalog_module, "_schema_registry", slow_load)

    async def run():
        t1 = asyncio.create_task(catalog_module._cached_schema_registry(object(), [catalog_module.SCHEMA]))
        await entered.wait()
        t2 = asyncio.create_task(catalog_module._cached_schema_registry(object(), [catalog_module.SCHEMA]))
        await asyncio.sleep(0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        res = await t2
        assert res == ("registry", {})

    asyncio.run(run())
    assert calls == 2

    # Ask links filter strips javascript: / http: links while preserving HTTPS
    ans = parse_ask_response({
        "answer": {"plain": "Hello"},
        "links": [
            {"type": "web", "url": "javascript:alert(1)", "title": "bad"},
            {"type": "web", "url": "http://example.com/plain", "title": "http"},
            {"type": "web", "url": "https://example.com/ok", "title": "ok"},
        ],
    }, binding=("id",))
    assert ans.links == [{"type": "web", "url": "https://example.com/ok", "title": "ok"}]

    # HTML5 optional end tags inside hidden containers do not swallow subsequent content
    extracted = extract_page_content(
        b"<nav aria-hidden='true'><ul><li>Item 1<li>Item 2</ul></nav><main><h1>Help</h1><p>Visible text.</p></main>",
        "text/html; charset=utf-8",
    )
    assert "Visible text." in extracted["text"] and "Item 1" not in extracted["text"]

    # Case-insensitive UCP Ask domain advertisement
    company = SimpleNamespace(
        organization={"domain": "Example.COM"},
        document={"agent": {"protocols": [{"type": "ucp", "endpoint": "https://example.com/.well-known/ucp"}]}},
    )
    ask_module._advertised(company)


def test_openapi_challenge_supports_dpop_and_multi_param_headers(monkeypatch):
    """Verify ReadOnlyAPI.challenge_signed_in_get supports DPoP and RFC 9110 realm/error/resource_metadata params."""
    company = SimpleNamespace(
        protocol_version="1.0", organization={"domain": "example.com"},
        source_url="https://example.com/.well-known/poppy.json", identifier="https://issuer.example", document={"apis": []},
    )
    async def discover(_): return company
    async def safe(_): pass
    async def fetch(*args, **kwargs):
        return {"resource": "https://example.com/service", "authorization_servers": [company.identifier]}, None

    def handler(req: httpx.Request):
        if "authorization" not in req.headers:
            return httpx.Response(
                401,
                headers={"www-authenticate": 'DPoP realm="shop", algs="ES256", scope="orders:read", resource_metadata="https://example.com/.well-known/oauth-protected-resource"'},
            )
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(openapi_module, "_fetch", fetch)
    monkeypatch.setattr(oauth_module, "_fetch", fetch)
    monkeypatch.setattr(session_module, "discover_async", discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *a: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    doc = {
        "openapi": "3.1.0",
        "servers": [{"url": "https://example.com/service"}],
        "components": {
            "securitySchemes": {
                "session": {"type": "apiKey", "in": "header", "name": "Poppy-Session"},
                "dpop": {"type": "http", "scheme": "DPoP"},
            }
        },
        "security": [{"session": []}, {"session": [], "dpop": []}],
        "paths": {"/orders": {"get": {"operationId": "orders"}}},
    }
    key = ec.generate_private_key(ec.SECP256R1())
    tokens = Tokens(
        "tok", "DPoP", "ref", frozenset({"orders:read"}), ec.generate_private_key(ec.SECP256R1()),
        issuer=company.identifier, client_id="https://agent.example/c.json",
        resource="https://example.com/service", user_id="u1",
    )

    async def run():
        async with SignedOutSession("example.com", client_id=tokens.client_id, pairwise_user_id="u1", signer=Signer(key, "k")) as s:
            await s.task_coverage()
            api = ReadOnlyAPI(s, doc, "https://example.com/openapi.json")
            res = await api.challenge_signed_in_get("orders", tokens, authorize_account=lambda u, sc: sc == frozenset({"orders:read"}))
            assert res.status_code == 200 and res.data == {"ok": True}

    asyncio.run(run())


def test_codex_r1_json_html_bcp47_timezone_and_ucp_cache(monkeypatch):
    """Regression coverage for strict JSON 1e9999/depth, HTML5 optional-end hidden tags, BCP47/IANA, and UCP cache expiry."""
    from poppy_agent import _parse_json_strict
    from poppy_agent.conversation import _is_valid_bcp47, _is_valid_iana_timezone

    # #6: non-finite JSON floats and exact 64-container depth boundary
    with pytest.raises(ValueError, match="Non-finite"):
        _parse_json_strict(b'{"amount": 1e9999}')
    with pytest.raises(ValueError, match="Non-finite"):
        _parse_json_strict(b'{"amount": -1e9999}')
    assert _parse_json_strict(b"[" * 64 + b"]" * 64) is not None
    with pytest.raises(ValueError, match="nesting"):
        _parse_json_strict(b"[" * 65 + b"]" * 65)

    # #7: HTML5 optional end tags must close before evaluating visible siblings and parent end tags
    assert extract_page_content(b"<ul><li hidden>Secret<li>Visible</ul><p>After</p>", "text/html")["text"] == "Visible After"
    assert extract_page_content(b"<ul><li hidden>Secret</ul><p>After</p>", "text/html")["text"] == "After"
    assert extract_page_content(b"<p hidden>Secret<div>Visible</div>", "text/html")["text"] == "Visible"
    assert extract_page_content(b"<table><tr><td hidden>Secret<td>Visible</tr></table><p>After</p>", "text/html")["text"] == "Visible After"
    assert extract_page_content(b"<table><tr><td hidden>Secret</tr></table><p>After</p>", "text/html")["text"] == "After"
    assert extract_page_content(b"<div hidden><ul><li>A<li>B</ul></div><p>After</p>", "text/html")["text"] == "After"
    assert extract_page_content(b"<ul><li hidden>A<ul><li>B</ul><li>C</ul>", "text/html")["text"] == "C"
    # Nested optional <p> inside optional <li>/<dd>/<td>
    assert extract_page_content(b"<ul><li hidden><p>Secret<li>Visible</ul>", "text/html")["text"] == "Visible"
    assert extract_page_content(b"<dl><dd hidden><p>Secret<dt>Visible</dl>", "text/html")["text"] == "Visible"
    assert extract_page_content(b"<table><tr><td hidden><p>Secret<td>Visible</table>", "text/html")["text"] == "Visible"

    # #12: BCP 47 completeness + duplicate variants + ASCII/case, strict lazy ZoneInfo IANA validation
    assert _is_valid_bcp47("en-US") is True
    assert _is_valid_bcp47("x-private") is True
    assert _is_valid_bcp47("en-x-custom") is True
    assert _is_valid_bcp47("en-X-custom") is True
    assert _is_valid_bcp47("x-\u212a") is False  # Kelvin sign (non-ASCII)
    assert _is_valid_bcp47("i-klingon") is True
    assert _is_valid_bcp47("sl-rozaj-biske") is True
    assert _is_valid_bcp47("de-1901-1901") is False
    assert _is_valid_bcp47("en-u-ca-gregory-u-nu-latn") is False
    assert _is_valid_iana_timezone("UTC") is True
    assert _is_valid_iana_timezone("America/New_York") is True
    assert _is_valid_iana_timezone("Mars/Olympus") is False

    # #3: _cached_schema_registry removes _registry_pending on success so cache refreshes after TTL
    monkeypatch.setattr(catalog_module, "_registry_cache", {})
    monkeypatch.setattr(catalog_module, "_registry_pending", {})
    loads = 0

    async def fake_load(_client, _roots):
        nonlocal loads
        loads += 1
        return (f"reg-{loads}", {})

    monkeypatch.setattr(catalog_module, "_schema_registry", fake_load)

    async def run_cache():
        r1 = await catalog_module._cached_schema_registry(object(), [catalog_module.SCHEMA])
        assert r1 == ("reg-1", {})
        assert not catalog_module._registry_pending
        # Expire cached entry and ensure a fresh load occurs
        key = (catalog_module.SCHEMA,)
        catalog_module._registry_cache[key] = (0.0, r1)
        r2 = await catalog_module._cached_schema_registry(object(), [catalog_module.SCHEMA])
        assert r2 == ("reg-2", {})
        assert not catalog_module._registry_pending

    asyncio.run(run_cache())
    assert loads == 2

    # #10: UCP capability intersection checks advertised (name, version) pairs, not just names
    business = {"ucp": {"version": "2026-08-25", "capabilities": {
        ask_module.CAPABILITY: [{"version": "2026-08-25"}],
        "com.example.extra": [{"version": "2026-01-01"}],
    }}}
    platform = {"ucp": {"version": "2026-08-25", "capabilities": {
        ask_module.CAPABILITY: [{"version": "2026-08-25"}],
        "com.example.extra": [{"version": "2026-08-25"}],
    }}}
    with pytest.raises(ProtocolError, match="Unexpected negotiated capability"):
        ask_module._active({
            "ucp": {"version": "2026-08-25", "capabilities": {
                ask_module.CAPABILITY: [{"version": "2026-08-25"}],
                "com.example.extra": [{"version": "2026-08-25"}],
            }}
        }, business, platform, version="2026-08-25")


def test_codex_r1_auth_challenge_scheme_isolation_and_extension_required(monkeypatch):
    """Regression coverage for #4 (OpenAPI scheme match), #5 (strict use_dpop_nonce), #8 (no cross-challenge mixing), #9 (403 extension_required)."""
    # #8: Never combine error from DPoP with scope from Bearer; reject duplicate security params / ambiguous schemes
    mixed = httpx.Headers([("WWW-Authenticate", 'DPoP error="invalid_token", Bearer scope="admin"')])
    assert session_module._extract_auth_challenge(mixed, preferred_scheme="dpop") == ("invalid_token", None, None)
    assert session_module._extract_auth_challenge(mixed, preferred_scheme="bearer") == (None, "admin", None)
    dup = httpx.Headers([("WWW-Authenticate", 'Bearer error="invalid_token", error="insufficient_scope", scope="orders:read"')])
    assert session_module._extract_auth_challenge(dup, preferred_scheme="bearer") == (None, None, None)
    ambig = httpx.Headers([("WWW-Authenticate", 'Bearer scope="a", Bearer scope="b"')])
    assert session_module._extract_auth_challenge(ambig, preferred_scheme="bearer") == (None, None, None)

    # #5: Strict DPoP use_dpop_nonce check must reject Bearer error_description="use_dpop_nonce"
    assert session_module._is_dpop_nonce_challenge(httpx.Headers([
        ("WWW-Authenticate", 'Bearer error="invalid_token", error_description="use_dpop_nonce"'),
    ])) is False
    assert session_module._is_dpop_nonce_challenge(httpx.Headers([
        ("WWW-Authenticate", 'DPoP error="invalid_token", error_description="use_dpop_nonce"'),
    ])) is False
    assert session_module._is_dpop_nonce_challenge(httpx.Headers([
        ("WWW-Authenticate", 'Bearer realm="shop", DPoP error="use_dpop_nonce", algs="ES256"'),
    ])) is True

    # #4 & #9: OpenAPI challenge_signed_in_get enforces matching scheme and propagates 403 extension_required
    company = SimpleNamespace(
        protocol_version="1.0", organization={"domain": "example.com"},
        source_url="https://example.com/.well-known/poppy.json", identifier="https://issuer.example", document={"apis": []},
    )
    async def discover(_): return company
    async def safe(_): pass
    async def fetch(*args, **kwargs):
        return {"resource": "https://example.com/service", "authorization_servers": [company.identifier]}, None

    scenario = {"resp": httpx.Response(401, headers={"www-authenticate": 'DPoP scope="orders:read"'})}
    def handler(req: httpx.Request):
        if "authorization" not in req.headers:
            return scenario["resp"]
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(openapi_module, "_fetch", fetch)
    monkeypatch.setattr(oauth_module, "_fetch", fetch)
    monkeypatch.setattr(session_module, "discover_async", discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *a: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    doc_both = {
        "openapi": "3.1.0",
        "servers": [{"url": "https://example.com/service"}],
        "components": {
            "securitySchemes": {
                "session": {"type": "apiKey", "in": "header", "name": "Poppy-Session"},
                "bearer": {"type": "http", "scheme": "bearer"},
                "dpop": {"type": "http", "scheme": "DPoP"},
            }
        },
        "security": [{"session": []}, {"session": [], "bearer": []}, {"session": [], "dpop": []}],
        "paths": {"/orders": {"get": {"operationId": "orders"}}},
    }
    doc_dpop_only = {
        "openapi": "3.1.0",
        "servers": [{"url": "https://example.com/service"}],
        "components": {
            "securitySchemes": {
                "session": {"type": "apiKey", "in": "header", "name": "Poppy-Session"},
                "dpop": {"type": "http", "scheme": "DPoP"},
            }
        },
        "security": [{"session": []}, {"session": [], "dpop": []}],
        "paths": {"/orders": {"get": {"operationId": "orders"}}},
    }
    key = ec.generate_private_key(ec.SECP256R1())
    bearer_tok = Tokens(
        "tok", "Bearer", "ref", frozenset({"orders:read"}), None,
        issuer=company.identifier, client_id="https://agent.example/c.json",
        resource="https://example.com/service", user_id="u1",
    )
    dpop_tok = Tokens(
        "tok", "DPoP", "ref", frozenset({"orders:read"}), ec.generate_private_key(ec.SECP256R1()),
        issuer=company.identifier, client_id="https://agent.example/c.json",
        resource="https://example.com/service", user_id="u1",
    )

    async def run():
        async with SignedOutSession("example.com", client_id=bearer_tok.client_id, pairwise_user_id="u1", signer=Signer(key, "k")) as s:
            await s.task_coverage()
            # Bearer token against DPoP-only OpenAPI security scheme -> rejected
            api_dpop = ReadOnlyAPI(s, doc_dpop_only, "https://example.com/openapi.json")
            with pytest.raises(OpenAPIError, match="Unsupported Bearer"):
                await api_dpop.challenge_signed_in_get("orders", bearer_tok, authorize_account=lambda *_: True)

            api = ReadOnlyAPI(s, doc_both, "https://example.com/openapi.json")
            # Bearer token against DPoP HTTP challenge -> rejected
            scenario["resp"] = httpx.Response(401, headers={"www-authenticate": 'DPoP scope="orders:read"'})
            with pytest.raises(OpenAPIError, match="Bearer challenge"):
                await api.challenge_signed_in_get("orders", bearer_tok, authorize_account=lambda *_: True)

            # Ambiguous duplicate Bearer challenges -> rejected
            scenario["resp"] = httpx.Response(401, headers={"www-authenticate": 'Bearer scope="orders:read", Bearer scope="other"'})
            with pytest.raises(OpenAPIError, match="Bearer challenge"):
                await api.challenge_signed_in_get("orders", bearer_tok, authorize_account=lambda *_: True)

            # DPoP token with unrelated Bearer realm + single matching DPoP challenge -> accepted
            scenario["resp"] = httpx.Response(401, headers={"www-authenticate": 'Bearer realm="shop", DPoP scope="orders:read"'})
            res = await api.challenge_signed_in_get("orders", dpop_tok, authorize_account=lambda *_: True)
            assert res.status_code == 200 and res.data == {"ok": True}

            # #9: 403 extension_required propagates as ProtocolError(code='extension_required')
            scenario["resp"] = httpx.Response(403, json={"error": "extension_required", "extension": "ucp"})
            with pytest.raises(ProtocolError) as err:
                await api.challenge_signed_in_get("orders", bearer_tok, authorize_account=lambda *_: True)
            assert err.value.status_code == 403 and err.value.code == "extension_required" and err.value.extension == "ucp"

    asyncio.run(run())


def test_codex_r1_mcp_operation_binding_dispatch_boundary_and_approval_timestamp(monkeypatch):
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


def test_codex_r2_mcp_expiry_during_preflight_double_nonce_and_session_guards(monkeypatch):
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


def test_codex_r3_wait_none_sanitization_invalid_oauth_nonce_and_oversized_auth_header(monkeypatch):
    """Regression coverage for R3 #1 (wait=None full page sanitized), #2 (invalid >1024 OAuth nonce no retry), #3 (oversized WWW-Authenticate rejected)."""
    # #3: Oversized WWW-Authenticate (>2048 chars) with conflicting second challenge past cutoff -> rejected
    oversized = 'Bearer scope="orders:read",' + (' ' * 2040) + 'Bearer scope="admin"'
    assert len(oversized) > 2048
    assert session_module._extract_auth_challenge(httpx.Headers([("WWW-Authenticate", oversized)]), preferred_scheme="bearer") == (None, None, None)

    # #2: OAuth 400 use_dpop_nonce with 1025-char nonce must not retry or update nonce cache
    key = ec.generate_private_key(ec.SECP256R1())
    company = SimpleNamespace(
        identifier="https://auth.example.com",
        organization={"name": "Ex", "domain": "example.com"},
        document={"web": {}},
        issuer_metadata={
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "grant_types_supported": ["urn:ietf:params:oauth:grant-type:device_code", "refresh_token"],
        },
    )
    oauth_calls = {"n": 0}

    def oauth_handler(_req: httpx.Request):
        oauth_calls["n"] += 1
        return httpx.Response(400, json={"error": "use_dpop_nonce"}, headers={"DPoP-Nonce": "n" * 1025})

    async def safe(_url):
        pass

    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(oauth_module, "_assert_safe_url", safe)
    monkeypatch.setattr(oauth_module, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(oauth_handler)))

    tokens = Tokens(
        "acc", "DPoP", "ref", frozenset({"orders:read"}), ec.generate_private_key(ec.SECP256R1()),
        issuer="https://auth.example.com", client_id="https://agent.example/c.json", user_id="u1",
    )
    dev = DeviceSignIn(company, "https://agent.example/c.json", Signer(key, "k1"))
    with pytest.raises(OAuthError) as err:
        asyncio.run(dev.refresh(tokens))
    assert err.value.code == "use_dpop_nonce"
    assert oauth_calls["n"] == 1
    assert dev._nonce is None and tokens.dpop_nonce("https://auth.example.com/token") is None
    asyncio.run(dev.aclose())

    # #1: wait=None returning a full event page still runs full validation & sanitization
    now = datetime.now(timezone.utc).isoformat()
    full_page = {
        "conversation_id": "cnv_nowait_full", "cursor": "cur_1",
        "events": [{
            "id": "e1", "type": "message", "created_at": now,
            "message": {
                "id": "m1", "role": "company",
                "author": {"type": "agent", "image": "javascript:alert(1)"},
                "text": "Hello",
                "extensions": {"operations": {"operation": {"operation_id": "op1", "revision": "r1", "terms": {}, "expires_at": now}}},
            },
        }],
        "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
    }

    async def discover(_domain):
        return SimpleNamespace(identifier="https://example.com", protocol_version="1.0", document={
            "organization": {"name": "Ex", "domain": "example.com"},
            "extensions": {"operations": [{"version": "3"}]},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://example.com/conversations"}]},
        })

    monkeypatch.setattr(poppy_agent, "discover_async", discover)
    monkeypatch.setattr(poppy_agent, "_assert_safe_url", safe)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(201, json=full_page))))

    async def run_conv():
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c.json",
            pairwise_user_id="u1", signer=Signer(key, "k1"), enable_operations=False,
        ) as conv:
            page = await conv.send("hi", wait=None)
            msg = page.events[0]["message"]
            assert "image" not in msg["author"]
            assert "operations" not in msg.get("extensions", {})

    asyncio.run(run_conv())

    # High-uptime monotonic() float rounding (exponent boundary) must not inflate Retry-After 12->13 or 60->61
    import math
    now_boundary = math.nextafter(float(2**25), 0.0)
    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent.time, "monotonic", lambda: now_boundary)
    assert poppy_agent._rate_limited("https://rate.example", 12) == 12
    assert poppy_agent._rate_limited("https://rate.example") == 12
    assert poppy_agent._rate_limited("https://rate.example", 60) == 60
    assert poppy_agent._rate_limited("https://rate.example") == 60
