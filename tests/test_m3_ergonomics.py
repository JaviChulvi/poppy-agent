"""Tests for Milestone 3 SDK ergonomics, exception hierarchy, typing exports, and coverage gaps."""
from __future__ import annotations

import asyncio
import importlib.metadata
import json
import warnings
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent
import poppy_agent.browser as browser_module
import poppy_agent.catalog as catalog_module
import poppy_agent.session as session_module
from poppy_agent import (
    DiscoveryError,
    DiscoveryResult,
    FeedbackNotSent,
    FeedbackOutcomeUnknown,
    OutcomeUnknownError,
    PoppyError,
    __version__,
)
from poppy_agent._ask_result import _Continuation
from poppy_agent.ask import AskContinuation
from poppy_agent.browser import BrowserJoinError, join_browser
from poppy_agent.conversation import (
    CloseOutcomeUnknown,
    HandoffOutcomeUnknown,
    OutcomeUnknown,
    ProtocolError,
    RetryLater,
    SignedOutConversation,
    Signer,
    UnsupportedConversation,
)
from poppy_agent.identity import IdentityError
from poppy_agent.mcp import MCPClient
from poppy_agent.oauth import OAuthError, Tokens, is_valid_scope
from poppy_agent.openapi import OpenAPIError
from poppy_agent.search import SearchError
from poppy_agent.session import SignedOutSession


def _sample_company(
    domain: str = "example.com",
    *,
    org_domain: str | None = None,
    protocol_version: str = "1.0",
    with_conversation: bool = True,
) -> DiscoveryResult:
    host = org_domain or domain
    doc: dict[str, object] = {
        "protocol_version": protocol_version,
        "organization": {"name": "Example", "domain": host},
        "apis": [{"type": "mcp", "url": f"https://{host}/mcp"}],
    }
    if with_conversation:
        doc["agent"] = {
            "protocols": [
                {"type": "poppy", "endpoint": f"https://{host}/conversations"},
            ],
        }
    return DiscoveryResult(
        input_domain=domain,
        source_url=f"https://{host}/.well-known/poppy.json",
        protocol_version=protocol_version,
        organization={"name": "Example", "domain": host},
        interfaces={k: doc[k] for k in ("agent", "apis") if k in doc},
        document=doc,
        document_source_url=f"https://{host}/.well-known/poppy.json",
        identifier=f"https://{host}",
    )


def test_exception_hierarchy_and_outcome_unknown_isolation():
    """All SDK errors inherit PoppyError; outcome-unknown errors stay distinct from OutcomeUnknown."""
    for exc_type in (
        DiscoveryError,
        FeedbackNotSent,
        FeedbackOutcomeUnknown,
        OutcomeUnknownError,
        UnsupportedConversation,
        OutcomeUnknown,
        CloseOutcomeUnknown,
        HandoffOutcomeUnknown,
        ProtocolError,
        RetryLater,
        OAuthError,
        IdentityError,
        SearchError,
        OpenAPIError,
        BrowserJoinError,
    ):
        assert issubclass(exc_type, PoppyError)

    for exc_type in (
        OutcomeUnknown,
        CloseOutcomeUnknown,
        HandoffOutcomeUnknown,
        FeedbackOutcomeUnknown,
    ):
        assert issubclass(exc_type, OutcomeUnknownError)

    # Critical invariant: Hermes relies on `except OutcomeUnknown:` matching message sends only.
    for exc_type in (CloseOutcomeUnknown, HandoffOutcomeUnknown, FeedbackOutcomeUnknown):
        assert not issubclass(exc_type, OutcomeUnknown)

    # Dual inheritance preserved for backwards compatibility.
    assert issubclass(UnsupportedConversation, ValueError)
    assert issubclass(OpenAPIError, ValueError)


def test_version_export_and_mcp_client_info_version(monkeypatch):
    """__version__ matches distribution metadata and is sent in MCP clientInfo.version."""
    assert __version__ == importlib.metadata.version("poppy-agent")

    seen_versions: list[str] = []
    company = _sample_company()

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

    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *_: 0)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), "kid")

    async def run():
        for modern in (True, False):
            monkeypatch.setattr(
                session_module,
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


def test_company_reuse_snapshots_validates_and_rediscovers_on_version_unsupported(monkeypatch):
    """Passing company= skips initial discovery, rejects tampering, enforces cross-host policy, and rediscovers on version_unsupported."""
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), "kid")
    company = _sample_company()

    # Rejects non-DiscoveryResult and domain mismatch immediately in __init__.
    with pytest.raises(TypeError, match="DiscoveryResult"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company={"bad": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not match"):
        SignedOutConversation("other.example", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=company)

    # Rejects tampered protocol_version / organization / unverified issuer / PRM.
    tampered_ver = _sample_company()
    tampered_ver.protocol_version = "1.1"
    with pytest.raises(DiscoveryError, match="Protocol version"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=tampered_ver)

    tampered_org = _sample_company()
    tampered_org.organization["domain"] = "evil.example"
    with pytest.raises(DiscoveryError, match="Organization"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=tampered_org)

    tampered_issuer = _sample_company()
    tampered_issuer.document["auth"] = {"issuer": "https://issuer.example"}
    with pytest.raises(DiscoveryError, match="Issuer"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=tampered_issuer)

    tampered_prm = _sample_company()
    tampered_prm.protected_resource_metadata = {"resource": "https://evil.example"}
    with pytest.raises(DiscoveryError, match="protected resource"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=tampered_prm)

    # Rejects forged identifier, incomplete issuer_metadata, signed_in without issuer, fabricated interfaces, cross-host document_source_url, and higher supported_versions.
    forged_id = _sample_company()
    forged_id.identifier = "https://other.example"
    with pytest.raises(DiscoveryError, match="verified issuer or resource"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=forged_id)

    incomplete_issuer = _sample_company()
    incomplete_issuer.identifier = "https://issuer.example"
    incomplete_issuer.protected_resource_metadata = {"resource": "https://example.com", "authorization_servers": ["https://issuer.example"]}
    incomplete_issuer.issuer_metadata = {"issuer": "https://issuer.example"}
    with pytest.raises(DiscoveryError, match="Issuer is not verified"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=incomplete_issuer)

    signed_in_no_issuer = _sample_company()
    signed_in_no_issuer.document["agent"]["protocols"][0]["access"] = "signed_in"
    signed_in_no_issuer.interfaces["agent"] = signed_in_no_issuer.document["agent"]
    with pytest.raises(DiscoveryError, match="Sign-in requires an enabled issuer"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=signed_in_no_issuer)

    bad_interfaces = _sample_company()
    bad_interfaces.interfaces = {"apis": []}
    with pytest.raises(DiscoveryError, match="Interfaces"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=bad_interfaces)

    cross_doc_source = _sample_company()
    cross_doc_source.document_source_url = "https://evil.example/v1.json"
    with pytest.raises(DiscoveryError, match="Version document"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=cross_doc_source)

    stale_version = _sample_company()
    stale_version.document["supported_versions"] = {"1.1": "https://example.com/v1.1.json"}
    with pytest.raises(DiscoveryError, match="highest compatible version"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=stale_version)

    # Ambiguous issuer path rejected via shared _well_known_url validation.
    bad_issuer_path = _sample_company()
    bad_issuer_path.document["auth"] = {"issuer": "https://issuer.example/a//b"}
    bad_issuer_path.protected_resource_metadata = {
        "resource": "https://example.com",
        "authorization_servers": ["https://issuer.example/a//b"],
    }
    bad_issuer_path.issuer_metadata = {
        "issuer": "https://issuer.example/a//b",
        "protected_resources": ["https://example.com"],
        "grant_types_supported": ["refresh_token"],
        "token_endpoint": "https://issuer.example/token",
        "revocation_endpoint": "https://issuer.example/revoke",
    }
    bad_issuer_path.identifier = "https://issuer.example/a//b"
    with pytest.raises(DiscoveryError, match="Invalid issuer"):
        SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=bad_issuer_path)

    # Multi-issuer snapshot (whether version doc or claiming root source_url) falls back to fresh discovery.
    for doc_src in ("https://example.com/poppy-1.0.json", "https://example.com/.well-known/poppy.json"):
        multi_ver = _sample_company()
        multi_ver.document_source_url = doc_src
        multi_ver.document["auth"] = {"issuer": "https://issuer-a.example"}
        multi_ver.protected_resource_metadata = {
            "resource": "https://example.com",
            "authorization_servers": ["https://issuer-a.example", "https://issuer-b.example"],
        }
        multi_ver.issuer_metadata = {
            "issuer": "https://issuer-a.example",
            "protected_resources": ["https://example.com"],
            "grant_types_supported": ["refresh_token"],
            "token_endpoint": "https://issuer-a.example/token",
            "revocation_endpoint": "https://issuer-a.example/revoke",
        }
        multi_ver.identifier = "https://issuer-a.example"
        multi_sess = SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=multi_ver)
        assert multi_sess._initial_company is None

    # Trailing-dot conversation endpoint still requires explicit authorize_destination.
    trailing_dot_company = _sample_company()
    trailing_dot_company.document["agent"]["protocols"][0]["endpoint"] = "https://example.com./conversations"
    trailing_dot_company.interfaces["agent"] = trailing_dot_company.document["agent"]
    with pytest.raises(ValueError, match="not on the company domain"):
        async def _check_trailing_dot():
            async with SignedOutConversation(
                "example.com", client_id="https://agent.example/c", pairwise_user_id="u",
                signer=signer, company=trailing_dot_company,
            ):
                pass
        asyncio.run(_check_trailing_dot())

    # Post-init caller mutation does not affect snapshotted company.
    mutable = _sample_company()
    sess = SignedOutSession("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=mutable)
    mutable.document["organization"]["name"] = "Mutated"

    discover_calls: list[str] = []

    async def fake_discover(domain: str) -> DiscoveryResult:
        discover_calls.append(domain)
        return _sample_company(domain, protocol_version="1.1")

    async def safe(_url: str) -> None:
        return None

    hits = 0

    def handle(req: httpx.Request) -> httpx.Response:
        nonlocal hits
        hits += 1
        if hits == 1:
            return httpx.Response(400, json={"error": "version_unsupported"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(session_module, "discover_async", fake_discover)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *_: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    async def run():
        async with sess as active:
            assert active.company.organization["name"] == "Example"
            assert discover_calls == []
            await active.task_coverage()
            with pytest.raises(ProtocolError) as err:
                await active.request("GET", "https://example.com/item", authorize_url=lambda _: True)
            assert err.value.code == "coverage_required"
            assert discover_calls == ["example.com"]
            assert active.selected_version == "1.1"

        # Cross-domain redirect in reused company STILL requires authorize_destination.
        redirected = _sample_company("old.example", org_domain="new.example")
        with pytest.raises(ValueError, match="different domain"):
            async with SignedOutConversation(
                "old.example", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=redirected
            ):
                pass

        # Conversation skips initial discover_async when company= is supplied.
        discover_calls.clear()
        monkeypatch.setattr(poppy_agent, "discover_async", fake_discover)
        monkeypatch.setattr(poppy_agent, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
        async with SignedOutConversation(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, company=_sample_company()
        ) as conv:
            assert conv.company.organization["name"] == "Example"
            assert discover_calls == []

    asyncio.run(run())


def test_tenant_id_deprecation_and_public_helpers():
    """tenant_id emits DeprecationWarning only when passed; AskContinuation and is_valid_scope behave as specified."""
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), "kid")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SignedOutConversation("example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    with pytest.warns(DeprecationWarning, match="tenant_id"):
        SignedOutConversation(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u", signer=signer, tenant_id="legacy"
        )

    from poppy_agent.ask import _Continuation as AskModuleContinuation

    assert AskContinuation is _Continuation
    assert AskModuleContinuation is AskContinuation
    with pytest.raises(TypeError, match="Continuations can only be issued"):
        AskContinuation(object(), "cid", None, ())

    assert is_valid_scope("orders:read") is True
    assert is_valid_scope("orders:read", max_length=5) is False
    assert is_valid_scope("") is False
    assert is_valid_scope("bad scope") is False
    assert is_valid_scope('"quoted"') is False
    assert is_valid_scope(123) is False


def test_catalog_schema_registry_resolution_cycles_and_bounds(monkeypatch):
    """_schema_registry follows allowed relative/absolute $refs, stops on cycles, and rejects bad hosts/ids/counts."""
    ver = catalog_module.VERSION
    root_url = f"https://ucp.dev/{ver}/schemas/shopping/catalog_search.json"
    nested_url = f"https://ucp.dev/{ver}/schemas/common/item.json"
    shopify_url = f"https://shopify.dev/ucp/schemas/{ver}/shopify_catalog.json"

    schema_draft = "https://json-schema.org/draft/2020-12/schema"
    docs = {
        root_url: {
            "$schema": schema_draft,
            "$id": root_url,
            "type": "object",
            "properties": {"item": {"$ref": "../common/item.json#/$defs/item"}},
        },
        nested_url: {
            "$schema": schema_draft,
            "$id": nested_url,
            "$defs": {"item": {"$ref": shopify_url}, "self": {"$ref": root_url}},
        },
        shopify_url: {
            "$schema": schema_draft,
            "$id": shopify_url,
            "type": "object",
        },
    }

    async def fake_fetch(_client, url, _auth):
        if url in docs:
            return docs[url], url
        raise AssertionError(f"Unexpected fetch {url}")

    monkeypatch.setattr(catalog_module, "_fetch", fake_fetch)

    registry, seen = asyncio.run(catalog_module._schema_registry(None, [root_url]))
    assert set(seen) == {root_url, nested_url, shopify_url}
    assert registry.get(root_url) is not None

    # Rejects disallowed host, query string, wrong version, and $id mismatch.
    for bad_root in (
        "https://evil.example/schemas/a.json",
        f"https://ucp.dev/{ver}/schemas/a.json?x=1",
        "https://ucp.dev/1999-01-01/schemas/a.json",
    ):
        with pytest.raises(ProtocolError, match="Unsupported catalog schema reference"):
            asyncio.run(catalog_module._schema_registry(None, [bad_root]))

    bad_id_url = f"https://ucp.dev/{ver}/schemas/bad_id.json"
    docs[bad_id_url] = {"$schema": schema_draft, "$id": "https://ucp.dev/other.json"}
    with pytest.raises(ProtocolError, match="Unexpected catalog schema identity"):
        asyncio.run(catalog_module._schema_registry(None, [bad_id_url]))

    # Rejects >100 schemas in one registry graph.
    chain_docs = {}
    for i in range(102):
        u = f"https://ucp.dev/{ver}/schemas/chain/{i}.json"
        nxt = f"https://ucp.dev/{ver}/schemas/chain/{i + 1}.json"
        chain_docs[u] = {"$schema": schema_draft, "$id": u, "properties": {"n": {"$ref": nxt}}}

    async def chain_fetch(_client, url, _auth):
        return chain_docs[url], url

    monkeypatch.setattr(catalog_module, "_fetch", chain_fetch)
    with pytest.raises(ProtocolError, match="Unsupported catalog schema reference"):
        asyncio.run(catalog_module._schema_registry(None, [f"https://ucp.dev/{ver}/schemas/chain/0.json"]))


def test_browser_join_validation_branches(monkeypatch):
    """Cover browser join preconditions, disabled/invalid endpoints, Poppy 0.4, and invalid codes."""
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), "kid")

    class DummyPage:
        def __init__(self, url: str, code: object):
            self.url = url
            self._code = code

        async def read_code(self):
            return self._code

        async def submit(self):
            return None

        async def aclose(self):
            return None

    class DummyBrowser:
        def __init__(self, code: object = "ok"):
            self.code = code
            self.discarded = False

        async def open_join(self, endpoint: str):
            return DummyPage(endpoint, self.code)

        async def discard(self):
            self.discarded = True

    async def safe(_url):
        return None

    monkeypatch.setattr(browser_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_assert_safe_url", safe)
    monkeypatch.setattr(session_module, "_rate_limited", lambda *_: 0)
    monkeypatch.setattr(session_module, "_safe_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(204))))

    async def run():
        # enable_operations session rejected.
        ops_company = _sample_company()
        ops_company.document["extensions"] = {"operations": [{"version": "3"}]}
        async with SignedOutSession(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u",
            signer=signer, enable_operations=True, company=ops_company,
        ) as sess:
            with pytest.raises(ValueError, match="enable_operations"):
                await join_browser(sess, DummyBrowser())

        # authorize_account without tokens rejected; non-Tokens rejected.
        c_plain = _sample_company()
        c_plain.document["web"] = {"browser_session_endpoint": "https://example.com/join"}
        c_plain.interfaces["web"] = c_plain.document["web"]
        async with SignedOutSession(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u",
            signer=signer, company=c_plain,
        ) as sess:
            await sess.task_coverage()
            with pytest.raises(ValueError, match="authorize_account requires tokens"):
                await join_browser(sess, DummyBrowser(), authorize_account=lambda *_: True)
            with pytest.raises(ValueError, match="valid tokens"):
                await join_browser(sess, DummyBrowser(), tokens="not-tokens", authorize_account=lambda *_: True)

            # Empty / oversized code from page discards context.
            for bad_code in ("", "x" * 1025, 123):
                b = DummyBrowser(code=bad_code)
                with pytest.raises(BrowserJoinError, match="Invalid browser join page"):
                    await join_browser(sess, b)
                assert b.discarded

        # web.disabled, missing endpoint, and query endpoint rejected.
        for web_doc, match in (
            ({"disabled": True}, "not available"),
            ({}, "not advertised"),
            ({"browser_session_endpoint": "https://example.com/join?x=1"}, "not authorized"),
        ):
            c = _sample_company()
            c.document["web"] = web_doc
            c.interfaces["web"] = web_doc
            async with SignedOutSession(
                "example.com", client_id="https://agent.example/c", pairwise_user_id="u",
                signer=signer, company=c,
            ) as sess:
                await sess.task_coverage()
                with pytest.raises(BrowserJoinError, match=match):
                    await join_browser(sess, DummyBrowser())

        # Poppy 0.4 signed-in browser join rejected.
        c04 = SimpleNamespace(
            protocol_version="0.4",
            organization={"domain": "example.com"},
            source_url="https://example.com/.well-known/poppy.json",
            identifier="https://issuer.example",
            document={"web": {"browser_session_endpoint": "https://example.com/join"}},
        )
        async def discover04(_):
            return c04
        monkeypatch.setattr(session_module, "discover_async", discover04)
        tokens = Tokens(
            "tok", "Bearer", "ref", frozenset({"poppy:browser-sign-in"}), None,
            issuer="https://issuer.example", client_id="https://agent.example/c", user_id="u",
        )
        async with SignedOutSession(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u",
            signer=signer, allow_legacy_openapi=True,
        ) as sess:
            await sess.task_coverage()
            with pytest.raises(ValueError, match=r"Poppy 1\.x"):
                await join_browser(sess, DummyBrowser(), tokens=tokens, authorize_account=lambda *_: True)

    asyncio.run(run())
