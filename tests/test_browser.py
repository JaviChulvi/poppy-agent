import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.browser as browser_module
import poppy_agent.session as session_module
from poppy_agent.browser import BrowserJoinError, join_browser
from poppy_agent.conversation import ProtocolError, Signer
from poppy_agent.oauth import Tokens
from poppy_agent.session import SignedOutSession

from .conftest import jwt_claims, make_company, patch_sdk_http


class Page:
    def __init__(self, url):
        self.url, self.submitted, self.closed = url, False, False
    async def read_code(self):
        return 'browser-only-secret'
    async def submit(self):
        self.submitted = True
    async def aclose(self):
        self.closed = True


class Browser:
    def __init__(self, redirect=False):
        self.redirect = redirect
        self.page = None
        self.discarded = False
    async def discard(self):
        self.discarded = True
    async def open_join(self, endpoint):
        self.page = Page('https://attacker.example/' if self.redirect else endpoint)
        return self.page


def install(monkeypatch, *, web=None, status=204):
    company = make_company(with_conversation=False, with_mcp=False, document_extra={'web': web or {'browser_session_endpoint': 'https://example.com/join'}})
    sent = []
    def handle(req):
        sent.append(req)
        return httpx.Response(status, json={'error': 'invalid_request'} if status != 204 else None)
    patch_sdk_http(monkeypatch, handle, modules=(session_module, browser_module), company=company)
    return sent


def make_session(**kw):
    return SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user',
                            signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key'), **kw)


def test_join_authorizes_only_browser_code_then_submits(monkeypatch):
    requests = install(monkeypatch)
    browser = Browser()
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            assert await join_browser(session, browser) is None
    asyncio.run(run())
    assert browser.page.submitted and browser.page.closed
    req, = requests
    assert req.method == 'POST' and str(req.url) == 'https://example.com/join/authorize'
    assert json.loads(req.content) == {'code': 'browser-only-secret'}
    assert req.headers['Poppy-Version'] == '1.0'
    assert 'authorization' not in req.headers
    _, claims = jwt_claims(req.headers['Poppy-Session'])
    assert claims['htu'] == 'https://example.com/join/authorize' and claims['htm'] == 'POST' and 'ath' not in claims


def test_redirect_or_failed_authorization_never_submits(monkeypatch):
    requests = install(monkeypatch, status=400)
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            redirected = Browser(redirect=True)
            with pytest.raises(BrowserJoinError): await join_browser(session, redirected)
            assert not redirected.page.submitted and redirected.discarded and not requests
            browser = Browser()
            with pytest.raises(BrowserJoinError): await join_browser(session, browser)
            assert not browser.page.submitted and browser.discarded
    asyncio.run(run())


def test_coverage_and_cross_host_approval_required(monkeypatch):
    requests = install(monkeypatch, web={'browser_session_endpoint': 'https://other.example/join'})
    async def run():
        async with make_session() as session:
            with pytest.raises(ProtocolError, match='coverage'): await join_browser(session, Browser())
            await session.task_coverage()
            with pytest.raises(BrowserJoinError): await join_browser(session, Browser())
    asyncio.run(run())
    assert not requests


def test_adapter_errors_are_sanitized_and_context_discarded(monkeypatch):
    install(monkeypatch)
    class FailingBrowser(Browser):
        async def open_join(self, endpoint):
            raise BrowserJoinError('sensitive-browser-code')
    browser = FailingBrowser()
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            with pytest.raises(BrowserJoinError) as exc:
                await join_browser(session, browser)
            assert 'sensitive-browser-code' not in str(exc.value)
            assert browser.discarded
    asyncio.run(run())


def test_join_endpoint_at_origin_is_normalized(monkeypatch):
    requests = install(monkeypatch, web={'browser_session_endpoint': 'https://example.com'})
    browser = Browser()
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            await join_browser(session, browser)
    asyncio.run(run())
    assert browser.page.url == 'https://example.com/'
    assert str(requests[0].url) == 'https://example.com/authorize'


def test_page_close_failure_discards_joined_context(monkeypatch):
    install(monkeypatch)
    class BrokenPage(Page):
        async def aclose(self): raise RuntimeError('secret')
    class BrokenBrowser(Browser):
        async def open_join(self, endpoint):
            self.page = BrokenPage(endpoint)
            return self.page
    browser = BrokenBrowser()
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            with pytest.raises(BrowserJoinError) as exc:
                await join_browser(session, browser)
            assert 'secret' not in str(exc.value)
            assert browser.discarded
    asyncio.run(run())


def test_discard_failure_is_reported_without_details(monkeypatch):
    install(monkeypatch)
    class BrokenBrowser(Browser):
        async def open_join(self, endpoint): raise ValueError('secret')
        async def discard(self): raise ValueError('secret')
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            with pytest.raises(BrowserJoinError, match='Browser operation failed') as exc:
                await join_browser(session, BrokenBrowser())
            assert 'secret' not in str(exc.value)
            if hasattr(exc.value, '__notes__'):
                assert any('disposal failed' in note for note in exc.value.__notes__)
    asyncio.run(run())


@pytest.mark.parametrize('phase', ['open', 'read', 'authorize', 'submit', 'close'])
def test_cancellation_discards_context_and_propagates(monkeypatch, phase):
    install(monkeypatch)
    entered = asyncio.Event()
    release = asyncio.Event()
    async def stall():
        entered.set()
        await release.wait()
    class SlowPage(Page):
        async def read_code(self):
            if phase == 'read': await stall()
            return await super().read_code()
        async def submit(self):
            if phase == 'submit': await stall()
            await super().submit()
        async def aclose(self):
            if phase == 'close': await stall()
            await super().aclose()
    class SlowBrowser(Browser):
        async def open_join(self, endpoint):
            if phase == 'open': await stall()
            self.page = SlowPage(endpoint)
            return self.page
    async def run():
        browser = SlowBrowser()
        async with make_session() as session:
            await session.task_coverage()
            if phase == 'authorize':
                async def stalled_request(*args, **kwargs): await stall()
                session._request_locked = stalled_request
            task = asyncio.create_task(join_browser(session, browser))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
            assert browser.discarded
    asyncio.run(run())


def test_cancellation_during_discard_waits_for_cleanup(monkeypatch):
    install(monkeypatch)
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        class SlowDiscard(Browser):
            async def open_join(self, endpoint): raise ValueError('failure')
            async def discard(self):
                entered.set()
                await release.wait()
                self.discarded = True
        browser = SlowDiscard()
        async with make_session() as session:
            await session.task_coverage()
            task = asyncio.create_task(join_browser(session, browser))
            await entered.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError): await task
            assert browser.discarded
    asyncio.run(run())


@pytest.mark.parametrize('stage', ['navigation', 'redirect', 'subresource'])
def test_trusted_adapter_network_policy_failure_prevents_authorization(monkeypatch, stage):
    requests = install(monkeypatch)
    class PolicyBrowser(Browser):
        async def open_join(self, endpoint):
            # The host adapter rejects a connection denied by its egress policy.
            # This double tests failure propagation, not browser egress enforcement.
            raise RuntimeError('network policy denied ' + stage)
    browser = PolicyBrowser()
    async def run():
        async with make_session() as session:
            await session.task_coverage()
            with pytest.raises(BrowserJoinError): await join_browser(session, browser)
        assert browser.discarded and not requests
    asyncio.run(run())


@pytest.mark.parametrize('token_type', ['Bearer', 'DPoP'])
def test_signed_in_browser_join_bearer_and_dpop_nonce_retry(monkeypatch, token_type):
    import hashlib

    import poppy_agent.oauth as oauth

    requests = []
    def handle(req):
        requests.append(req)
        if token_type == 'DPoP' and len(requests) == 1:
            return httpx.Response(401, headers={
                'WWW-Authenticate': 'DPoP error="use_dpop_nonce"',
                'DPoP-Nonce': 'nonce-123',
            })
        return httpx.Response(204)

    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://issuer.example',
        document={'web': {'browser_session_endpoint': 'https://example.com/join'}})
    async def discover(_): return company
    async def safe(_): pass
    async def resource(*_): return 'https://example.com'
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(browser_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(oauth, '_resource_for_server', resource)

    dpop_key = ec.generate_private_key(ec.SECP256R1()) if token_type == 'DPoP' else None
    tokens = Tokens('access-tok', token_type, 'ref', frozenset({'poppy:browser-sign-in', 'orders:read'}), dpop_key,
                    issuer='https://issuer.example', client_id='https://agent.example/client',
                    user_id='user', resource=None)
    approved_calls = []
    browser = Browser()

    async def run():
        async with make_session() as session:
            await session.task_coverage()
            await join_browser(session, browser, tokens=tokens,
                               authorize_account=lambda url, scopes: approved_calls.append((url, scopes)) or True)

    asyncio.run(run())
    assert browser.page.submitted and browser.page.closed
    assert approved_calls == [('https://example.com/join/authorize', frozenset({'poppy:browser-sign-in', 'orders:read'}))]
    assert len(requests) == (2 if token_type == 'DPoP' else 1)
    final = requests[-1]
    assert final.headers['authorization'] == f'{token_type} access-tok'
    payload = final.headers['poppy-session'].split('.')[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
    expected_ath = base64.urlsafe_b64encode(hashlib.sha256(b'access-tok').digest()).rstrip(b'=').decode()
    assert claims['ath'] == expected_ath
    if token_type == 'DPoP':
        dpop_payload = final.headers['dpop'].split('.')[1]
        dpop_claims = json.loads(base64.urlsafe_b64decode(dpop_payload + '=' * (-len(dpop_payload) % 4)))
        assert dpop_claims['nonce'] == 'nonce-123'


def test_signed_in_browser_join_enforces_scope_unscoped_policy_and_challenges(monkeypatch):
    import poppy_agent.oauth as oauth

    requests = []
    def handle(req):
        requests.append(req)
        return httpx.Response(403, headers={
            'WWW-Authenticate': 'Bearer error="insufficient_scope", scope="poppy:browser-sign-in orders:read", resource_metadata="https://example.com/.well-known/oauth-protected-resource"',
        })

    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://issuer.example',
        document={'web': {'browser_session_endpoint': 'https://example.com/join', 'unscoped': True}})
    async def discover(_): return company
    async def safe(_): pass
    async def resource(*_): return 'https://example.com'
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(browser_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(oauth, '_resource_for_server', resource)

    no_scope = Tokens('tok', 'Bearer', 'ref', frozenset({'orders:read'}), None,
                      issuer='https://issuer.example', client_id='https://agent.example/client',
                      user_id='user', resource=None)
    string_scope = Tokens('tok', 'Bearer', 'ref', 'poppy:browser-sign-in-extra', None,
                          issuer='https://issuer.example', client_id='https://agent.example/client',
                          user_id='user', resource=None)
    wrong_resource = Tokens('tok', 'Bearer', 'ref', frozenset({'poppy:browser-sign-in'}), None,
                            issuer='https://issuer.example', client_id='https://agent.example/client',
                            user_id='user', resource='https://api.example.com')
    good = Tokens('tok', 'Bearer', 'ref', frozenset({'poppy:browser-sign-in'}), None,
                  issuer='https://issuer.example', client_id='https://agent.example/client',
                  user_id='user', resource=None)

    async def run():
        async with make_session() as session:
            await session.task_coverage()
            # Unscoped requires allow_unscoped=True
            with pytest.raises(ValueError, match='allow_unscoped'):
                await join_browser(session, Browser(), tokens=good, authorize_account=lambda *_: True)
            # Non-default service token rejected per Poppy 1.0 §4.5
            with pytest.raises(ValueError, match='different resource'):
                await join_browser(session, Browser(), tokens=wrong_resource, authorize_account=lambda *_: True, allow_unscoped=True)
            # Missing poppy:browser-sign-in scope rejected
            with pytest.raises(ValueError, match='scope'):
                await join_browser(session, Browser(), tokens=no_scope, authorize_account=lambda *_: True, allow_unscoped=True)
            # String scopes must not pass substring membership check or open browser
            str_browser = Browser()
            with pytest.raises(ValueError, match='scope'):
                await join_browser(session, str_browser, tokens=string_scope, authorize_account=lambda *_: True, allow_unscoped=True)
            assert str_browser.page is None and not requests
            # Host denial stops before opening browser
            denied_browser = Browser()
            with pytest.raises(BrowserJoinError, match='not authorized'):
                await join_browser(session, denied_browser, tokens=good, authorize_account=lambda *_: False, allow_unscoped=True)
            assert denied_browser.page is None and not requests
            # 403 insufficient_scope discards browser and surfaces structured ProtocolError
            browser = Browser()
            with pytest.raises(ProtocolError) as err:
                await join_browser(session, browser, tokens=good, authorize_account=lambda *_: True, allow_unscoped=True)
            assert err.value.status_code == 403 and err.value.code == 'insufficient_scope'
            assert err.value.required_scope == 'poppy:browser-sign-in orders:read'
            assert err.value.resource_metadata == 'https://example.com/.well-known/oauth-protected-resource'
            assert browser.discarded and not browser.page.submitted

            # Mutating token/scopes during authorization callback is caught before opening browser
            mutating = Tokens('tok1', 'Bearer', 'ref', frozenset({'poppy:browser-sign-in'}), None,
                              issuer='https://issuer.example', client_id='https://agent.example/client',
                              user_id='user', resource=None)
            def mutating_authorize(*_):
                mutating.access_token = 'tok2'
                mutating.scopes = frozenset({'poppy:browser-sign-in', 'orders:write'})
                return True
            mut_browser = Browser()
            with pytest.raises(ProtocolError) as err:
                await join_browser(session, mut_browser, tokens=mutating,
                                   authorize_account=mutating_authorize, allow_unscoped=True)
            assert err.value.code == 'account_preflight_failed'
            assert mut_browser.page is None

    asyncio.run(run())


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
        ops_company = make_company()
        ops_company.document["extensions"] = {"operations": [{"version": "3"}]}
        async with SignedOutSession(
            "example.com", client_id="https://agent.example/c", pairwise_user_id="u",
            signer=signer, enable_operations=True, company=ops_company,
        ) as sess:
            with pytest.raises(ValueError, match="enable_operations"):
                await join_browser(sess, DummyBrowser())

        # authorize_account without tokens rejected; non-Tokens rejected.
        c_plain = make_company()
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
            c = make_company()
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
