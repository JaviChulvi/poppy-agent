import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import poppy_agent.session as session_module
from poppy_agent import DiscoveryError
from poppy_agent._page_content import (
    MAX_PAGE_BYTES,
    MAX_PAGE_TEXT,
    extract_page_content,
)
from poppy_agent.conversation import ProtocolError, RetryLater, Signer
from poppy_agent.session import SignedOutSession


def test_static_visible_content_and_title():
    page = b'''<!doctype html><html><head><title>Example &amp; Co</title>
    <meta name="description" content="secret"><style>hidden style</style>
    <script>head secret</script></head><body><h1>Hello &amp; welcome</h1>
    <p>Fresh <b>tasty</b> food&#33;</p><script>secret()</script>
    <style>secret style</style><template>template secret</template>
    <div hidden>hidden secret</div><span aria-hidden="true">private</span>
    <div style="display: none">css secret</div><p>Last\x1b[31m line</p></body></html>'''
    result = extract_page_content(page, 'text/html; charset=UTF-8')
    assert result == {'title': 'Example & Co', 'text': 'Hello & welcome Fresh tasty food! Last[31m line', 'truncated': False}


def test_empty_js_page_plain_text_and_output_limit():
    assert extract_page_content(b'<html><head><title>App</title></head><body><script>render()</script></body></html>', 'text/html') == {'title': 'App', 'text': '', 'truncated': False}
    assert extract_page_content(b'<head><title>T</title><body><p>Article</p>', 'text/html') == {'title': 'T', 'text': 'Article', 'truncated': False}
    assert extract_page_content(b'<title>T</title><body>Article</body>', 'text/html') == {'title': 'T', 'text': 'Article', 'truncated': False}
    assert extract_page_content(b'hello\nworld', 'text/plain') == {'title': '', 'text': 'hello world', 'truncated': False}
    out = extract_page_content(b'x' * (MAX_PAGE_TEXT + 1), 'text/plain; charset=utf-8')
    assert out['text'] == 'x' * MAX_PAGE_TEXT and out['truncated']


@pytest.mark.parametrize('body,content_type', [
    (b'x' * (MAX_PAGE_BYTES + 1), 'text/html'),
    (b'\xff', 'text/html'),
    (b'x', 'text/html; charset=iso-8859-1'),
    (b'x', 'application/json'),
    (b'x', ''),
])
def test_invalid_pages_fail(body, content_type):
    with pytest.raises(ValueError):
        extract_page_content(body, content_type)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def page_setup(monkeypatch):
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}],
                  'tasks': {'endpoint': 'https://example.com/tasks'}},
        issuer_metadata={'token_endpoint': 'https://example.com/oauth/token'})
    async def discover(_):
        return company
    async def safe(_):
        pass
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_rate_limited', lambda *args: args[1] if len(args) > 1 else 0)
    return company


def page_session(**kwargs):
    return SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='person',
        signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key'), **kwargs)


def claims(req):
    payload = req.headers['poppy-session'].split('.')[1]
    return json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))


def test_read_redirects_are_individually_authorized_and_credential_free(page_setup, monkeypatch):
    calls, authorizations, destinations = [], [], []
    def handle(req):
        calls.append(req)
        if req.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': []})
        if req.url.path == '/first':
            return httpx.Response(302, headers={'location': '/second', 'set-cookie': 'secret=bad; Path=/'})
        if req.url.path == '/second':
            return httpx.Response(302, headers={'location': 'https://cdn.example/third', 'set-cookie': 'secret=bad; Path=/'})
        return httpx.Response(200, headers={'content-type': 'text/html'}, content=b'<title>Catalog</title><p>Hello</p>')
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session(authorize_destination=lambda url: destinations.append(url) or True) as s:
            await s.task_coverage()
            return await s.read_page('https://example.com/first', authorize_page=lambda url: authorizations.append(url) or True)
    result = run(exercise())
    pages = calls[1:]
    assert result == {'url': 'https://cdn.example/third', 'title': 'Catalog', 'text': 'Hello', 'truncated': False}
    assert authorizations == [str(req.url) for req in pages]
    assert destinations == []
    assert all(not any(h in r.headers for h in ('cookie', 'authorization', 'dpop')) for r in pages)
    first, second = map(claims, pages[:2])
    assert first['sid'] == second['sid'] and first['jti'] != second['jti']
    assert first['htu'] == str(pages[0].url) and second['htu'] == str(pages[1].url)
    assert 'ath' not in first and 'ath' not in second and 'poppy-session' not in pages[2].headers


def test_page_refusals_before_io(page_setup, monkeypatch):
    called = []
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda r: called.append(r) or (httpx.Response(200, json={}) if r.url.path == '/tasks' else httpx.Response(200, headers={'content-type': 'text/html'}, content=b'<p>Article</p>')))))
    async def exercise():
        async with page_session() as s:
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/page', authorize_page=lambda _: True)
            assert exc.value.code == 'coverage_required'
            await s.task_coverage()
            for url in ('https://example.com/.well-known/anything', 'https://example.com/mcp', 'https://example.com/oauth/token', 'https://example.com/tasks'):
                with pytest.raises(ValueError):
                    await s.read_page(url, authorize_page=lambda _: True)
            with pytest.raises(DiscoveryError):
                await s.read_page('https://example.com/page', authorize_page=lambda _: False)
            page_setup.document['web'] = {'disabled': True}
            result = await s.read_page('https://example.com/page', authorize_page=lambda _: True)
            assert result['text'] == 'Article'
    run(exercise())
    assert [r.url.path for r in called] == ['/tasks', '/page']


@pytest.mark.parametrize('status,headers,body', [
    (200, {'content-type': 'application/json'}, b'{}'),
    (200, {'content-type': 'text/html'}, b'\xff'),
    (200, {'content-type': 'text/plain'}, b'x' * (MAX_PAGE_BYTES + 1)),
    (200, {'content-type': 'text/html', 'content-encoding': 'gzip'}, b'content'),
])
def test_invalid_transport_response(page_setup, monkeypatch, status, headers, body):
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={}) if r.url.path == '/tasks' else httpx.Response(status, headers=headers, content=body))))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            with pytest.raises(ProtocolError):
                await s.read_page('https://example.com/page', authorize_page=lambda _: True)
    run(exercise())


def test_redirect_refusal_and_429(page_setup, monkeypatch):
    calls = []
    def handle(req):
        calls.append(req)
        if req.url.path == '/tasks': return httpx.Response(200, json={})
        if req.url.path == '/start': return httpx.Response(302, headers={'location': 'https://other.example/page'})
        return httpx.Response(429, headers={'retry-after': '42'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            with pytest.raises(DiscoveryError):
                await s.read_page('https://example.com/start', authorize_page=lambda url: url.startswith('https://example.com/'))
            with pytest.raises(RetryLater) as exc:
                await s.read_page('https://example.com/limited', authorize_page=lambda _: True)
            assert exc.value.retry_after == 42
    run(exercise())
    assert [r.url.path for r in calls] == ['/tasks', '/start', '/limited']


def test_session_end_refreshes_coverage_and_reauthorizes_exact_redirect(page_setup, monkeypatch):
    calls, authorized = [], []
    def handle(req):
        calls.append(req)
        if req.url.path == '/tasks': return httpx.Response(200, json={})
        if req.url.path == '/start': return httpx.Response(302, headers={'location': '/page'})
        if sum(r.url.path == '/page' for r in calls) == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(200, headers={'content-type': 'text/plain'}, content=b'ok')
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            assert (await s.read_page('https://example.com/start', authorize_page=lambda u: authorized.append(u) or True))['text'] == 'ok'
    run(exercise())
    assert [r.url.path for r in calls] == ['/tasks', '/start', '/page', '/tasks', '/page']
    assert authorized == ['https://example.com/start', 'https://example.com/page', 'https://example.com/page']
    assert claims(calls[2])['sid'] != claims(calls[4])['sid']


@pytest.mark.parametrize('mode', ['excluded', 'repeat', 'denied', 'off_origin'])
def test_renewal_refuses_unsafe_replay(page_setup, monkeypatch, mode):
    calls, authorizations = [], []
    def handle(req):
        calls.append(req)
        if req.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Anything'}]} if mode == 'excluded' and len(calls) > 1 else {})
        if mode == 'off_origin' and req.url.host == 'example.com':
            return httpx.Response(302, headers={'location': 'https://other.example/page'})
        return httpx.Response(400, json={'error': 'session_ended'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    def authorize(url):
        authorizations.append(url)
        return mode != 'denied' or len(authorizations) == 1
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            with pytest.raises((ProtocolError, DiscoveryError)) as exc:
                await s.read_page('https://example.com/page', authorize_page=authorize)
            assert getattr(exc.value, 'code', None) == {'excluded': 'coverage_required', 'repeat': 'session_ended', 'off_origin': 'page_request_failed'}.get(mode, getattr(exc.value, 'code', None))
            if mode == 'excluded':
                assert exc.value.task_coverage['excluded_tasks'] == [{'task': 'Anything'}]
    run(exercise())
    assert len(calls) == (4 if mode == 'repeat' else 3)


def test_deeply_nested_hidden_elements_remain_bounded_and_hidden():
    depth = 4000
    markup = b'<div hidden>' + b'<div>' * depth + b'not visible' + b'</div>' * depth + b'</div><p>visible</p>'
    assert extract_page_content(markup, 'text/html')['text'] == 'visible'


def test_alias_exclusions_and_version_error_invalidate_coverage(page_setup, monkeypatch):
    calls = []
    page_setup.document['apis'][0]['url'] = 'https://example.com/%6dcp'
    def handle(req):
        calls.append(str(req.url))
        if req.url.path == '/tasks': return httpx.Response(200, json={})
        return httpx.Response(400, json={'error': 'version_unsupported'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            s._skill_index = (s.sid, 'https://example.com/', [('x', 'description', '/skills/instructions')])
            for path in ('/mcp', '/mcp/method', '/skills/instructions', '/skills/instructions/more'):
                with pytest.raises(ValueError):
                    await s.read_page('https://example.com' + path, authorize_page=lambda _: True)
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/version', authorize_page=lambda _: True)
            assert exc.value.code == 'version_unsupported'
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/another', authorize_page=lambda _: True)
            assert exc.value.code == 'coverage_required'
    run(exercise())
    assert calls == ['https://example.com/tasks', 'https://example.com/version']


def test_version_rejection_rediscovers_but_same_wire_version_does_not_retry(page_setup, monkeypatch):
    import copy
    calls, discoveries = [], []
    updated = copy.deepcopy(page_setup)
    updated.protocol_version = '1.1'
    async def discover(domain):
        discoveries.append(domain)
        return page_setup if len(discoveries) == 1 else updated
    def handle(req):
        calls.append(req)
        return httpx.Response(200, json={}) if req.url.path == '/tasks' else httpx.Response(400, json={'error': 'version_unsupported'})
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            old_sid = s.sid
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/page', authorize_page=lambda _: True)
            assert exc.value.code == 'version_unsupported' and s.sid == old_sid
    run(exercise())
    assert len(discoveries) == 2
    assert [r.url.path for r in calls] == ['/tasks', '/page']


def test_renewed_exclusions_block_concurrent_page(page_setup, monkeypatch):
    calls = []
    def handle(req):
        calls.append(req)
        if req.url.path == '/tasks':
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Anything'}]} if len(calls) > 1 else {})
        return httpx.Response(400, json={'error': 'session_ended'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        published, resume = asyncio.Event(), asyncio.Event()
        original = SignedOutSession._task_coverage
        async def pause(self, *, page_recovery=False):
            result = await original(self, page_recovery=page_recovery)
            if page_recovery:
                published.set()
                await resume.wait()
            return result
        monkeypatch.setattr(SignedOutSession, '_task_coverage', pause)
        async with page_session() as s:
            await s.task_coverage()
            first = asyncio.create_task(s.read_page('https://example.com/page', authorize_page=lambda _: True))
            await published.wait()
            second = asyncio.create_task(s.read_page('https://example.com/other', authorize_page=lambda _: True))
            await asyncio.sleep(0)
            resume.set()
            for task in (first, second):
                with pytest.raises(ProtocolError) as exc:
                    await task
                assert exc.value.code == 'coverage_required'
    run(exercise())
    assert [r.url.path for r in calls] == ['/tasks', '/page', '/tasks']


def test_renewal_coverage_rejection_does_not_rotate_again(page_setup, monkeypatch):
    calls = []
    def handle(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(200, json={})
        return httpx.Response(400, json={'error': 'session_ended'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/page', authorize_page=lambda _: True)
            assert exc.value.code == 'session_ended'
            assert s.sid == claims(calls[-1])['sid'] != claims(calls[-2])['sid']
    run(exercise())
    assert [r.url.path for r in calls] == ['/tasks', '/page', '/tasks']


@pytest.mark.parametrize('failure', ['dns', 'transport'])
def test_renewal_unavailable_coverage_requires_explicit_continue(page_setup, monkeypatch, failure):
    calls, tasks_checks = [], []
    async def safe(url):
        if url.endswith('/tasks'):
            tasks_checks.append(url)
            if failure == 'dns' and len(tasks_checks) == 2:
                raise session_module._AddressLookupFailed('unsafe_address', 'DNS unavailable')
    def handle(req):
        calls.append(req)
        if req.url.path == '/tasks':
            if failure == 'transport' and len(tasks_checks) == 2:
                raise httpx.ConnectError('offline', request=req)
            return httpx.Response(200, json={})
        if sum(r.url.path == '/page' for r in calls) == 1:
            return httpx.Response(400, json={'error': 'session_ended'})
        return httpx.Response(200, headers={'content-type': 'text/plain'}, content=b'ok')
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    async def exercise():
        async with page_session() as s:
            await s.task_coverage()
            old_sid = s.sid
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/page', authorize_page=lambda _: True)
            assert exc.value.code == 'coverage_unavailable'
            assert s.sid != old_sid and s._coverage_unavailable_sid == s.sid
            assert sum(r.url.path == '/page' for r in calls) == 1
            with pytest.raises(ProtocolError) as exc:
                await s.read_page('https://example.com/page', authorize_page=lambda _: True)
            assert exc.value.code == 'coverage_required'
            s.continue_without_task_coverage()
            assert (await s.read_page('https://example.com/page', authorize_page=lambda _: True))['text'] == 'ok'
    run(exercise())


def test_html5_optional_end_tags_and_hidden_siblings():
    """HTML5 optional end tags must close before evaluating visible siblings and parent end tags."""
    assert extract_page_content(b"<ul><li hidden>Secret<li>Visible</ul><p>After</p>", "text/html")["text"] == "Visible After"
    assert extract_page_content(b"<ul><li hidden>Secret</ul><p>After</p>", "text/html")["text"] == "After"
    assert extract_page_content(b"<p hidden>Secret<div>Visible</div>", "text/html")["text"] == "Visible"
    assert extract_page_content(b"<table><tr><td hidden>Secret<td>Visible</tr></table><p>After</p>", "text/html")["text"] == "Visible After"
    assert extract_page_content(b"<table><tr><td hidden>Secret</tr></table><p>After</p>", "text/html")["text"] == "After"
    assert extract_page_content(b"<div hidden><ul><li>A<li>B</ul></div><p>After</p>", "text/html")["text"] == "After"
    assert extract_page_content(b"<ul><li hidden>A<ul><li>B</ul><li>C</ul>", "text/html")["text"] == "C"
    assert extract_page_content(b"<ul><li hidden><p>Secret<li>Visible</ul>", "text/html")["text"] == "Visible"
    assert extract_page_content(b"<dl><dd hidden><p>Secret<dt>Visible</dl>", "text/html")["text"] == "Visible"
    assert extract_page_content(b"<table><tr><td hidden><p>Secret<td>Visible</table>", "text/html")["text"] == "Visible"
