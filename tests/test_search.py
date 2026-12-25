import json

import httpx
import pytest

from poppy_agent.search import SearchError, search


def test_search_uses_configured_endpoint_and_bounds_results():
    def handler(request):
        assert str(request.url) == "http://localhost:8080/search?q=coffee&limit=2&view=compact"
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"results": [
            {"domain": "example.com", "description": "x" * 3000, "api_key": "secret"},
            {"domain": "another.com"}, {"domain": "extra.com"},
        ]})

    result = search("coffee", base_url="http://localhost:8080", limit=2, transport=httpx.MockTransport(handler))
    assert len(result["results"]) == 2
    assert len(result["results"][0]["description"]) == 2000
    assert "api_key" not in result["results"][0]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("url", ["http://example.com", "http://localhost.example.com", "https://user:secret@example.com", "https://example.com/?token=secret", "https://example.com/path"])
def test_rejects_unsafe_config(url):
    with pytest.raises(SearchError, match="configuration"):
        search("coffee", base_url=url)


def test_redirect_does_not_follow_or_disclose_location():
    seen = []
    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(302, headers={"location": "https://secret.example/"})
    with pytest.raises(SearchError) as exc:
        search("coffee", base_url="https://index.example", transport=httpx.MockTransport(handler))
    assert seen == ["index.example"]
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("body", [b'{"results":[NaN]}', b'{"results":{}}', b'x' * (256 * 1024 + 1)])
def test_invalid_and_oversized_responses(body):
    with pytest.raises(SearchError):
        search("coffee", base_url="https://index.example", transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)))


@pytest.mark.parametrize("query,limit", [("", 1), ("x" * 201, 1), ("ok", 0), ("ok", 11), ("ok", True)])
def test_invalid_arguments(query, limit):
    with pytest.raises(SearchError):
        search(query, base_url="https://index.example", limit=limit)


def test_query_limits_before_request():
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})
    transport = httpx.MockTransport(handler)
    for query in ("x" * 200, " ".join(["word"] * 32)):
        search(query, base_url="http://localhost", transport=transport)
    for query, message in (("x" * 201, "200 characters"), (" ".join(["word"] * 33), "32 words")):
        with pytest.raises(SearchError, match=message):
            search(query, base_url="http://localhost", transport=transport)
    assert len(requests) == 2


def test_total_timeout_stops_waiting_for_trickling_response(monkeypatch):
    import threading
    import time

    import poppy_agent.search as search_module

    release = threading.Event()
    finished = threading.Event()
    class Trickle(httpx.SyncByteStream):
        def __iter__(self):
            try:
                yield b'{"results":'
                release.wait(timeout=2)
                yield b'[]}'
            finally:
                finished.set()
    monkeypatch.setattr(search_module, "_TOTAL_TIMEOUT", 0.05)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=Trickle()))
    start = time.monotonic()
    try:
        with pytest.raises(SearchError, match="timed out"):
            search("coffee", base_url="https://index.example", transport=transport)
        assert time.monotonic() - start < 0.5
    finally:
        release.set()
        assert finished.wait(timeout=2)


def test_real_worker_is_terminated_on_trickle(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import poppy_agent.search as search_module
    entered = threading.Event()
    trickled = threading.Event()
    closed = threading.Event()
    done = threading.Event()
    stop = threading.Event()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            entered.set()
            try:
                self.send_response(200)
                self.end_headers()
                for _ in range(2):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                trickled.set()
                while not stop.is_set():
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    stop.wait(0.05)
            except ConnectionError:
                closed.set()
            finally:
                done.set()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(search_module, "_TOTAL_TIMEOUT", 1.5)
    try:
        with pytest.raises(SearchError, match="timed out"):
            search("coffee", base_url=f"http://127.0.0.1:{server.server_port}")
        assert trickled.is_set()
        assert closed.wait(timeout=2)
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join()
        if entered.is_set():
            done.wait(timeout=2)


def test_search_keeps_openapi_operation_security_requirements():
    item = {"domain": "example.com", "openapi": {"operations": [{"method": "GET", "security": [{"oauth": ["orders:read"]}]}]}}
    result = search("orders", base_url="http://localhost:8080", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"results": [item]})))
    assert result["results"][0]["openapi"]["operations"][0]["security"] == [{"oauth": ["orders:read"]}]


def test_search_preserves_security_scheme_names_but_redacts_credentials():
    item = {"api_key": "secret", "openapi": {"operations": [{
        "security": [{"token": [], "api_key": ["read"]}], "token": "secret"
    }]}}
    result = search("orders", base_url="http://localhost:8080", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"results": [item]})))
    cleaned = result["results"][0]
    assert "api_key" not in cleaned
    operation = cleaned["openapi"]["operations"][0]
    assert "token" not in operation
    assert operation["security"] == [{"token": [], "api_key": ["read"]}]


def test_search_passes_offset_and_preserves_truncation():
    def handler(request):
        assert request.url.params["offset"] == "2"
        return httpx.Response(200, json={"results": [{"domain": "example.com", "details_truncated": True}], "truncated": True, "next_offset": 3})
    result = search("coffee", base_url="http://localhost:8080", offset=2, transport=httpx.MockTransport(handler))
    assert result == {"results": [{"domain": "example.com", "details_truncated": True}], "truncated": True, "next_offset": 3}


def test_agent_protocol_filter_requires_service_acknowledgement():
    def handler(request):
        assert request.url.params['agent_protocol'] == 'ucp'
        return httpx.Response(200, json={'results': [], 'applied_filters': {'agent_protocol': 'ucp'}})
    result = search('coffee', base_url='http://localhost', agent_protocol='ucp', transport=httpx.MockTransport(handler))
    assert result['applied_filters'] == {'agent_protocol': 'ucp'}
    for payload in ({'results': []}, {'results': [], 'applied_filters': {'agent_protocol': 'poppy'}}):
        with pytest.raises(SearchError):
            search('coffee', base_url='http://localhost', agent_protocol='ucp', transport=httpx.MockTransport(lambda _, payload=payload: httpx.Response(200, json=payload)))


def test_filter_only_requires_acknowledgement_and_preserves_pagination():
    def handler(request):
        assert 'q' not in request.url.params
        assert request.url.params['agent_protocol'] == 'ucp'
        assert request.url.params['offset'] == '2'
        return httpx.Response(200, json={'results': [{'domain': 'example.com'}],
                                        'applied_filters': {'agent_protocol': 'ucp'},
                                        'truncated': True, 'next_offset': 3})
    result = search(base_url='http://localhost', agent_protocol='ucp', offset=2, limit=1,
                    transport=httpx.MockTransport(handler))
    assert result['next_offset'] == 3 and len(result['results']) == 1
    with pytest.raises(SearchError):
        search(base_url='http://localhost', agent_protocol='ucp',
               transport=httpx.MockTransport(lambda _: httpx.Response(200, json={'results': []})))
    with pytest.raises(SearchError):
        search(base_url='http://localhost', transport=httpx.MockTransport(lambda _: pytest.fail('unexpected request')))


@pytest.mark.parametrize('value', ['', '   ', 'x' * 201, 123])
def test_invalid_agent_protocol(value):
    with pytest.raises(SearchError):
        search('coffee', base_url='http://localhost', agent_protocol=value)


def test_simple_view_falls_back_only_for_older_service_and_preserves_pagination():
    seen = []
    def handler(request):
        seen.append(request.url.params['view'])
        if len(seen) == 1:
            return httpx.Response(400, extensions={'reason_phrase': b'invalid search view'})
        return httpx.Response(200, json={'results': [{'domain': 'example.com'}], 'next_offset': 5})
    result = search('coffee', base_url='http://localhost:8080', view='simple', transport=httpx.MockTransport(handler))
    assert seen == ['simple', 'compact']
    assert result == {'results': [{'domain': 'example.com'}], 'next_offset': 5}


def test_simple_view_returns_service_descriptions_and_filters():
    def handler(request):
        assert request.url.params['view'] == 'simple'
        return httpx.Response(200, json={'results': [{'name': 'Example', 'description': 'Coffee'}],
                                         'applied_filters': {'agent_protocol': 'poppy'}, 'next_offset': 1})
    result = search('coffee', base_url='http://localhost:8080', agent_protocol='poppy', view='simple', transport=httpx.MockTransport(handler))
    assert result == {'results': [{'name': 'Example', 'description': 'Coffee'}],
                      'applied_filters': {'agent_protocol': 'poppy'}, 'next_offset': 1}


@pytest.mark.parametrize('body, fallback', [
    (b'<!DOCTYPE HTML>\n<html lang="en">\n    <head>\n        <meta charset="utf-8">\n        <style type="text/css">\n            :root {\n                color-scheme: light dark;\n            }\n        </style>\n        <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        <p>Error code: 400</p>\n        <p>Message: invalid search view.</p>\n        <p>Error code explanation: 400 - Bad request syntax or unsupported method.</p>\n    </body>\n</html>\n', True),
    (b'<p>Message: invalid limit.</p>', False),
    (b'<p>Message: invalid search view.</p>' + b'x' * 4096, False),
])
def test_simple_view_old_error_body_is_bounded_and_filter_is_acknowledged(body, fallback):
    seen = []
    def handler(request):
        seen.append(request.url.params['view'])
        if len(seen) == 1:
            return httpx.Response(400, headers={'content-type': 'text/html;charset=utf-8'}, content=body)
        return httpx.Response(200, json={'results': []})  # Old service ignored the filter.
    with pytest.raises(SearchError):
        search('coffee', base_url='http://localhost', agent_protocol='ucp', view='simple',
               transport=httpx.MockTransport(handler))
    assert seen == (['simple', 'compact'] if fallback else ['simple'])


@pytest.mark.parametrize('raw', [b'{"results": [NaN]}', b'{"results": ' + b'[' * 80 + b']' * 80 + b'}'])
def test_search_rejects_nan_and_deep_json(raw):
    with pytest.raises(SearchError):
        search('coffee', base_url='http://localhost', transport=httpx.MockTransport(lambda _: httpx.Response(200, content=raw)))
