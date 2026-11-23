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
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import poppy_agent.search as search_module
    closed = threading.Event()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                closed.set()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(search_module, "_TOTAL_TIMEOUT", 0.5)
    try:
        with pytest.raises(SearchError, match="timed out"):
            search("coffee", base_url=f"http://127.0.0.1:{server.server_port}")
        assert closed.wait(timeout=2)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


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


@pytest.mark.parametrize('payload', [
    {'results': []},
    {'applied_filters': {'agent_protocol': 'poppy'}, 'results': [{'domain': 'example.com'}]},
    {'applied_filters': {'agent_protocol': 'poppy'}, 'results': [{'agent_protocols': ['ucp']}]},
    {'applied_filters': {'agent_protocol': 'ucp'}, 'results': []},
])
def test_protocol_filter_rejects_unacknowledged_or_unverifiable_results(payload):
    with pytest.raises(SearchError):
        search('coffee', base_url='http://localhost', agent_protocol='poppy',
               transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))


@pytest.mark.parametrize('value', ['', 'x' * 201, 1, True])
def test_invalid_agent_protocol(value):
    with pytest.raises(SearchError):
        search('coffee', base_url='http://localhost', agent_protocol=value)


def test_protocol_filter_uses_worker_and_verifies_local_index():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    class Handler(BaseHTTPRequestHandler):
        acknowledge = True
        def log_message(self, *args):
            pass
        def do_GET(self):
            query = parse_qs(urlsplit(self.path).query)
            assert query['agent_protocol'] == ['poppy']
            result = {'results': [{'domain': 'example.com', 'agent_protocols': ['poppy']}]}
            if self.acknowledge:
                result['applied_filters'] = {'agent_protocol': 'poppy'}
            payload = json.dumps(result).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = search('coffee', base_url=f'http://127.0.0.1:{server.server_port}', agent_protocol='poppy')
        assert result['results'][0]['agent_protocols'] == ['poppy']
        Handler.acknowledge = False
        with pytest.raises(SearchError):
            search('coffee', base_url=f'http://127.0.0.1:{server.server_port}', agent_protocol='poppy')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
