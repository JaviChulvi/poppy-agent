import json

import httpx
import pytest

from poppy_agent.search import SearchError, search


def test_search_uses_configured_endpoint_and_bounds_results():
    def handler(request):
        assert str(request.url) == "http://localhost:8080/search?q=coffee&limit=2"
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
