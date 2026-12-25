"""Bounded, read-only access to an operator-configured Poppy search index."""
from __future__ import annotations

import ipaddress
import json
import math
import queue
import subprocess
import sys
import threading
from typing import Any, Literal, TypedDict, cast
from urllib.parse import urlsplit

import httpx

from . import PoppyError

__all__ = [
    "SearchError",
    "SearchResponse",
    "search",
]


_WORKERS = threading.BoundedSemaphore(4)
_TOTAL_TIMEOUT = 10.0


class _SearchResponseRequired(TypedDict):
    results: list[dict[str, Any]]


class SearchResponse(_SearchResponseRequired, total=False):
    applied_filters: dict[str, str]
    truncated: bool
    next_offset: int


class SearchError(PoppyError):
    """A search request failed without exposing service details."""


def _endpoint(base_url):
    try:
        url = urlsplit(base_url)
        host = url.hostname
        port = url.port
        if not host or url.username is not None or url.password is not None:
            raise ValueError
        if url.path not in ("", "/") or url.query or url.fragment:
            raise ValueError
        if url.scheme != "https":
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = host.lower() == "localhost"
            if url.scheme != "http" or not loopback:
                raise ValueError
        if port is not None and not 1 <= port <= 65535:
            raise ValueError
        return base_url.rstrip("/") + "/search"
    except (TypeError, ValueError):
        raise SearchError("Invalid search service configuration") from None


def _clean(value, depth=0, path=()):
    if isinstance(value, str):
        return value[:2000]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth >= 8:
        return None
    if isinstance(value, list):
        return [_clean(item, depth + 1, path + ("*",)) for item in value[:20]]
    if isinstance(value, dict):
        return {
            key[:100]: _clean(item, depth + 1, path + (key,))
            for key, item in list(value.items())[:20]
            if isinstance(key, str) and (key.lower() not in {
                "authorization", "password", "token", "access_token", "api_key", "secret"
            } or (path == ("openapi", "operations", "*", "security", "*")
                  and isinstance(item, list) and all(isinstance(scope, str) for scope in item)))
        }
    return None


def search(
    query: str | None = None,
    *,
    base_url: str,
    limit: int = 5,
    offset: int = 0,
    agent_protocol: str | None = None,
    view: Literal["compact", "simple"] = "compact",
    transport: httpx.BaseTransport | None = None,
) -> SearchResponse:
    """Search the configured index. Returned fields are untrusted data."""
    if query is not None and (not isinstance(query, str) or not query.strip() or len(query) > 200):
        raise SearchError("Query must contain 1 to 200 characters")
    if query is not None and len(query.split()) > 32:
        raise SearchError("Query must contain at most 32 words; shorten the question and retry")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
        raise SearchError("Limit must be an integer from 1 to 10")
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= 10000:
        raise SearchError("Offset must be an integer from 0 to 10000")
    if agent_protocol is not None and (not isinstance(agent_protocol, str) or not agent_protocol.strip() or len(agent_protocol) > 200):
        raise SearchError("Agent protocol must contain 1 to 200 characters")
    if query is None and agent_protocol is None:
        raise SearchError("A query or agent protocol is required")
    if view not in ("compact", "simple"):
        raise SearchError("View must be compact or simple")
    endpoint = _endpoint(base_url)
    if transport is None:
        if not _WORKERS.acquire(blocking=False):
            raise SearchError("Search service is busy")
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "poppy_agent.search", "--worker"],
                input=json.dumps({"endpoint": endpoint, "query": query, "limit": limit, "offset": offset, "agent_protocol": agent_protocol, "view": view}),
                capture_output=True, text=True, timeout=_TOTAL_TIMEOUT, check=False,
            )
            if completed.returncode != 0:
                raise SearchError("Search service request failed or returned invalid data")
            return json.loads(completed.stdout)
        except subprocess.TimeoutExpired:
            raise SearchError("Search service timed out") from None
        except (OSError, ValueError):
            raise SearchError("Search service request failed or returned invalid data") from None
        finally:
            _WORKERS.release()
    if not _WORKERS.acquire(blocking=False):
        raise SearchError("Search service is busy")
    result: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def run():
        try:
            result.put((True, _fetch(endpoint, query, limit, offset, agent_protocol, transport, view)))
        except Exception:
            result.put((False, None))
        finally:
            _WORKERS.release()

    try:
        threading.Thread(target=run, daemon=True).start()
    except BaseException:
        _WORKERS.release()
        raise
    try:
        success, payload = result.get(timeout=_TOTAL_TIMEOUT)
    except queue.Empty:
        raise SearchError("Search service timed out") from None
    if not success:
        raise SearchError("Search service request failed or returned invalid data")
    return payload


def _fetch(endpoint, query, limit, offset, agent_protocol, transport, view="compact"):
    try:
        with httpx.Client(timeout=5.0, follow_redirects=False, trust_env=False, transport=transport) as client:
            params = {"limit": limit, "view": view}
            if query is not None:
                params = {"q": query, **params}
            if agent_protocol is not None:
                params["agent_protocol"] = agent_protocol
            if offset:
                params["offset"] = offset
            # Older services can reject the newer simple view; retain their compact response.
            if view == "simple":
                with client.stream("GET", endpoint, params=params, headers={"Accept-Encoding": "identity"}) as response:
                    if response.status_code == 400 and _unsupported_view(response):
                        params["view"] = "compact"
                    else:
                        response.raise_for_status()
                        body = _read_body(response)
            if view != "simple" or params["view"] == "compact":
                with client.stream("GET", endpoint, params=params, headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    body = _read_body(response)
        data = json.loads(body, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ValueError
        if agent_protocol is not None and (not isinstance(data.get("applied_filters"), dict) or data["applied_filters"].get("agent_protocol") != agent_protocol):
            raise ValueError
        result: dict[str, Any] = {"results": [_clean(item) for item in data["results"][:limit] if isinstance(item, dict)]}
        if agent_protocol is not None:
            result["applied_filters"] = {"agent_protocol": agent_protocol}
        if data.get("truncated") is True:
            result["truncated"] = True
        if isinstance(data.get("next_offset"), int) and not isinstance(data["next_offset"], bool) and data["next_offset"] >= 0:
            result["next_offset"] = data["next_offset"]
        return cast(SearchResponse, result)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, UnicodeDecodeError, RecursionError):
        raise SearchError("Search service request failed or returned invalid data") from None


def _unsupported_view(response):
    if response.reason_phrase == "invalid search view":
        return True
    if (response.headers.get("content-encoding", "identity").lower() != "identity"
            or not response.headers.get("content-type", "").lower().startswith("text/html")):
        return False
    body = bytearray()
    for chunk in response.iter_bytes():
        if len(body) + len(chunk) > 4096:
            return False
        body.extend(chunk)
    return b"<p>Message: invalid search view.</p>" in body


def _read_body(response):
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise SearchError("Search service returned unsupported encoding")
    body = bytearray()
    for chunk in response.iter_bytes():
        body.extend(chunk)
        if len(body) > 256 * 1024:
            raise SearchError("Search response is too large")
    return body


def _worker():
    try:
        request = json.load(sys.stdin)
        result = _fetch(request["endpoint"], request["query"], request["limit"], request["offset"], request["agent_protocol"], None, request["view"])
        sys.stdout.write(json.dumps(result, ensure_ascii=True))
    except Exception:
        raise SystemExit(1) from None


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
