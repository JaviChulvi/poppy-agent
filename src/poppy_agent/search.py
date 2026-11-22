"""Bounded, read-only access to an operator-configured Poppy search index."""

import ipaddress
import json
import math
from urllib.parse import urlsplit

import httpx


class SearchError(Exception):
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


def _clean(value, depth=0):
    if isinstance(value, str):
        return value[:2000]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth >= 6:
        return None
    if isinstance(value, list):
        return [_clean(item, depth + 1) for item in value[:20]]
    if isinstance(value, dict):
        return {
            key[:100]: _clean(item, depth + 1)
            for key, item in list(value.items())[:20]
            if isinstance(key, str) and key.lower() not in {
                "authorization", "password", "token", "access_token", "api_key", "secret"
            }
        }
    return None


def search(query, *, base_url, limit=5, transport=None):
    """Search the configured index. Returned fields are untrusted data."""
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise SearchError("Query must contain 1 to 200 characters")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
        raise SearchError("Limit must be an integer from 1 to 10")
    endpoint = _endpoint(base_url)
    try:
        with httpx.Client(timeout=5.0, follow_redirects=False, trust_env=False, transport=transport) as client:
            with client.stream("GET", endpoint, params={"q": query, "limit": limit}, headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise SearchError("Search service returned unsupported encoding")
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > 256 * 1024:
                        raise SearchError("Search response is too large")
        data = json.loads(body, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ValueError
        return {"results": [_clean(item) for item in data["results"][:limit] if isinstance(item, dict)]}
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, UnicodeDecodeError, RecursionError):
        raise SearchError("Search service request failed or returned invalid data") from None
