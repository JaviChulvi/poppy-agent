"""Shared pytest fixtures and test helpers for poppy-agent tests (SDK-only)."""
from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

import poppy_agent
from poppy_agent import DiscoveryResult
from poppy_agent.conversation import Signer
from poppy_agent.oauth import Tokens


def decode_b64u(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def jwt_claims(token: str) -> tuple[dict[str, Any], dict[str, Any]]:
    header, payload, _ = token.split(".")
    return json.loads(decode_b64u(header)), json.loads(decode_b64u(payload))


def verify_es256(token: str, public_key: ec.EllipticCurvePublicKey) -> tuple[dict[str, Any], dict[str, Any]]:
    header, payload, signature = token.split(".")
    raw = decode_b64u(signature)
    assert len(raw) == 64
    r, s = int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
    public_key.verify(encode_dss_signature(r, s), (header + "." + payload).encode(), ec.ECDSA(hashes.SHA256()))
    return json.loads(decode_b64u(header)), json.loads(decode_b64u(payload))


def make_company(
    domain: str = "example.com",
    *,
    org_domain: str | None = None,
    protocol_version: str = "1.0",
    with_conversation: bool = True,
    with_mcp: bool = True,
    document_extra: dict[str, Any] | None = None,
    issuer_metadata: dict[str, Any] | None = None,
    protected_resource_metadata: dict[str, Any] | None = None,
    identifier: str | None = None,
) -> DiscoveryResult:
    host = org_domain or domain
    doc: dict[str, Any] = {
        "protocol_version": protocol_version,
        "organization": {"name": "Example", "domain": host},
    }
    if with_mcp:
        doc["apis"] = [{"type": "mcp", "url": f"https://{host}/mcp"}]
    if with_conversation:
        doc["agent"] = {"protocols": [{"type": "poppy", "endpoint": f"https://{host}/conversations"}]}
    if document_extra:
        doc.update(document_extra)
    return DiscoveryResult(
        input_domain=domain,
        source_url=f"https://{host}/.well-known/poppy.json",
        protocol_version=protocol_version,
        organization={"name": "Example", "domain": host},
        interfaces={k: doc[k] for k in ("agent", "apis", "web") if k in doc},
        document=doc,
        document_source_url=f"https://{host}/.well-known/poppy.json",
        identifier=identifier if identifier is not None else f"https://{host}",
        issuer_metadata=issuer_metadata,
        protected_resource_metadata=protected_resource_metadata,
    )


def make_tokens(
    *,
    access_token: str = "secret",
    token_type: str = "DPoP",
    refresh_token: str | None = "refresh",
    scopes: set[str] | frozenset[str] = frozenset({"read"}),
    dpop_key: ec.EllipticCurvePrivateKey | None = None,
    issuer: str = "https://example.com",
    client_id: str = "https://agent.example/client",
    resource: str | None = None,
    user_id: str | None = "user",
    **kwargs: Any,
) -> Tokens:
    key = dpop_key if dpop_key is not None or token_type.lower() != "dpop" else ec.generate_private_key(ec.SECP256R1())
    return Tokens(
        access_token,
        token_type,
        refresh_token,
        frozenset(scopes),
        key,
        issuer=issuer,
        client_id=client_id,
        resource=resource,
        user_id=user_id,
        **kwargs,
    )


def patch_sdk_http(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any = None,
    *,
    modules: tuple[Any, ...] = (poppy_agent,),
    company: Any = None,
) -> None:
    async def safe(_url: str) -> None:
        return None

    async def discover(_domain: str) -> Any:
        return company

    patched_discover = False
    patched_client = False
    for mod in modules:
        if company is not None and hasattr(mod, "discover_async"):
            monkeypatch.setattr(mod, "discover_async", discover)
            patched_discover = True
        if hasattr(mod, "_assert_safe_url"):
            monkeypatch.setattr(mod, "_assert_safe_url", safe)
        if hasattr(mod, "_rate_limited"):
            monkeypatch.setattr(mod, "_rate_limited", lambda *_args, **_kw: 0)
        if handler is not None and hasattr(mod, "_safe_client"):
            monkeypatch.setattr(mod, "_safe_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
            patched_client = True
    if company is not None:
        assert patched_discover, "patch_sdk_http(company=...) matched no module with discover_async"
    if handler is not None:
        assert patched_client, "patch_sdk_http(handler=...) matched no module with _safe_client"


@pytest.fixture(scope="session")
def rsa_identity_key() -> rsa.RSAPrivateKey:
    """Reusable RSA-2048 identity key shared across tests to avoid repeated keygen."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="session")
def p256_key() -> ec.EllipticCurvePrivateKey:
    """Reusable P-256 identity key for tests that do not mutate the key."""
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture
def make_signer():
    def _factory(key: Any = None, key_id: str = "key") -> Signer:
        return Signer(key if key is not None else ec.generate_private_key(ec.SECP256R1()), key_id)

    return _factory
