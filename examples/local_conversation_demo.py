"""Self-contained offline Poppy 1.0 walkthrough over real local TLS.

Exercises public discovery, `SignedOutConversation(..., company=company, enable_operations=True)`,
Poppy Session/Delegation ES256 signing, Operations v3 approval, and graceful close without
making any external network requests.

Usage:
    python examples/local_conversation_demo.py
"""
from __future__ import annotations

import asyncio
import json
import secrets
import ssl
import tempfile
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpcore
import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import poppy_agent
import poppy_agent.session as session_module
from poppy_agent import discover_async
from poppy_agent.conversation import EventPage, SignedOutConversation, Signer

DEMO_DOMAIN = "demo-shop.example"
CLIENT_ID = "https://agent.example/client.json"


class _LocalPoppyTLSServer:
    """Minimal asyncio TLS mock server speaking Poppy 1.0 discovery + conversation + Operations v3."""

    def __init__(self, workdir: Path) -> None:
        self._workdir = workdir
        self._server: asyncio.AbstractServer | None = None
        self.port = 0
        self.approved = False
        self.closed = False
        self.cert_path, self.key_path = self._generate_cert()

    def _generate_cert(self) -> tuple[Path, Path]:
        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, DEMO_DOMAIN)]))
            .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, DEMO_DOMAIN)]))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(DEMO_DOMAIN)]), critical=False)
            .sign(key, hashes.SHA256())
        )
        cert_path = self._workdir / "demo-cert.pem"
        key_path = self._workdir / "demo-key.pem"
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        )
        return cert_path, key_path

    async def start(self) -> None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(self.cert_path), str(self.key_path))
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0, ssl=ctx)
        self.port = self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    def make_client(self, **_kwargs: Any) -> httpx.AsyncClient:
        """Demo-only TLS client routing DEMO_DOMAIN to 127.0.0.1 with the ephemeral cert.

        Production callers should never patch SDK transport internals: `poppy-agent`
        intentionally pins DNS to public HTTPS addresses to prevent SSRF.
        """
        tls_ctx = ssl.create_default_context(cafile=str(self.cert_path))
        port = self.port

        class _LoopbackTransport(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self._pool = httpcore.AsyncConnectionPool(ssl_context=tls_ctx, retries=0)

            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                host = request.url.host
                raw_path = request.url.raw_path
                headers = list(request.headers.raw)
                body = await request.aread()
                core_req = httpcore.Request(
                    method=request.method.encode("ascii"),
                    url=httpcore.URL(scheme=b"https", host=b"127.0.0.1", port=port, target=raw_path),
                    headers=headers,
                    content=body,
                    extensions={"sni_hostname": host},
                )
                core_resp = await self._pool.handle_async_request(core_req)
                content = await core_resp.aread()
                await core_resp.aclose()
                return httpx.Response(
                    status_code=core_resp.status,
                    headers=core_resp.headers,
                    content=content,
                    request=request,
                )

            async def aclose(self) -> None:
                await self._pool.aclose()

        return httpx.AsyncClient(transport=_LoopbackTransport())

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                request_line = await reader.readline()
                if not request_line:
                    break
                method, target, _ = request_line.decode("ascii").strip().split(" ", 2)
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if line in (b"", b"\r\n", b"\n"):
                        break
                    name, _, value = line.decode("latin1").partition(":")
                    headers[name.strip().lower()] = value.strip()
                content_len = int(headers.get("content-length", "0"))
                raw_body = await reader.readexactly(content_len) if content_len else b""
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                status, payload = self._route(method, target.split("?", 1)[0], headers, body)
                encoded = json.dumps(payload).encode("utf-8")
                response = (
                    f"HTTP/1.1 {status} OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(encoded)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii") + encoded
                writer.write(response)
                await writer.drain()
                break
        finally:
            writer.close()
            await writer.wait_closed()

    def _route(self, method: str, path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/.well-known/poppy.json":
            return 200, {
                "protocol_version": "1.0",
                "organization": {"name": "Demo Outdoor Shop", "domain": DEMO_DOMAIN},
                "agent": {
                    "protocols": [{"type": "poppy", "endpoint": f"https://{DEMO_DOMAIN}/conversations"}],
                },
                "extensions": {
                    "operations": [{"version": "3"}],
                },
            }
        if method == "GET" and path == "/.well-known/oauth-protected-resource":
            return 404, {}
        if method == "POST" and path == "/conversations":
            assert "poppy-session" in headers, "Missing Poppy-Session JWT"
            exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
            return 201, {
                "conversation_id": "cnv_demo_1",
                "cursor": "cur_1",
                "has_more": False,
                "working": False,
                "closed": False,
                "handoff": "none",
                "responder": "agent",
                "events": [
                    {
                        "id": "evt_1",
                        "type": "message",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "message": {
                            "id": "msg_1",
                            "role": "company",
                            "author": {"type": "agent"},
                            "text": "I can exchange order #42 for size Medium ($0 difference). Please approve.",
                            "extensions": {
                                "operations": {
                                    "operation": {
                                        "operation_id": "op_exchange_42",
                                        "revision": "rev_1",
                                        "summary": "Exchange order #42 jacket from Large to Medium ($0.00 difference)",
                                        "terms": {"order_id": "42", "new_size": "M", "price_difference": "$0.00"},
                                        "expires_at": exp_iso,
                                    }
                                }
                            },
                        },
                    }
                ],
            }
        if method == "POST" and path == "/conversations/cnv_demo_1/messages":
            assert "poppy-session" in headers
            approval = body.get("message", {}).get("extensions", {}).get("operations", {}).get("approval")
            if isinstance(approval, dict) and approval.get("operation_id") == "op_exchange_42" and approval.get("revision") == "rev_1":
                self.approved = True
            return 202, {
                "conversation_id": "cnv_demo_1",
                "cursor": "cur_2",
                "has_more": False,
                "working": False,
                "closed": False,
                "handoff": "none",
                "responder": "agent",
                "events": [],
            }
        if method == "POST" and path == "/conversations/cnv_demo_1/close":
            self.closed = True
            return 202, {"conversation_id": "cnv_demo_1"}
        return 404, {"error": "not_found"}


async def run_demo() -> None:
    with tempfile.TemporaryDirectory(prefix="poppy-demo-") as tmp:
        server = _LocalPoppyTLSServer(Path(tmp))
        await server.start()

        async def _demo_resolve(_host: str) -> list[str]:
            return ["93.184.216.34"]

        with ExitStack() as stack:
            # Offline-demo-only transport/DNS hooks (never needed against real HTTPS companies)
            stack.enter_context(patch.object(poppy_agent, "_resolve_addresses", _demo_resolve))
            stack.enter_context(patch.object(poppy_agent, "_safe_client", server.make_client))
            stack.enter_context(patch.object(session_module, "_safe_client", server.make_client))
            try:
                company = await discover_async(DEMO_DOMAIN)
                print(f"1. Discovered {company.organization['name']} (Poppy {company.protocol_version})")

                key = ec.generate_private_key(ec.SECP256R1())
                signer = Signer(key, "demo-es256-key")

                pairwise_ids: dict[str, str] = {}

                async def pairwise_user_id(issuer: str) -> str:
                    # Ephemeral per-issuer random mapping for this offline demo;
                    # production hosts persist one random pairwise ID per (user, issuer).
                    return pairwise_ids.setdefault(issuer, f"demo-user-{secrets.token_urlsafe(18)}")

                async with SignedOutConversation(
                    DEMO_DOMAIN,
                    client_id=CLIENT_ID,
                    pairwise_user_id=pairwise_user_id,
                    signer=signer,
                    company=company,
                    enable_operations=True,
                ) as conv:
                    page = await conv.send("Please exchange order #42 to size Medium.", wait=0)
                    assert isinstance(page, EventPage)
                    reply = page.events[0]["message"]["text"]
                    print(f"2. Company replied: {reply}")
                    conv.acknowledge_events()

                    pending = conv.pending_operation()
                    assert pending is not None
                    print(f"3. Pending operation: {pending['operation_id']} — {pending['summary']}")

                    expected_terms = {"order_id": "42", "new_size": "M", "price_difference": "$0.00"}

                    def approve_terms(preview: dict[str, Any]) -> bool:
                        terms = preview.get("terms")
                        print(f"4. Reviewing exact terms: summary={preview['summary']!r}, terms={terms!r}")
                        return terms == expected_terms

                    await conv.approve_operation(
                        pending["operation_id"],
                        pending["revision"],
                        authorize=approve_terms,
                        input_type="explicit_consent",
                        reference="demo-approval-1",
                    )
                    print(f"5. Operation approved on server: {server.approved}")

                    await conv.close()
                    print(f"6. Conversation closed cleanly: {server.closed}")
            finally:
                await server.close()


if __name__ == "__main__":
    asyncio.run(run_demo())
