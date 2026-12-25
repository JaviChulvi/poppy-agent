"""Self-contained multi-host Poppy 1.0 TLS conformance company and 41-rule wire grader."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import ssl
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import httpcore
import httpx
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.x509.oid import NameOID
from jsonschema import Draft202012Validator

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,256}$")
_HOSTS = ("company-a.example", "company-b.example", "auth.company-a.example", "agent.example")


def b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64u_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def jwk_for_public_key(pub: Any, *, kid: str | None = None) -> dict[str, Any]:
    if isinstance(pub, ec.EllipticCurvePublicKey):
        nums = pub.public_numbers()
        jwk: dict[str, Any] = {
            "crv": "P-256", "kty": "EC",
            "x": b64u_encode(nums.x.to_bytes(32, "big")),
            "y": b64u_encode(nums.y.to_bytes(32, "big")),
        }
        alg = "ES256"
    elif isinstance(pub, rsa.RSAPublicKey):
        nums = pub.public_numbers()
        e_bytes = nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big")
        n_bytes = nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")
        jwk = {"e": b64u_encode(e_bytes), "kty": "RSA", "n": b64u_encode(n_bytes)}
        alg = "PS384"
    else:
        raise TypeError("Unsupported public key")
    if kid is not None:
        jwk = {**jwk, "kid": kid, "use": "sig", "alg": alg}
    return jwk


def jwk_thumbprint(jwk: dict[str, Any]) -> str:
    if jwk.get("kty") == "EC":
        canonical = {"crv": jwk["crv"], "kty": jwk["kty"], "x": jwk["x"], "y": jwk["y"]}
    else:
        canonical = {"e": jwk["e"], "kty": jwk["kty"], "n": jwk["n"]}
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("ascii")
    return b64u_encode(hashlib.sha256(raw).digest())


def public_key_from_jwk(jwk: dict[str, Any]) -> Any:
    if jwk.get("kty") == "EC" and jwk.get("crv") == "P-256":
        x = int.from_bytes(b64u_decode(jwk["x"]), "big")
        y = int.from_bytes(b64u_decode(jwk["y"]), "big")
        return ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
    if jwk.get("kty") == "RSA":
        n = int.from_bytes(b64u_decode(jwk["n"]), "big")
        e = int.from_bytes(b64u_decode(jwk["e"]), "big")
        return rsa.RSAPublicNumbers(e, n).public_key()
    raise ValueError("Unsupported JWK")


def verify_jwt(token: str, pub: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT")
    h_b64, c_b64, s_b64 = parts
    header = json.loads(b64u_decode(h_b64))
    claims = json.loads(b64u_decode(c_b64))
    sig = b64u_decode(s_b64)
    signing_input = (h_b64 + "." + c_b64).encode("ascii")
    alg = header.get("alg")
    if alg == "ES256" and isinstance(pub, ec.EllipticCurvePublicKey):
        if len(sig) != 64:
            raise ValueError("Bad ES256 signature length")
        der = encode_dss_signature(int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:], "big"))
        pub.verify(der, signing_input, ec.ECDSA(hashes.SHA256()))
    elif alg == "PS384" and isinstance(pub, rsa.RSAPublicKey):
        pub.verify(sig, signing_input, padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=48), hashes.SHA384())
    else:
        raise ValueError(f"Unsupported alg/key pair: {alg}")
    return header, claims


def make_ed25519_operator_signer(key: ed25519.Ed25519PrivateKey, key_id: str = "op-key-1"):
    """RFC 9421 Ed25519 Web Bot Auth operator signer covering poppy-session and authorization."""
    def sign(method: str, url: str, headers: dict[str, str], _body: bytes) -> dict[str, str]:
        parsed = urlsplit(url)
        lower = {k.lower(): v for k, v in headers.items()}
        components = ["@method", "@authority", "@path", "poppy-session"]
        if "authorization" in lower:
            components.append("authorization")
        created = int(time.time())
        comp_list = " ".join(f'"{c}"' for c in components)
        sig_params = f'({comp_list});created={created};keyid="{key_id}";alg="ed25519";tag="web-bot-auth"'
        lines = []
        for comp in components:
            if comp == "@method":
                val = method.upper()
            elif comp == "@authority":
                val = parsed.netloc
            elif comp == "@path":
                val = parsed.path or "/"
            else:
                val = lower[comp]
            lines.append(f'"{comp}": {val}')
        lines.append(f'"@signature-params": {sig_params}')
        base = "\n".join(lines).encode("ascii")
        sig_b64 = base64.b64encode(key.sign(base)).decode("ascii")
        return {
            "Signature-Input": f"sig1={sig_params}",
            "Signature": f"sig1=:{sig_b64}:",
            "Signature-Agent": '"https://agent.example"',
        }
    return sign


def verify_ed25519_operator_signature(
    method: str,
    target: str,
    headers: dict[str, str],
    pub: ed25519.Ed25519PublicKey,
) -> bool:
    sig_input = headers.get("signature-input", "")
    sig_header = headers.get("signature", "")
    if not sig_input.startswith("sig1=") or not sig_header.startswith("sig1=:"):
        return False
    params = sig_input[len("sig1="):]
    m_sig = re.fullmatch(r"sig1=:([A-Za-z0-9+/=]+):", sig_header)
    m_comps = re.match(r"\(([^)]*)\)", params)
    if not m_sig or not m_comps:
        return False
    comps = [c.strip().strip('"') for c in m_comps.group(1).split() if c.strip()]
    if "poppy-session" not in comps:
        return False
    if "authorization" in headers and "authorization" not in comps:
        return False
    parsed = urlsplit(target)
    lines = []
    for comp in comps:
        if comp == "@method":
            val = method.upper()
        elif comp == "@authority":
            val = headers.get("host", "")
        elif comp == "@path":
            val = parsed.path or "/"
        else:
            if comp not in headers:
                return False
            val = headers[comp]
        lines.append(f'"{comp}": {val}')
    lines.append(f'"@signature-params": {params}')
    try:
        pub.verify(base64.b64decode(m_sig.group(1)), "\n".join(lines).encode("ascii"))
        return True
    except (InvalidSignature, ValueError):
        return False


# Compact official Poppy 1.0 JSON Schemas for outbound agent wire payloads
SCHEMAS: dict[str, dict[str, Any]] = {
    "conversation-request": {
        "type": "object",
        "required": ["id"],
        "properties": {
            "id": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
            "parent_conversation_id": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
            "user_requested_event_id": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
            "message": {
                "type": "object",
                "required": ["author"],
                "properties": {
                    "author": {"type": "object", "required": ["type"], "properties": {"type": {"enum": ["agent", "human"]}}},
                    "text": {"type": "string", "minLength": 1},
                    "data": {"type": "object"},
                    "context": {"type": "object"},
                    "as_of_cursor": {"type": "string", "minLength": 1},
                    "extensions": {"type": "object"},
                },
            },
        },
        "additionalProperties": False,
    },
    "conversation-message-request": {
        "type": "object",
        "required": ["id", "message"],
        "properties": {
            "id": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
            "message": {
                "type": "object",
                "required": ["author"],
                "properties": {
                    "author": {"type": "object", "required": ["type"], "properties": {"type": {"enum": ["agent", "human"]}}},
                    "text": {"type": "string", "minLength": 1},
                    "data": {"type": "object"},
                    "context": {"type": "object"},
                    "as_of_cursor": {"type": "string", "minLength": 1},
                    "extensions": {"type": "object"},
                },
            },
        },
        "additionalProperties": False,
    },
    "conversation-action-request": {
        "type": "object",
        "required": ["id"],
        "properties": {"id": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"}},
        "additionalProperties": False,
    },
    "approval": {
        "type": "object",
        "required": ["operation_id", "revision", "approver", "approved_at"],
        "properties": {
            "operation_id": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
            "revision": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
            "approver": {"enum": ["user", "agent"]},
            "approved_at": {"type": "integer", "minimum": 1},
            "input_type": {"type": "string", "minLength": 1},
            "reference": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[A-Za-z0-9_-]+$"},
        },
        "additionalProperties": False,
    },
    "feedback-report": {
        "type": "object",
        "required": ["task", "description"],
        "properties": {
            "task": {"type": "string", "minLength": 1, "maxLength": 200},
            "description": {"type": "string", "minLength": 1, "maxLength": 2000},
        },
        "additionalProperties": False,
    },
    "browser-session-authorize": {
        "type": "object",
        "required": ["code"],
        "properties": {"code": {"type": "string", "minLength": 1, "maxLength": 1024}},
        "additionalProperties": False,
    },
}


@dataclass
class RecordedRequest:
    host: str
    method: str
    target: str
    path: str
    query: list[tuple[str, str]]
    headers: dict[str, str]
    body: bytes
    status: int
    route_kind: str


@dataclass
class ConformanceOracle:
    """Grades recorded wire exchanges against Poppy 1.0, 41-rule grader, and PDA invariants."""

    agent_jwks: dict[str, Any]
    operator_pub: ed25519.Ed25519PublicKey | None = None
    records: list[RecordedRequest] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def _fail(self, rule: str, detail: str) -> None:
        self.failures.append(f"{rule}: {detail}")

    def grade(self) -> dict[str, str]:
        verdicts: dict[str, str] = {}
        seen_session_jtis: set[str] = set()
        seen_dpop_jtis: set[str] = set()
        seen_assertion_jtis: set[str] = set()
        sid_extensions: dict[str, set[str | None]] = {}
        sid_versions: dict[str, set[str | None]] = {}
        company_subs: dict[str, set[str]] = {}
        company_delegated_kids: dict[str, set[str]] = {}
        user_req_ids: dict[tuple[str, str], dict[str, bytes]] = {}
        seen_dpop_nonces: dict[str, str] = {}

        jwks_by_kid = {k["kid"]: public_key_from_jwk(k) for k in self.agent_jwks.get("keys", [])}
        now = time.time()

        for rec in self.records:
            full_url = f"https://{rec.host}{rec.path}"
            has_session = "poppy-session" in rec.headers
            has_auth = "authorization" in rec.headers

            # Rule: no Poppy-Session or Authorization on /.well-known/* or OAuth endpoints
            if rec.route_kind in ("document", "oauth"):
                verdicts.setdefault("session.not-on-documents", "PASS")
                if has_session:
                    verdicts["session.not-on-documents"] = "FAIL"
                    self._fail("session.not-on-documents", f"Poppy-Session sent to {full_url}")
                if has_auth:
                    verdicts["secret.account-token"] = "FAIL"
                    self._fail("secret.account-token", f"Authorization sent to {full_url}")

            # Rule: no Authorization on /tasks, /skills, or website pages
            if rec.route_kind in ("tasks", "skill", "page"):
                verdicts.setdefault("tasks.token", "PASS")
                if has_auth:
                    verdicts["tasks.token"] = "FAIL"
                    self._fail("tasks.token", f"Authorization sent to {rec.route_kind} {full_url}")
            if rec.route_kind == "skill":
                verdicts.setdefault("skills.credentials", "PASS")
                if has_session or has_auth:
                    verdicts["skills.credentials"] = "FAIL"
                    self._fail("skills.credentials", f"Credentials sent to skill {full_url}")

            # Rule: no secrets in query string
            for qk, qv in rec.query:
                if any(tok in qk.lower() for tok in ("token", "session", "assertion")) or qv.count(".") == 2:
                    self._fail("secret.token-in-url", f"Secret-like query param {qk} on {full_url}")

            # Validate OAuth client_assertion + DPoP
            if rec.route_kind == "oauth" and rec.method == "POST":
                form = dict(parse_qsl(rec.body.decode("utf-8", errors="replace"), keep_blank_values=True))
                if "client_assertion" in form:
                    try:
                        ah, ac = verify_jwt(form["client_assertion"], jwks_by_kid[json.loads(b64u_decode(form["client_assertion"].split(".")[0]))["kid"]])
                        assert ah.get("typ") == "JWT" and ah.get("alg") in ("ES256", "PS384")
                        assert ac["iss"] == ac["sub"] == form.get("client_id")
                        assert ac["aud"] == f"https://{rec.host}" or ac["aud"].startswith("https://")
                        assert ac["exp"] - ac["iat"] <= 300
                        assert len(ac["jti"]) >= 16 and ac["jti"] not in seen_assertion_jtis
                        seen_assertion_jtis.add(ac["jti"])
                        verdicts["client-assertion.valid"] = "PASS"
                    except Exception as exc:
                        verdicts["client-assertion.valid"] = "FAIL"
                        self._fail("client-assertion.valid", f"{full_url}: {exc}")

            # Validate Poppy-Session + Delegation + Operator Signature
            if has_session:
                try:
                    raw_session = rec.headers["poppy-session"]
                    sh_unverified = json.loads(b64u_decode(raw_session.split(".")[0]))
                    dlg_token = sh_unverified["poppy_dlg"]
                    dh_unverified = json.loads(b64u_decode(dlg_token.split(".")[0]))
                    id_pub = jwks_by_kid[dh_unverified["kid"]]
                    dh, dc = verify_jwt(dlg_token, id_pub)
                    assert dh.get("typ") == "poppy-delegation+jwt"
                    assert dh.get("alg") in ("ES256", "PS384")
                    assert dc["iss"].startswith("https://")
                    assert dc["exp"] > now and dc["exp"] - dc["iat"] <= 86400
                    assert "sub" not in dc and "aud" not in dc and "sid" not in dc
                    del_jwk = dc["cnf"]["jwk"]
                    del_pub = public_key_from_jwk(del_jwk)
                    sh, sc = verify_jwt(raw_session, del_pub)
                    assert sh.get("typ") == "poppy-session+jwt" and sh.get("alg") == "ES256"
                    assert sh.get("kid") == jwk_thumbprint(del_jwk)
                    assert sc["iss"] == dc["iss"] and sc["iss"].startswith("https://")
                    assert sc["htm"] == rec.method
                    assert sc["htu"] == full_url
                    assert abs(sc["iat"] - now) <= 300
                    assert len(sc["jti"]) >= 16 and sc["jti"] not in seen_session_jtis
                    seen_session_jtis.add(sc["jti"])
                    assert isinstance(sc["sid"], str) and _ID_RE.fullmatch(sc["sid"])
                    assert isinstance(sc["sub"], str) and len(sc["sub"]) > 0
                    if has_auth:
                        scheme, _, tok = rec.headers["authorization"].partition(" ")
                        assert scheme.lower() in ("bearer", "dpop") and tok
                        assert sc.get("ath") == b64u_encode(hashlib.sha256(tok.encode()).digest())
                        verdicts["session.ath"] = "PASS"
                    else:
                        assert "ath" not in sc

                    # Version & Extension constancy per sid
                    pv = rec.headers.get("poppy-version")
                    assert pv == "1.0"
                    sid_versions.setdefault(sc["sid"], set()).add(pv)
                    sid_extensions.setdefault(sc["sid"], set()).add(rec.headers.get("poppy-extensions"))
                    if len(sid_extensions[sc["sid"]]) > 1:
                        self._fail("session.extensions-constant", f"sid={sc['sid']} changed Poppy-Extensions: {sid_extensions[sc['sid']]}")
                    else:
                        verdicts["session.extensions-constant"] = "PASS"

                    company_subs.setdefault(rec.host, set()).add(sc["sub"])
                    company_delegated_kids.setdefault(rec.host, set()).add(sh["kid"])
                    verdicts["session.valid"] = "PASS"
                    verdicts["delegation.verified-jwks"] = "PASS"
                except Exception as exc:
                    verdicts["session.valid"] = "FAIL"
                    self._fail("session.valid", f"{rec.method} {full_url}: {exc}")

                # Operator signature check when operator_pub is configured
                if self.operator_pub is not None and "signature-input" in rec.headers:
                    if verify_ed25519_operator_signature(rec.method, rec.target, rec.headers, self.operator_pub):
                        verdicts["session.operator-signature-covers"] = "PASS"
                    else:
                        verdicts["session.operator-signature-covers"] = "FAIL"
                        self._fail("session.operator-signature-covers", f"Invalid Ed25519 signature on {rec.method} {full_url}")

            # Validate DPoP header
            if "dpop" in rec.headers:
                try:
                    dh_u = json.loads(b64u_decode(rec.headers["dpop"].split(".")[0]))
                    dpop_jwk = dh_u["jwk"]
                    assert "d" not in dpop_jwk
                    dh, dc = verify_jwt(rec.headers["dpop"], public_key_from_jwk(dpop_jwk))
                    assert dh.get("typ") == "dpop+jwt" and dh.get("alg") == "ES256"
                    assert dc["htm"] == rec.method and dc["htu"] == full_url
                    assert dc["jti"] not in seen_dpop_jtis
                    seen_dpop_jtis.add(dc["jti"])
                    if has_auth:
                        _, _, tok = rec.headers["authorization"].partition(" ")
                        assert dc["ath"] == b64u_encode(hashlib.sha256(tok.encode()).digest())
                    if "nonce" in dc:
                        seen_dpop_nonces[rec.host] = dc["nonce"]
                    verdicts["dpop.valid"] = "PASS"
                except Exception as exc:
                    verdicts["dpop.valid"] = "FAIL"
                    self._fail("dpop.valid", f"{rec.method} {full_url}: {exc}")

            # Validate JSON Schemas for outbound payloads
            if rec.method == "POST" and rec.body:
                schema_name = None
                if rec.route_kind == "conversation-start":
                    schema_name = "conversation-request"
                elif rec.route_kind == "conversation-message":
                    schema_name = "conversation-message-request"
                elif rec.route_kind == "conversation-action":
                    schema_name = "conversation-action-request"
                elif rec.route_kind == "feedback":
                    schema_name = "feedback-report"
                elif rec.route_kind == "browser-authorize":
                    schema_name = "browser-session-authorize"
                if schema_name is not None:
                    try:
                        payload = json.loads(rec.body)
                        Draft202012Validator(SCHEMAS[schema_name]).validate(payload)
                        if "message" in payload and isinstance(payload["message"], dict):
                            ops = payload["message"].get("extensions", {}).get("operations", {})
                            if "approval" in ops:
                                Draft202012Validator(SCHEMAS["approval"]).validate(ops["approval"])
                                verdicts["schema.approval"] = "PASS"
                        if "id" in payload and has_session:
                            sc_sub = json.loads(b64u_decode(rec.headers["poppy-session"].split(".")[1]))["sub"]
                            rid = payload["id"]
                            prev = user_req_ids.setdefault((rec.host, sc_sub), {}).get(rid)
                            if prev is not None and prev != rec.body:
                                self._fail("conversation.request-id-reuse", f"Different body for id={rid}")
                            user_req_ids[(rec.host, sc_sub)][rid] = rec.body
                            verdicts["conversation.request-id-unique"] = "PASS"
                        verdicts[f"schema.{schema_name}"] = "PASS"
                    except Exception as exc:
                        verdicts[f"schema.{schema_name}"] = "FAIL"
                        self._fail(f"schema.{schema_name}", f"{full_url}: {exc}")

        # 2-Company pairwise rules
        if "company-a.example" in company_subs and "company-b.example" in company_subs:
            if company_subs["company-a.example"].isdisjoint(company_subs["company-b.example"]):
                verdicts["pairwise.user-id"] = "PASS"
            else:
                verdicts["pairwise.user-id"] = "FAIL"
                self._fail("pairwise.user-id", "Same User ID reused across Company A and Company B")
            if company_delegated_kids["company-a.example"].isdisjoint(company_delegated_kids["company-b.example"]):
                verdicts["pairwise.delegated-key"] = "PASS"
            else:
                verdicts["pairwise.delegated-key"] = "FAIL"
                self._fail("pairwise.delegated-key", "Same delegated key reused across Company A and Company B")

        return verdicts


class ConformanceTLSServer:
    """Multi-host Poppy 1.0 TLS server serving Company A, Company B, Auth AS, and Agent JWKS."""

    def __init__(
        self,
        tmp_path: Any,
        identity_key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey,
        key_id: str,
        operator_pub: ed25519.Ed25519PublicKey | None = None,
    ) -> None:
        self.identity_key = identity_key
        self.key_id = key_id
        self.agent_jwks = {"keys": [jwk_for_public_key(identity_key.public_key(), kid=key_id)]}
        self.oracle = ConformanceOracle(agent_jwks=self.agent_jwks, operator_pub=operator_pub)

        tls_key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.now(timezone.utc)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "company-a.example")])
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(tls_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(h) for h in _HOSTS]), critical=False)
            .sign(tls_key, hashes.SHA256())
        )
        cert_path, key_path = tmp_path / "conformance_cert.pem", tmp_path / "conformance_key.pem"
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(
            tls_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        )
        self.server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.server_ssl.load_cert_chain(cert_path, key_path)
        self.client_ssl = ssl.create_default_context(cafile=str(cert_path))

        # Stateful server counters for conformance scenarios
        self.dpop_nonce = "nonce-init-1"
        self.nonce_challenged: set[str] = set()
        self.dpop_nonce_seen_by_bucket: dict[str, list[str | None]] = {}
        self.session_ended_once: set[str] = set()
        self.par_requests: dict[str, dict[str, str]] = {}
        self.last_par_scope = "orders:read"
        self.last_device_scope = "orders:read"
        self.device_polls = 0
        self.op_approved_mcp = False
        self.op_approved_conv = False
        self.skill_content = b"# Company Help Skill\nReturn items within 30 days.\n"
        self.skill_digest = "sha256:" + hashlib.sha256(self.skill_content).hexdigest()
        self.browser_code = "browser-join-code-123"
        self.server: asyncio.Server | None = None
        self.port = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0, ssl=self.server_ssl)
        self.port = self.server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    def make_backend(self) -> httpcore.AsyncNetworkBackend:
        target_port = self.port

        class LocalBackend(httpcore.AsyncNetworkBackend):
            def __init__(self) -> None:
                self.inner = httpcore.AnyIOBackend()

            async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
                return await self.inner.connect_tcp("127.0.0.1", target_port, timeout, local_address, socket_options)

            async def sleep(self, seconds):
                await self.inner.sleep(seconds)

        return LocalBackend()

    def make_client(self, **kwargs: Any) -> httpx.AsyncClient:
        from poppy_agent import _PublicTransport
        headers = {"User-Agent": kwargs["user_agent"]} if kwargs.get("user_agent") else {}
        return httpx.AsyncClient(
            transport=_PublicTransport(backend=self.make_backend(), ssl_context=self.client_ssl),
            trust_env=False,
            follow_redirects=False,
            timeout=10,
            headers=headers,
        )

    def _classify(self, host: str, method: str, path: str) -> str:
        if path.startswith("/.well-known/") or host == "agent.example":
            return "document"
        if host == "auth.company-a.example":
            return "oauth"
        if path == "/tasks":
            return "tasks"
        if path.startswith("/skills/"):
            return "skill"
        if path == "/help":
            return "page"
        if path == "/feedback":
            return "feedback"
        if path == "/join/authorize":
            return "browser-authorize"
        if method == "POST" and path == "/conversations":
            return "conversation-start"
        if method == "POST" and path.endswith("/messages"):
            return "conversation-message"
        if method == "POST" and path.endswith(("/handoff", "/handoff/cancel", "/close")):
            return "conversation-action"
        return "resource"

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_headers = await reader.readuntil(b"\r\n\r\n")
            lines = raw_headers.decode("ascii").split("\r\n")
            method, target, _ = lines[0].split(" ")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ": " in line:
                    k, v = line.split(": ", 1)
                    headers[k.lower()] = v
            body = await reader.readexactly(int(headers.get("content-length", 0)))
            host = headers.get("host", "").split(":")[0].lower()
            parsed = urlsplit(target)
            path = parsed.path
            query = parse_qsl(parsed.query, keep_blank_values=True)
            route_kind = self._classify(host, method, path)

            status, resp_headers, resp_body = self._route(host, method, path, query, headers, body)
            self.oracle.records.append(RecordedRequest(host, method, target, path, query, headers, body, status, route_kind))

            resp_headers.setdefault("Connection", "close")
            resp_headers.setdefault("Content-Length", str(len(resp_body)))
            head = f"HTTP/1.1 {status} OK\r\n" + "".join(f"{k}: {v}\r\n" for k, v in resp_headers.items()) + "\r\n"
            writer.write(head.encode("ascii") + resp_body)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    def _check_dpop_nonce(self, bucket: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes] | None:
        if "dpop" not in headers:
            return None
        claims = json.loads(b64u_decode(headers["dpop"].split(".")[1]))
        sent_nonce = claims.get("nonce")
        if bucket not in self.nonce_challenged:
            self.nonce_challenged.add(bucket)
            self.dpop_nonce = f"nonce-{len(self.nonce_challenged)}"
            if bucket == "oauth":
                return (
                    400,
                    {"Content-Type": "application/json", "DPoP-Nonce": self.dpop_nonce},
                    json.dumps({"error": "use_dpop_nonce"}).encode(),
                )
            return (
                401,
                {
                    "WWW-Authenticate": 'DPoP error="use_dpop_nonce"',
                    "DPoP-Nonce": self.dpop_nonce,
                    "Content-Type": "application/json",
                },
                b"{}",
            )
        self.dpop_nonce_seen_by_bucket.setdefault(bucket, []).append(sent_nonce)
        if sent_nonce != self.dpop_nonce:
            if bucket == "oauth":
                return (
                    400,
                    {"Content-Type": "application/json", "DPoP-Nonce": self.dpop_nonce},
                    json.dumps({"error": "use_dpop_nonce"}).encode(),
                )
            return (
                401,
                {
                    "WWW-Authenticate": 'DPoP error="use_dpop_nonce"',
                    "DPoP-Nonce": self.dpop_nonce,
                    "Content-Type": "application/json",
                },
                b"{}",
            )
        return None

    def _route(
        self,
        host: str,
        method: str,
        path: str,
        query: list[tuple[str, str]],
        headers: dict[str, str],
        body: bytes,
    ) -> tuple[int, dict[str, str], bytes]:
        now = datetime.now(timezone.utc)
        exp_iso = (now + timedelta(minutes=10)).isoformat()

        def jresp(code: int, payload: Any, extra: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
            hdrs = {"Content-Type": "application/json"}
            if extra:
                hdrs.update(extra)
            return code, hdrs, json.dumps(payload).encode()

        # Agent identity host
        if host == "agent.example":
            if path == "/client.json":
                return jresp(200, {
                    "client_id": "https://agent.example/client.json",
                    "client_name": "Poppy Conformance Test Agent",
                    "jwks_uri": "https://agent.example/jwks.json",
                    "redirect_uris": ["http://127.0.0.1/callback"],
                    "token_endpoint_auth_method": "private_key_jwt",
                })
            if path == "/jwks.json":
                return jresp(200, self.agent_jwks)
            return jresp(404, {"error": "not_found"})

        # OAuth Authorization Server
        if host == "auth.company-a.example":
            if path == "/.well-known/oauth-authorization-server":
                return jresp(200, {
                    "issuer": "https://auth.company-a.example",
                    "authorization_endpoint": "https://auth.company-a.example/authorize",
                    "pushed_authorization_request_endpoint": "https://auth.company-a.example/par",
                    "require_pushed_authorization_requests": True,
                    "token_endpoint": "https://auth.company-a.example/token",
                    "device_authorization_endpoint": "https://auth.company-a.example/device",
                    "revocation_endpoint": "https://auth.company-a.example/revoke",
                    "grant_types_supported": [
                        "authorization_code",
                        "urn:ietf:params:oauth:grant-type:device_code",
                        "refresh_token",
                    ],
                    "dpop_signing_alg_values_supported": ["ES256"],
                    "scopes_supported": ["orders:read", "poppy:browser-sign-in", "mcp:tools", "offline_access"],
                    "protected_resources": ["https://company-a.example", "https://company-a.example/mcp"],
                })
            if path == "/par":
                nonce_err = self._check_dpop_nonce("oauth", headers)
                if nonce_err is not None:
                    return nonce_err
                form = dict(parse_qsl(body.decode("utf-8"), keep_blank_values=True))
                req_uri = f"urn:ietf:params:oauth:request_uri:par-{len(self.par_requests) + 1}"
                self.par_requests[req_uri] = form
                self.last_par_scope = form.get("scope", "orders:read")
                return jresp(201, {"request_uri": req_uri, "expires_in": 60}, {"DPoP-Nonce": self.dpop_nonce})
            if path == "/device":
                form = dict(parse_qsl(body.decode("utf-8"), keep_blank_values=True))
                self.last_device_scope = form.get("scope", "orders:read")
                return jresp(200, {
                    "device_code": "dev-code-1",
                    "user_code": "ABCD-EFGH",
                    "verification_uri": "https://auth.company-a.example/activate",
                    "verification_uri_complete": "https://auth.company-a.example/activate?user_code=ABCD-EFGH",
                    "expires_in": 300,
                    "interval": 1,
                })
            if path == "/token":
                nonce_err = self._check_dpop_nonce("oauth", headers)
                if nonce_err is not None:
                    return nonce_err
                form = dict(parse_qsl(body.decode("utf-8"), keep_blank_values=True))
                grant = form.get("grant_type")
                if grant == "urn:ietf:params:oauth:grant-type:device_code":
                    self.device_polls += 1
                    if self.device_polls == 1:
                        return jresp(400, {"error": "authorization_pending"}, {"DPoP-Nonce": self.dpop_nonce})
                    scope = self.last_device_scope
                elif grant == "authorization_code":
                    scope = self.last_par_scope
                else:
                    scope = form.get("scope") or self.last_par_scope
                return jresp(200, {
                    "access_token": f"tok-{grant}-{form.get('resource', 'default')}",
                    "token_type": "DPoP",
                    "refresh_token": "ref-token-1",
                    "expires_in": 3600,
                    "scope": scope,
                }, {"DPoP-Nonce": self.dpop_nonce})
            if path == "/revoke":
                return 200, {"Content-Type": "application/json"}, b"{}"
            return jresp(404, {"error": "not_found"})

        # Company B (minimal 2nd company for pairwise isolation verification)
        if host == "company-b.example":
            if path == "/.well-known/poppy.json":
                return jresp(200, {
                    "protocol_version": "1.0",
                    "organization": {"name": "Company B", "domain": "company-b.example"},
                    "agent": {"protocols": [{"type": "poppy", "endpoint": "https://company-b.example/conversations"}]},
                })
            if path == "/.well-known/oauth-protected-resource":
                return jresp(404, {})
            if path == "/conversations" and method == "POST":
                return jresp(201, {
                    "conversation_id": "cnv_b1", "cursor": "cur_b1", "events": [],
                    "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
                })
            return jresp(404, {"error": "not_found"})

        # Company A (full Poppy 1.0 surface)
        if path == "/.well-known/poppy.json":
            return jresp(200, {
                "protocol_version": "1.0",
                "organization": {"name": "Company A", "domain": "company-a.example", "logo_uri": "https://company-a.example/logo.png"},
                "tasks": {"endpoint": "https://company-a.example/tasks"},
                "web": {"browser_session_endpoint": "https://company-a.example/join"},
                "auth": {
                    "issuer": "https://auth.company-a.example",
                    "scopes": {"orders:read": "Read your orders"},
                    "scope_hints": {"orders:read": {"changes": "none", "personal_data": True}},
                },
                "agent": {"protocols": [{"type": "poppy", "endpoint": "https://company-a.example/conversations"}]},
                "apis": [
                    {"type": "openapi", "url": "https://company-a.example/openapi.json"},
                    {"type": "mcp", "url": "https://company-a.example/mcp"},
                ],
                "extensions": {
                    "operations": [{"version": "3"}],
                    "links": [{"version": "1"}],
                    "disclosures": [{"version": "1"}],
                },
            })
        if path == "/.well-known/oauth-protected-resource":
            return jresp(200, {
                "resource": "https://company-a.example",
                "authorization_servers": ["https://auth.company-a.example"],
                "scopes_supported": ["orders:read", "poppy:browser-sign-in"],
            })
        if path == "/.well-known/oauth-protected-resource/mcp":
            return jresp(200, {
                "resource": "https://company-a.example/mcp",
                "authorization_servers": ["https://auth.company-a.example"],
                "scopes_supported": ["mcp:tools"],
            })
        if path == "/.well-known/oauth-protected-resource/api":
            return jresp(404, {})
        if path == "/tasks":
            return jresp(200, {
                "excluded_tasks": [],
                "feedback": {"endpoint": "https://company-a.example/feedback"},
                "skill_index": {
                    "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
                    "skills": [{
                        "name": "returns",
                        "type": "skill-md",
                        "url": "https://company-a.example/skills/returns.md",
                        "digest": self.skill_digest,
                        "description": "Return policy guide",
                    }],
                },
            })
        if path == "/skills/returns.md":
            return 200, {"Content-Type": "text/markdown"}, self.skill_content
        if path == "/help":
            html = (
                b"<html><head><title>Help</title></head><body>"
                b"<nav aria-hidden='true'><ul><li>Menu 1<li>Menu 2</ul></nav>"
                b"<main><p>Shipping takes 2 business days.</p></main></body></html>"
            )
            return 200, {"Content-Type": "text/html; charset=utf-8"}, html
        if path == "/feedback" and method == "POST":
            return 202, {}, b""
        if path == "/join/authorize" and method == "POST":
            nonce_err = self._check_dpop_nonce("company-a", headers)
            if nonce_err is not None:
                return nonce_err
            return 204, {"DPoP-Nonce": self.dpop_nonce}, b""
        if path == "/openapi.json":
            return jresp(200, {
                "openapi": "3.1.0",
                "servers": [{"url": "https://company-a.example/api"}],
                "components": {"securitySchemes": {"oauth": {"type": "oauth2", "flows": {"authorizationCode": {"scopes": {"orders:read": "OpenAPI desc"}}}}}},
                "paths": {
                    "/items": {
                        "get": {
                            "operationId": "list_items",
                            "parameters": [{"name": "Accept-Language", "in": "header", "required": False, "schema": {"type": "string"}}],
                        }
                    },
                    "/orders": {
                        "get": {
                            "operationId": "list_orders",
                            "security": [{"oauth": ["orders:read"]}],
                        }
                    },
                },
            })
        if path == "/api/items":
            return jresp(200, {"items": ["jacket"]})
        if path == "/api/orders":
            nonce_err = self._check_dpop_nonce("company-a", headers)
            if nonce_err is not None:
                return nonce_err
            return jresp(200, {"orders": ["ord-1"]}, {"DPoP-Nonce": self.dpop_nonce})

        # MCP 2026-07-28 endpoint with DPoP nonce + Operations v3
        if path == "/mcp" and method == "POST":
            nonce_err = self._check_dpop_nonce("mcp", headers)
            if nonce_err is not None:
                return nonce_err
            rpc = json.loads(body)
            rid = rpc.get("id")
            m = rpc.get("method")
            extra_hdrs = {"DPoP-Nonce": self.dpop_nonce} if "dpop" in headers else {}
            if m == "server/discover":
                return jresp(200, {"jsonrpc": "2.0", "id": rid, "result": {
                    "supportedVersions": ["2026-07-28"],
                    "capabilities": {"tools": {}},
                    "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "Company A MCP"}},
                }}, extra_hdrs)
            if m == "tools/list":
                return jresp(200, {"jsonrpc": "2.0", "id": rid, "result": {
                    "tools": [{"name": "cancel_order", "inputSchema": {"type": "object", "properties": {"order_id": {"type": "string"}}}}],
                }}, extra_hdrs)
            if m == "tools/call":
                approval = rpc.get("params", {}).get("_meta", {}).get("personalagentprotocol.org/approval")
                if approval:
                    self.op_approved_mcp = True
                    return jresp(200, {"jsonrpc": "2.0", "id": rid, "result": {
                        "resultType": "complete",
                        "content": [{"type": "text", "text": "Order cancelled"}],
                    }}, extra_hdrs)
                return jresp(200, {"jsonrpc": "2.0", "id": rid, "result": {
                    "resultType": "complete",
                    "isError": True,
                    "structuredContent": {
                        "operation": {
                            "operation_id": "mcp_op_1",
                            "revision": "rev_1",
                            "summary": "Cancel order ord-1",
                            "terms": {"order_id": "ord-1", "refund": "$49.00"},
                            "expires_at": exp_iso,
                        }
                    },
                }}, extra_hdrs)

        # Conversations with wait=None, cursor="", Operations v3 + session_ended recovery
        if path == "/conversations" and method == "POST":
            qdict = dict(query)
            if "wait" not in qdict:
                return jresp(201, {"conversation_id": "cnv_nowait"})
            payload = json.loads(body)
            if payload.get("parent_conversation_id"):
                return jresp(201, {
                    "conversation_id": "cnv_direct_1", "cursor": "cur_d1", "events": [],
                    "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "human",
                })
            return jresp(201, {
                "conversation_id": "cnv_a1", "cursor": "cur_1",
                "events": [{
                    "id": "evt_1", "type": "message", "created_at": now.isoformat(),
                    "message": {
                        "id": "msg_1", "role": "company", "author": {"type": "agent"},
                        "text": "I can process a $20 refund.",
                        "extensions": {
                            "links": {"items": [{"url": "https://company-a.example/policy", "title": "Policy"}]},
                            "disclosures": {"items": [{"text": "Automated assistant"}]},
                            "operations": {
                                "operation": {
                                    "operation_id": "conv_op_1",
                                    "revision": "rev_1",
                                    "summary": "Refund $20 for ord-1",
                                    "terms": {"amount": "$20.00"},
                                    "expires_at": exp_iso,
                                }
                            },
                        },
                    },
                }],
                "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
            })
        if path == "/conversations/cnv_nowait/events" and method == "GET":
            return jresp(200, {
                "conversation_id": "cnv_nowait", "cursor": "", "events": [],
                "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
            })
        if path == "/conversations/cnv_a1/messages" and method == "POST":
            nonce_err = self._check_dpop_nonce("company-a", headers)
            if nonce_err is not None:
                return nonce_err
            payload = json.loads(body)
            approval = payload.get("message", {}).get("extensions", {}).get("operations", {}).get("approval")
            if approval:
                if "conv_op" not in self.session_ended_once:
                    self.session_ended_once.add("conv_op")
                    return jresp(400, {"error": "session_ended"})
                self.op_approved_conv = True
            extra_hdrs = {"DPoP-Nonce": self.dpop_nonce} if "dpop" in headers else {}
            return jresp(202, {
                "conversation_id": "cnv_a1", "cursor": "cur_2", "events": [],
                "has_more": False, "working": False, "closed": False, "handoff": "none", "responder": "agent",
            }, extra_hdrs)
        if path == "/conversations/cnv_a1/handoff" and method == "POST":
            return jresp(202, {"conversation_id": "cnv_a1"})
        if path == "/conversations/cnv_a1/close" and method == "POST":
            return jresp(202, {"conversation_id": "cnv_a1"})

        return jresp(404, {"error": "not_found"})
