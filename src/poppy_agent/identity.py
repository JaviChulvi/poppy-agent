"""Optional hosted public identity with locally owned P-256 keys."""
from __future__ import annotations

import asyncio
import errno
import hashlib
import ipaddress
import json
import os
import re
import secrets
import stat
import tempfile
import threading
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from urllib.parse import parse_qsl, urlsplit

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from . import (
    DiscoveryError,
    PoppyError,
    _assert_identity_encoding,
    _assert_safe_url,
    _is_https_url,
    _parse_json_object,
    _read_identity_body,
    _safe_client,
)
from .conversation import Signer, _b64, _is_p256_key, _p256_jwk, _sign_p256

__all__ = [
    "HostedIdentityClient",
    "IdentityError",
    "IdentityStatus",
    "StaticIdentityFiles",
    "create_static_identity",
    "read_private_key_bytes",
]

_MAX_RESPONSE_BYTES = 1024 * 1024
_MAX_PRIVATE_KEY_BYTES = 65536
_POST_TIMEOUT = 15.0
_KEY_ID_RE = re.compile(r"^[\x21-\x7e]{1,256}$")
_RESERVED_REDIRECT_PARAMS = frozenset({"state", "iss", "code", "error"})


class _StaticIdentityFilesRequired(TypedDict):
    client_id: str
    jwks_uri: str
    key_id: str
    algorithm: Literal["ES256", "PS384"]
    key_path: str
    client_metadata_path: str
    jwks_path: str


class StaticIdentityFiles(_StaticIdentityFilesRequired, total=False):
    cleanup_warnings: list[str]


class _IdentityStatusRequired(TypedDict):
    provider: str | None
    identity_id: str | None
    client_id: str | None
    jwks_uri: str | None
    ask_url: str | None
    user_id: str | None
    status: str | None


class IdentityStatus(_IdentityStatusRequired, total=False):
    pending: str | None


def _pem(key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey) -> str:
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode('ascii')


def _public_jwk_for_key(key: Any) -> tuple[dict[str, str], Literal["ES256", "PS384"]]:
    """Return the canonical RFC 7638 public JWK members and Poppy JWS alg for a P-256 or RSA private key."""
    if _is_p256_key(key):
        return _p256_jwk(key), "ES256"
    if isinstance(key, rsa.RSAPrivateKey):
        if key.key_size < 2048:
            raise ValueError("RSA identity key must be at least 2048 bits")
        nums = key.public_key().public_numbers()
        e_bytes = nums.e.to_bytes((nums.e.bit_length() + 7) // 8 or 1, "big")
        n_bytes = nums.n.to_bytes((nums.n.bit_length() + 7) // 8 or 1, "big")
        return {"e": _b64(e_bytes), "kty": "RSA", "n": _b64(n_bytes)}, "PS384"
    raise ValueError("Identity key must be P-256 or RSA (>= 2048 bits)")


def _jwk_thumbprint(jwk: dict[str, str]) -> str:
    canonical = json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode("ascii")
    return _b64(hashlib.sha256(canonical).digest())


def _validate_identity_url(value: Any, *, label: str) -> tuple[str, str]:
    """Validate an HTTPS Poppy identity metadata URL without query, fragment, backslashes, or dot segments."""
    if (
        not isinstance(value, str)
        or not value
        or not value.isascii()
        or "?" in value
        or "#" in value
        or "\\" in value
        or any(ord(c) < 0x21 or ord(c) >= 0x7f for c in value)
        or not _is_https_url(value, allow_query=False)
    ):
        raise ValueError(f"{label} must be an HTTPS URL without query, fragment, or backslashes")
    parts = urlsplit(value)
    try:
        _ = parts.port
    except ValueError:
        raise ValueError(f"{label} has an invalid port") from None
    if not parts.hostname:
        raise ValueError(f"{label} must include a hostname")
    if any(seg in (".", "..") for seg in parts.path.split("/")):
        raise ValueError(f"{label} must not contain dot path segments")
    return value, parts.hostname.lower()


def _normalized_https_destination(url: str) -> tuple[str, str, int, str]:
    normalized = httpx.URL(url)
    host = normalized.host.lower().rstrip(".")
    port = normalized.port if normalized.port is not None else 443
    return (normalized.scheme.lower(), host, port, normalized.path or "/")


def _validate_identity_urls(client_id: Any, jwks_uri: Any) -> tuple[str, str, str]:
    """Validate client_id and jwks_uri per Poppy 1.0 §4.1 (HTTPS, same host, distinct destinations)."""
    cid, client_host = _validate_identity_url(client_id, label="client_id")
    juri, jwks_host = _validate_identity_url(jwks_uri, label="jwks_uri")
    if jwks_host != client_host:
        raise ValueError("jwks_uri must use the same domain as client_id (Poppy 1.0 §4.1)")
    if _normalized_https_destination(juri) == _normalized_https_destination(cid):
        raise ValueError("jwks_uri must differ from client_id")
    return cid, juri, client_host


def _validate_redirect_uri(uri: Any, client_host: str) -> str:
    if (
        not isinstance(uri, str)
        or not uri
        or not uri.isascii()
        or "#" in uri
        or "\\" in uri
        or any(ord(c) < 0x21 or ord(c) >= 0x7f for c in uri)
    ):
        raise ValueError("Invalid redirect URI")
    try:
        parts = urlsplit(uri)
        _ = parts.port
        loopback = False
        if parts.hostname:
            try:
                loopback = ipaddress.ip_address(parts.hostname).is_loopback
            except ValueError:
                pass
        if (
            not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.fragment
            or not (parts.scheme == "https" or (parts.scheme == "http" and loopback))
        ):
            raise ValueError
        if parts.scheme == "https" and parts.hostname.lower() != client_host.lower():
            raise ValueError("HTTPS redirect URI host must match client_id host")
        pairs = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=100)
        if any(key in _RESERVED_REDIRECT_PARAMS for key, _ in pairs):
            raise ValueError("Redirect URI must not include reserved OAuth parameters")
    except ValueError as exc:
        raise ValueError(str(exc) or "Invalid redirect URI") from None
    return uri


def _open_or_create_dir_fd(path: Path, *, mode: int = 0o700, allow_create: bool = True) -> tuple[int, bool]:
    """Walk and open (optionally creating) *path* strictly via directory descriptors with O_NOFOLLOW.

    Rejects '..' traversal segments and symlinks (except root-owned top-level /tmp or /var
    OS aliases such as on macOS), translates only ELOOP/ENOTDIR when creating, and returns
    ``(dir_fd, created_final)``.
    """
    if ".." in path.parts:
        raise ValueError(f"Directory path must not contain '..': {path}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow_flags = dir_flags | os.O_NOFOLLOW
    if path.is_absolute():
        cur_fd = os.open(path.anchor, dir_flags)
        components = [p for p in path.parts[1:] if p and p != "."]
        at_root = True
    else:
        cur_fd = os.open(".", dir_flags)
        components = [p for p in path.parts if p and p != "."]
        at_root = False
    created_final = False
    try:
        for idx, part in enumerate(components):
            is_last = idx == len(components) - 1
            created_this = False
            try:
                next_fd = os.open(part, nofollow_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not allow_create:
                    raise
                try:
                    os.mkdir(part, mode, dir_fd=cur_fd)
                    created_this = True
                except FileExistsError:
                    created_this = False
                next_fd = os.open(part, nofollow_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
                    raise
                # Allow only root-owned top-level OS aliases (/tmp, /var on macOS).
                if at_root and part in ("tmp", "var") and exc.errno == errno.ELOOP:
                    link_info = os.lstat(part, dir_fd=cur_fd)
                    if stat.S_ISLNK(link_info.st_mode) and link_info.st_uid == 0:
                        next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                    elif allow_create:
                        raise ValueError(f"Path must not traverse symlink: {part}") from exc
                    else:
                        raise
                elif allow_create:
                    raise ValueError(f"Path must not traverse symlink or non-directory: {part}") from exc
                else:
                    raise
            os.close(cur_fd)
            cur_fd = next_fd
            at_root = False
            if is_last:
                created_final = created_this
        return cur_fd, created_final
    except BaseException:
        os.close(cur_fd)
        raise


def _dir_is_same_or_descendant(candidate_fd: int, ancestor_fd: int) -> bool:
    """Check whether candidate_fd is equal to or inside ancestor_fd using (st_dev, st_ino)."""
    ancestor_info = os.fstat(ancestor_fd)
    ancestor_id = (ancestor_info.st_dev, ancestor_info.st_ino)
    cur_fd = os.dup(candidate_fd)
    try:
        visited: set[tuple[int, int]] = set()
        while True:
            cur_info = os.fstat(cur_fd)
            cur_id = (cur_info.st_dev, cur_info.st_ino)
            if cur_id == ancestor_id:
                return True
            if cur_id in visited:
                return False
            visited.add(cur_id)
            parent_fd = os.open("..", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW, dir_fd=cur_fd)
            parent_info = os.fstat(parent_fd)
            parent_id = (parent_info.st_dev, parent_info.st_ino)
            os.close(cur_fd)
            cur_fd = parent_fd
            if parent_id == cur_id:
                return False
    finally:
        os.close(cur_fd)


def read_private_key_bytes(path_value: str | os.PathLike[str]) -> bytes:
    """Read a private PEM key safely via descriptor-walked O_NOFOLLOW/O_NONBLOCK with owner-only checks."""
    key_path = Path(path_value).expanduser()
    if ".." in key_path.parts or not key_path.name or key_path.name in (".", ".."):
        raise ValueError("Private key path is invalid")
    dir_fd, _ = _open_or_create_dir_fd(key_path.parent, allow_create=False)
    try:
        parent_info = os.fstat(dir_fd)
        if not stat.S_ISDIR(parent_info.st_mode) or parent_info.st_uid != os.getuid() or parent_info.st_mode & 0o077:
            raise ValueError("Private key directory is not private")
        key_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(key_path.name, key_flags, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_size > _MAX_PRIVATE_KEY_BYTES
        ):
            raise ValueError("Private key file is not private")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(_MAX_PRIVATE_KEY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > _MAX_PRIVATE_KEY_BYTES:
        raise ValueError("Private key file is too large")
    return data


def _stage_file_in_dir(dir_fd: int, prefix: str, payload: bytes, *, mode: int) -> str:
    """Create, explicitly chmod, write, and fsync a staged temp file relative to dir_fd."""
    tmp_name = f"{prefix}{secrets.token_hex(12)}.tmp"
    fd = os.open(tmp_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
    try:
        os.fchmod(fd, mode)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != mode:
            raise ValueError(f"Failed to enforce mode {oct(mode)} on staged file")
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if fd >= 0:
            os.close(fd)
        with suppress(OSError):
            os.unlink(tmp_name, dir_fd=dir_fd)
        raise
    return tmp_name


def _install_staged_files(
    staged: list[tuple[int, Path, str, str]],
    *,
    sync_fds: tuple[int, ...],
    force: bool,
) -> list[str]:
    """Install staged files via dir_fd with best-effort rollback on failure; return any post-install cleanup warnings."""
    backups: dict[tuple[int, str], tuple[Path, str]] = {}
    installed: list[tuple[int, Path, str]] = []
    remaining_staged = list(staged)
    try:
        if force:
            for dir_fd, base_dir, _tmp_name, target_name in staged:
                bak_name = f".poppy-bak-{secrets.token_hex(8)}.tmp"
                try:
                    os.link(target_name, bak_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                backups[(dir_fd, target_name)] = (base_dir, bak_name)
                if not stat.S_ISREG(os.lstat(bak_name, dir_fd=dir_fd).st_mode):
                    raise ValueError(f"Refusing to overwrite non-regular file: {target_name}")
            for entry in staged:
                dir_fd, base_dir, tmp_name, target_name = entry
                os.replace(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                remaining_staged.remove(entry)
                installed.append((dir_fd, base_dir, target_name))
        else:
            for dir_fd, base_dir, tmp_name, target_name in staged:
                os.link(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
                installed.append((dir_fd, base_dir, target_name))
        for sync_fd in sync_fds:
            os.fsync(sync_fd)
    except BaseException as exc:
        rollback_errors: list[str] = []
        preserved_backups: list[str] = []
        for inst_fd, inst_dir, inst_name in reversed(installed):
            restore_entry = backups.pop((inst_fd, inst_name), None)
            try:
                if restore_entry is not None:
                    os.replace(restore_entry[1], inst_name, src_dir_fd=inst_fd, dst_dir_fd=inst_fd)
                else:
                    os.unlink(inst_name, dir_fd=inst_fd)
            except OSError as rb_exc:
                rollback_errors.append(f"restore {inst_dir / inst_name}: {rb_exc}")
                if restore_entry is not None:
                    preserved_backups.append(str(restore_entry[0] / restore_entry[1]))
        for (bak_fd, _), (_bak_dir, bak_name) in backups.items():
            with suppress(OSError):
                os.unlink(bak_name, dir_fd=bak_fd)
        for st_fd, _st_dir, tmp_name, _target in remaining_staged:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=st_fd)
        for sync_fd in sync_fds:
            try:
                os.fsync(sync_fd)
            except OSError as sync_exc:
                rollback_errors.append(f"fsync: {sync_exc}")
        if rollback_errors:
            extra = f"; preserved backups: {', '.join(preserved_backups)}" if preserved_backups else ""
            raise OSError(f"Installation failed ({exc}); rollback errors: {'; '.join(rollback_errors)}{extra}") from exc
        raise

    # Installation succeeded; remove temporary/backup links and report any leftover paths without rolling back.
    cleanup_warnings: list[str] = []
    if force:
        for (bak_fd, _), (bak_dir, bak_name) in backups.items():
            try:
                os.unlink(bak_name, dir_fd=bak_fd)
            except OSError as exc:
                cleanup_warnings.append(f"Failed to remove backup {bak_dir / bak_name}: {exc}")
    else:
        for st_fd, st_dir, tmp_name, _target in remaining_staged:
            try:
                os.unlink(tmp_name, dir_fd=st_fd)
            except OSError as exc:
                cleanup_warnings.append(f"Failed to remove temporary file {st_dir / tmp_name}: {exc}")
    for sync_fd in sync_fds:
        with suppress(OSError):
            os.fsync(sync_fd)
    return cleanup_warnings


def create_static_identity(
    client_id: str,
    *,
    key_path: str | os.PathLike[str],
    public_dir: str | os.PathLike[str],
    jwks_uri: str | None = None,
    client_name: str = "Poppy Agent",
    key_id: str | None = None,
    algorithm: Literal["ES256", "PS384"] = "ES256",
    redirect_uris: Sequence[str] = ("http://127.0.0.1/callback",),
    private_dirs: Sequence[str | os.PathLike[str]] = (),
    force: bool = False,
) -> StaticIdentityFiles:
    """Generate a local private signing key (mode 0600) and public client.json / jwks.json files.

    Never writes the private key inside ``public_dir`` (and also rejects any directory listed in
    ``private_dirs`` falling inside ``public_dir``), requires the private key's parent directory
    to be owned by the current user with no group or other permissions, serializes installation
    with directory-descriptor locks, and performs staged installation with best-effort rollback.
    """
    import fcntl

    resolved_jwks_uri = jwks_uri
    if resolved_jwks_uri is None:
        if isinstance(client_id, str) and client_id.endswith("/client.json"):
            resolved_jwks_uri = client_id[: -len("client.json")] + "jwks.json"
        else:
            raise ValueError("jwks_uri is required when client_id does not end with /client.json")
    validated_client_id, validated_jwks_uri, client_host = _validate_identity_urls(client_id, resolved_jwks_uri)
    if not isinstance(client_name, str):
        raise ValueError("client_name must be a non-empty printable string (<= 200 chars)")
    cleaned_name = client_name.strip()
    if not cleaned_name or len(cleaned_name) > 200 or not cleaned_name.isprintable():
        raise ValueError("client_name must be a non-empty printable string (<= 200 chars)")
    if algorithm not in ("ES256", "PS384"):
        raise ValueError("algorithm must be 'ES256' or 'PS384'")
    if key_id is not None and (not isinstance(key_id, str) or not _KEY_ID_RE.fullmatch(key_id)):
        raise ValueError("key_id must be 1..256 printable ASCII characters without whitespace")
    if isinstance(redirect_uris, (str, bytes)):
        raise ValueError("redirect_uris must be a sequence of URI strings")
    if isinstance(private_dirs, (str, bytes, os.PathLike)):
        raise ValueError("private_dirs must be a sequence of directory paths")
    validated_redirects = [_validate_redirect_uri(uri, client_host) for uri in redirect_uris]

    raw_key_str = os.fspath(key_path)
    if not raw_key_str:
        raise ValueError("Private key path is invalid")
    raw_key_path = Path(raw_key_str).expanduser()
    if ".." in raw_key_path.parts or not raw_key_path.name or raw_key_path.name in (".", ".."):
        raise ValueError("Private key path is invalid")
    raw_pub_str = os.fspath(public_dir)
    if not raw_pub_str:
        raise ValueError("public_dir path is invalid")
    raw_pub_dir = Path(raw_pub_str).expanduser()
    if ".." in raw_pub_dir.parts:
        raise ValueError("public_dir path is invalid")

    key_dir_fd, created_key_parent = _open_or_create_dir_fd(raw_key_path.parent, mode=0o700)
    try:
        key_dir_info = os.fstat(key_dir_fd)
        if not stat.S_ISDIR(key_dir_info.st_mode) or key_dir_info.st_uid != os.getuid():
            raise ValueError("Private key directory must be owned by you with no group or other permissions (e.g. mode 0700)")
        if created_key_parent:
            os.fchmod(key_dir_fd, 0o700)
            key_dir_info = os.fstat(key_dir_fd)
        if key_dir_info.st_mode & 0o077:
            raise ValueError("Private key directory must be owned by you with no group or other permissions (e.g. mode 0700)")

        pub_dir_fd, _ = _open_or_create_dir_fd(raw_pub_dir, mode=0o755)
        try:
            pub_dir_info = os.fstat(pub_dir_fd)
            if not stat.S_ISDIR(pub_dir_info.st_mode):
                raise ValueError("public_dir must be a directory")
            if _dir_is_same_or_descendant(key_dir_fd, pub_dir_fd):
                raise ValueError("Private key path must not be inside public_dir")
            for extra_private in private_dirs:
                raw_extra = os.fspath(extra_private)
                if not raw_extra:
                    raise ValueError("Private state directory path is invalid")
                extra_path = Path(raw_extra)
                extra_fd, _ = _open_or_create_dir_fd(extra_path, allow_create=False)
                try:
                    if _dir_is_same_or_descendant(extra_fd, pub_dir_fd):
                        raise ValueError("Private state directory must not be inside public_dir")
                finally:
                    os.close(extra_fd)

            key_file = Path(os.path.abspath(raw_key_path))
            pub_dir = Path(os.path.abspath(raw_pub_dir))

            lock_order = sorted(
                [
                    ((key_dir_info.st_dev, key_dir_info.st_ino), key_dir_fd),
                    ((pub_dir_info.st_dev, pub_dir_info.st_ino), pub_dir_fd),
                ],
                key=lambda item: item[0],
            )
            locked_fds: list[int] = []
            try:
                for _, lock_fd in lock_order:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                    locked_fds.append(lock_fd)

                targets: tuple[tuple[int, str, Path], ...] = (
                    (key_dir_fd, key_file.name, key_file),
                    (pub_dir_fd, "jwks.json", pub_dir / "jwks.json"),
                    (pub_dir_fd, "client.json", pub_dir / "client.json"),
                )
                for target_dir_fd, target_name, full_target in targets:
                    try:
                        existing = os.lstat(target_name, dir_fd=target_dir_fd)
                    except FileNotFoundError:
                        existing = None
                    if existing is not None:
                        if not force:
                            raise FileExistsError(f"Refusing to overwrite existing file without force=True: {full_target}")
                        if not stat.S_ISREG(existing.st_mode):
                            raise ValueError(f"Refusing to overwrite non-regular file: {full_target}")

                key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey
                if algorithm == "ES256":
                    key = ec.generate_private_key(ec.SECP256R1())
                else:
                    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
                base_jwk, alg = _public_jwk_for_key(key)
                resolved_kid = key_id if key_id is not None else _jwk_thumbprint(base_jwk)

                pem_bytes = _pem(key).encode("ascii")
                jwks_doc = {"keys": [{**base_jwk, "kid": resolved_kid, "use": "sig", "alg": alg}]}
                client_doc = {
                    "client_id": validated_client_id,
                    "client_name": cleaned_name,
                    "jwks_uri": validated_jwks_uri,
                    "redirect_uris": validated_redirects,
                    "token_endpoint_auth_method": "private_key_jwt",
                }
                jwks_bytes = (json.dumps(jwks_doc, indent=2, ensure_ascii=True) + "\n").encode("ascii")
                client_bytes = (json.dumps(client_doc, indent=2, ensure_ascii=True) + "\n").encode("ascii")

                staged: list[tuple[int, Path, str, str]] = []
                try:
                    staged.append((key_dir_fd, key_file.parent, _stage_file_in_dir(key_dir_fd, ".identity-key-", pem_bytes, mode=0o600), key_file.name))
                    staged.append((pub_dir_fd, pub_dir, _stage_file_in_dir(pub_dir_fd, ".jwks-", jwks_bytes, mode=0o644), "jwks.json"))
                    staged.append((pub_dir_fd, pub_dir, _stage_file_in_dir(pub_dir_fd, ".client-", client_bytes, mode=0o644), "client.json"))
                except BaseException:
                    for st_fd, _st_dir, tmp_name, _target in staged:
                        with suppress(OSError):
                            os.unlink(tmp_name, dir_fd=st_fd)
                    raise
                cleanup_warnings = _install_staged_files(staged, sync_fds=(key_dir_fd, pub_dir_fd), force=force)
            finally:
                for lock_fd in reversed(locked_fds):
                    with suppress(OSError):
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(pub_dir_fd)
    finally:
        os.close(key_dir_fd)

    result: StaticIdentityFiles = {
        "client_id": validated_client_id,
        "jwks_uri": validated_jwks_uri,
        "key_id": resolved_kid,
        "algorithm": alg,
        "key_path": str(key_file),
        "client_metadata_path": str(pub_dir / "client.json"),
        "jwks_path": str(pub_dir / "jwks.json"),
    }
    if cleanup_warnings:
        result["cleanup_warnings"] = cleanup_warnings
    return result


def _key(pem):
    key = serialization.load_pem_private_key(pem.encode('ascii'), password=None)
    if not _is_p256_key(key):
        raise ValueError('Invalid identity key')
    return key


def _origin(value: Any) -> str:
    try:
        if not isinstance(value, str) or any(ord(c) < 0x21 or ord(c) >= 0x7f for c in value):
            raise ValueError
        p = urlsplit(value)
        if p.scheme != 'https' or not p.hostname or p.username is not None or p.password is not None or p.port not in (None, 443) or p.query or p.fragment or any(part in ('.', '..') for part in p.path.split('/')) or '%' in p.path or '//' in p.path:
            raise ValueError
        return 'https://' + p.netloc.lower() + p.path.rstrip('/')
    except (TypeError, ValueError):
        raise ValueError('Provider must be an HTTPS origin') from None


async def _post_public(url: str, body: dict[str, Any]) -> dict[str, Any]:
    await _assert_safe_url(url)
    async with _safe_client() as client:
        async with client.stream('POST', url, json=body, headers={'Accept-Encoding': 'identity'}, follow_redirects=False, timeout=10) as response:
            if response.status_code != 200:
                raise IdentityError('provider_error_' + str(response.status_code))
            raw = await _read_identity_body(response, _MAX_RESPONSE_BYTES, ValueError('compressed response'), ValueError('response too large'))
            return _parse_json_object(raw)


def _run_public_post(url: str, body: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    done = threading.Event()
    state_lock = threading.Lock()
    outcome: list[tuple[bool, Any]] = []
    loop_holder: list[asyncio.AbstractEventLoop] = []
    task_holder: list[asyncio.Task[dict[str, Any]]] = []
    timed_out = False

    def worker() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            async def runner() -> dict[str, Any]:
                task = asyncio.create_task(_post_public(url, body))
                with state_lock:
                    loop_holder.append(loop)
                    task_holder.append(task)
                    if timed_out:
                        task.cancel()
                return await task
            result = loop.run_until_complete(runner())
            outcome.append((True, result))
        except BaseException as exc:
            outcome.append((False, exc))
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                loop.run_until_complete(loop.shutdown_default_executor())
            except Exception:
                pass
            asyncio.set_event_loop(None)
            loop.close()
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    if not done.wait(timeout):
        with state_lock:
            timed_out = True
            if loop_holder and task_holder and not loop_holder[0].is_closed():
                try:
                    loop_holder[0].call_soon_threadsafe(task_holder[0].cancel)
                except RuntimeError:
                    pass
        raise asyncio.TimeoutError
    ok, value = outcome[0]
    if not ok:
        raise value
    return value


class IdentityError(PoppyError):
    """A sanitized provider or local identity error."""


class HostedIdentityClient:
    """Manage one identity in a private local state file. Never share the file."""
    def __init__(self, provider: str | None, state_path: str | os.PathLike[str], *, http: httpx.Client | None = None) -> None:
        self.provider = _origin(provider) if provider is not None else None
        self.path = Path(state_path)
        self.http = http

    @contextmanager
    def _locked(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(str(self.path) + '.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            os.close(fd)
            raise IdentityError('insecure_identity_state')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _load(self):
        if not self.path.exists():
            if self.provider is None:
                raise IdentityError('identity_not_found')
            return {'provider': self.provider, 'user_id': secrets.token_urlsafe(32)}
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd) as file:
                info = os.fstat(file.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise IdentityError('insecure_identity_state')
                state = json.load(file)
            provider = _origin(state['provider'])
            if self.provider is not None and provider != self.provider:
                raise IdentityError('provider_mismatch')
            self.provider = provider
            return state
        except (OSError, KeyError, TypeError, ValueError):
            raise IdentityError('invalid_identity_state') from None

    def _save(self, state):
        fd, name = tempfile.mkstemp(prefix='.identity-', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'w') as file:
                json.dump(state, file, separators=(',', ':'))
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if self.provider is None:
            raise IdentityError('identity_not_found')
        url = self.provider + path
        try:
            if self.http is None:
                return _run_public_post(url, body, timeout=_POST_TIMEOUT)
            with self.http.stream('POST', url, json=body, headers={'Accept-Encoding': 'identity'}, follow_redirects=False) as response:
                if response.status_code != 200:
                    raise IdentityError('provider_error_' + str(response.status_code))
                _assert_identity_encoding(response, ValueError('compressed response'))
                raw = bytearray()
                for chunk in response.iter_bytes():
                    raw.extend(chunk)
                    if len(raw) > _MAX_RESPONSE_BYTES:
                        raise ValueError('response too large')
                return _parse_json_object(raw)
        except IdentityError:
            raise
        except (httpx.HTTPError, DiscoveryError, asyncio.TimeoutError, UnicodeDecodeError, ValueError):
            raise IdentityError('provider_request_failed') from None

    def status(self) -> IdentityStatus:
        if not self.path.exists():
            raise IdentityError('identity_not_found')
        with self._locked():
            state = self._load()
            result = {key: state.get(key) for key in ('provider', 'identity_id', 'client_id', 'jwks_uri', 'ask_url', 'user_id', 'status')} | {'pending': state.get('pending', {}).get('action')}
            return cast(IdentityStatus, result)

    def signer(self) -> Signer:
        with self._locked():
            state = self._load()
            if state.get('status') != 'active' or state.get('pending'):
                raise IdentityError('identity_unavailable')
            key = _key(state['key'])
            canonical = json.dumps(_p256_jwk(key), sort_keys=True, separators=(',', ':')).encode()
            return Signer(key, _b64(hashlib.sha256(canonical).digest()))

    def enroll(self, *, invitation: str | None = None, ask: bool = False) -> IdentityStatus:
        return self._operate('enroll', invitation=invitation, ask=ask)

    def rotate(self) -> IdentityStatus:
        return self._operate('rotate')

    def retire(self) -> IdentityStatus:
        return self._operate('retire')

    def _operate(self, action: str, *, invitation: str | None = None, ask: bool = False) -> IdentityStatus:
        with self._locked():
            state = self._load()
            provider = self.provider
            if provider is None:
                raise IdentityError('identity_not_found')
            pending = state.get('pending')
            if pending and pending['action'] != action:
                raise IdentityError('operation_pending')
            if not pending:
                if action == 'enroll' and state.get('status'):
                    raise IdentityError('identity_exists')
                if action != 'enroll' and state.get('status') != 'active':
                    raise IdentityError('identity_unavailable')
                pending = {'action': action}
                if action == 'enroll':
                    pending['ask'] = ask
                if action in ('enroll', 'rotate'):
                    pending['new_key'] = _pem(ec.generate_private_key(ec.SECP256R1()))
                state['pending'] = pending
                self._save(state)
            if 'complete' not in pending:
                request: dict[str, Any] = {'action': action}
                if action != 'enroll':
                    request['identity_id'] = state['identity_id']
                if action in ('enroll', 'rotate'):
                    request['public_jwk'] = _p256_jwk(_key(pending['new_key']))
                if action == 'enroll':
                    request['ask'] = pending['ask']
                    if invitation is not None:
                        request['invitation'] = invitation
                challenge = self._post('/identity/challenges', request)
                try:
                    challenge_id = challenge['challenge_id']
                    if not isinstance(challenge_id, str) or not challenge_id:
                        raise ValueError
                    binding = {'base_url': provider, 'challenge_id': challenge_id, 'action': action,
                               'identity_id': state.get('identity_id') if action != 'enroll' else None,
                               'public_jwk': request.get('public_jwk'),
                               'ask': pending['ask'] if action == 'enroll' else bool(state.get('ask_url'))}
                    expected = 'poppy-identity-v1.' + _b64(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode())
                    if challenge['signing_input'] != expected:
                        raise ValueError
                    message = expected.encode('ascii')
                    signer = _key(pending['new_key'] if action == 'enroll' else state['key'])
                    complete = {'challenge_id': challenge_id, 'signature': _b64(_sign_p256(signer, message))}
                    if action == 'rotate':
                        complete['new_signature'] = _b64(_sign_p256(_key(pending['new_key']), message))
                except (KeyError, TypeError, ValueError, AttributeError):
                    raise IdentityError('invalid_provider_response') from None
                pending['complete'] = complete
                self._save(state)
            try:
                result = self._post('/identity/complete', pending['complete'])
            except IdentityError as exc:
                if str(exc) == 'provider_error_410':
                    del pending['complete']
                    self._save(state)
                raise
            try:
                identity_id = result['identity_id']
                if not isinstance(identity_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', identity_id):
                    raise ValueError
                if action != 'enroll' and identity_id != state['identity_id']:
                    raise ValueError
                base = provider + '/identity/' + identity_id
                if (result['client_id'] != base + '/client.json'
                        or result['jwks_uri'] != base + '/jwks.json'
                        or result.get('ask_url') not in (None, base + '/ask.json')):
                    raise ValueError
                if action == 'enroll' and bool(result.get('ask_url')) != pending['ask']:
                    raise ValueError
                if action != 'enroll' and (result['client_id'] != state['client_id']
                        or result['jwks_uri'] != state['jwks_uri']
                        or result.get('ask_url') != state.get('ask_url')):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise IdentityError('invalid_provider_response') from None
            state.update({field: result.get(field) for field in ('identity_id', 'client_id', 'jwks_uri', 'ask_url')})
            if action in ('enroll', 'rotate'):
                state['key'] = pending['new_key']
            if action == 'retire':
                state.pop('key', None)
            state['status'] = 'retired' if action == 'retire' else 'active'
            del state['pending']
            self._save(state)
            return cast(IdentityStatus, {key: state.get(key) for key in ('provider', 'identity_id', 'client_id', 'jwks_uri', 'ask_url', 'user_id', 'status')})
