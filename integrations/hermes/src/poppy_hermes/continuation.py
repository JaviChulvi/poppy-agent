"""Identity-bound, private continuation receipts for the operator console."""
import contextlib
import hashlib
import json
import os
import re
import secrets
import sqlite3
import stat
import time

_TTL = 24 * 60 * 60
_MAX = 128
_LIMIT = 131072
_REF = re.compile(r'[A-Za-z0-9_-]{32}\Z')


def _binding(domain):
    if os.environ.get('POPPY_SINGLE_USER') != '1' or not isinstance(domain, str) or not re.fullmatch(r'(?=.{1,253}\Z)[a-zA-Z0-9.-]+', domain):
        raise ValueError('Single-user identity and company domain required')
    user, client = (os.environ.get(name) for name in ('POPPY_USER_ID', 'POPPY_CLIENT_ID'))
    if not user or not client:
        raise ValueError('Identity not configured')
    return hashlib.sha256(json.dumps([domain.lower().rstrip('.'), user, client], ensure_ascii=True).encode()).hexdigest()


@contextlib.contextmanager
def _database(domain):
    from .auth import _state
    root, _ = _state(domain)
    path = root / 'continuations.sqlite3'
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Invalid continuation database')
    finally:
        os.close(fd)
    db = sqlite3.connect(path, timeout=10)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS receipts (ref TEXT PRIMARY KEY, binding TEXT NOT NULL, expires REAL NOT NULL, data TEXT NOT NULL)')
        yield db
    finally:
        db.close()


def _encode(value):
    if not isinstance(value, dict):
        raise ValueError('Invalid continuation data')
    result = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    if len(result) > _LIMIT:
        raise ValueError('Continuation receipt is too large')
    return result


def save(domain, checkpoint, authorization):
    binding = _binding(domain)
    data = _encode({'checkpoint': checkpoint, 'authorization': authorization})
    reference = secrets.token_urlsafe(24)
    now = time.time()
    with _database(domain) as db:
        with db:
            db.execute('DELETE FROM receipts WHERE expires <= ?', (now,))
            if db.execute('SELECT COUNT(*) FROM receipts').fetchone()[0] >= _MAX:
                raise ValueError('Continuation receipt limit reached')
            db.execute('INSERT INTO receipts VALUES (?, ?, ?, ?)', (reference, binding, now + _TTL, data))
    return reference


class _Claim:
    def __init__(self, domain, reference, binding, data):
        self.domain, self.reference, self.binding = domain, reference, binding
        self.data, self._consumed = data, False

    def update(self, data):
        if self._consumed:
            raise ValueError('Receipt already consumed')
        encoded = _encode(data)
        with _database(self.domain) as db:
            with db:
                changed = db.execute('UPDATE receipts SET data = ? WHERE ref = ? AND binding = ? AND expires > ?',
                                     (encoded, self.reference, self.binding, time.time())).rowcount
                if changed != 1:
                    raise ValueError('Continuation receipt is invalid or expired')
        self.data = data

    def consume(self):
        if self._consumed:
            raise ValueError('Receipt already consumed')
        with _database(self.domain) as db:
            with db:
                changed = db.execute('DELETE FROM receipts WHERE ref = ? AND binding = ?', (self.reference, self.binding)).rowcount
                if changed != 1:
                    raise ValueError('Continuation receipt is invalid')
        self._consumed = True


@contextlib.contextmanager
def claim(domain, ref):
    """Caller must hold the operator console's OAuth lock until leaving the context."""
    binding = _binding(domain)
    if not isinstance(ref, str) or not _REF.fullmatch(ref):
        raise ValueError('Invalid continuation reference')
    with _database(domain) as db:
        row = db.execute('SELECT data FROM receipts WHERE ref = ? AND binding = ? AND expires > ?',
                         (ref, binding, time.time())).fetchone()
    if row is None or len(row[0]) > _LIMIT:
        raise ValueError('Continuation receipt is invalid or expired')
    data = json.loads(row[0])
    if not isinstance(data, dict):
        raise ValueError('Invalid continuation data')
    yield _Claim(domain, ref, binding, data)
