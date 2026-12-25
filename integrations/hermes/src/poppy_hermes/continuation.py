"""Identity-bound, private continuation receipts for the operator console."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import re
import secrets
import sqlite3
import time
from collections.abc import Iterator
from typing import Any

from .host import _ensure_private_file, _private_lock_fd

__all__ = [
    "DirectConsoleError",
    "cancel_expired_direct",
    "claim",
    "claim_direct",
    "confirm_direct_closed",
    "direct_terminal_lock",
    "get_direct",
    "retire_direct",
    "save",
    "save_direct",
]

_TTL = 24 * 60 * 60
_UNOBSERVED_EXPIRY = 253402300799.0
_MAX = 128
_LIMIT = 131072
_REF = re.compile(r'[A-Za-z0-9_-]{32}\Z')


class DirectConsoleError(ValueError):
    """A local error that may be displayed to the operator."""


def _binding(domain):
    from .host import _get_config, _identity_ids
    if _get_config('POPPY_SINGLE_USER') != '1' or not isinstance(domain, str) or not re.fullmatch(r'(?=.{1,253}\Z)[a-zA-Z0-9.-]+', domain):
        raise ValueError('Single-user identity and company domain required')
    user, client = _identity_ids()
    return hashlib.sha256(json.dumps([domain.lower().rstrip('.'), user, client], ensure_ascii=True).encode()).hexdigest()


@contextlib.contextmanager
def _database(domain: str) -> Iterator[sqlite3.Connection]:
    from .auth import _state
    root, _ = _state(domain)
    path = root / 'continuations.sqlite3'
    _ensure_private_file(path, error_message='Invalid continuation database')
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


def _insert(domain, value):
    binding = _binding(domain)
    data = _encode(value)
    reference = secrets.token_urlsafe(24)
    now = time.time()
    with _database(domain) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            expired = db.execute('SELECT ref, data FROM receipts WHERE expires <= ?', (now,)).fetchall()
            for old_ref, raw in expired:
                try:
                    old = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if not isinstance(old, dict):
                    continue
                if old.get('kind') != 'direct' and old.get('direct') is not None and not (isinstance(old['direct'], dict) and old['direct'].get('status') == 'closed_confirmed' and old['direct'].get('parent_settled') is True and not old['direct'].get('intent')):
                    continue
                if old.get('kind') != 'direct':
                    db.execute('DELETE FROM receipts WHERE ref = ? AND data = ?', (old_ref, raw))
                elif (old.get('status') == 'pending' and old.get('intent') is None
                      and old.get('child_id') is None and old.get('child_checkpoint') is None
                      and old.get('parent_notification') == 'none' and type(old.get('revision')) is int):
                    compact = _encode({**old, 'status': 'not_created', 'revision': old['revision'] + 1})
                    db.execute('UPDATE receipts SET data = ?, expires = ? WHERE ref = ? AND data = ?', (compact, _UNOBSERVED_EXPIRY, old_ref, raw))
                elif old.get('parent_observed') is True and old.get('status') in ('closed_confirmed', 'declined_not_created', 'not_created'):
                    db.execute('DELETE FROM receipts WHERE ref = ? AND data = ?', (old_ref, raw))
                elif old.get('status') in ('closed_confirmed', 'declined_not_created', 'not_created'):
                    db.execute('UPDATE receipts SET expires = ? WHERE ref = ? AND data = ?', (_UNOBSERVED_EXPIRY, old_ref, raw))
            direct = value.get('kind') == 'direct'
            try:
                count = db.execute("SELECT COUNT(*) FROM receipts WHERE CASE WHEN json_valid(data) THEN "
                    "CASE WHEN json_extract(data, '$.kind') = 'direct' THEN "
                    "CASE WHEN json_extract(data, '$.status') IN ('closed_confirmed','declined_not_created','not_created') THEN -1 ELSE 1 END "
                    "ELSE 0 END ELSE 0 END = ?", (int(direct),)).fetchone()[0]
            except sqlite3.OperationalError:
                count = 0
                for (raw,) in db.execute('SELECT data FROM receipts'):
                    try:
                        item = json.loads(raw)
                    except (ValueError, TypeError):
                        item = None
                    is_direct = isinstance(item, dict) and item.get('kind') == 'direct'
                    settled = is_direct and item.get('status') in ('closed_confirmed', 'declined_not_created', 'not_created')
                    count += not settled and is_direct == direct
            if count >= _MAX:
                raise ValueError('Continuation receipt limit reached')
            db.execute('INSERT INTO receipts VALUES (?, ?, ?, ?)', (reference, binding, now + _TTL, data))
    return reference


def save(domain: str, checkpoint: dict[str, Any], authorization: dict[str, Any]) -> str:
    return _insert(domain, {'checkpoint': checkpoint, 'authorization': authorization})


def _signed_out_checkpoint(domain, checkpoint, *, allow_read_only=False):
    from .host import _identity_ids
    _, client = _identity_ids()
    keys = {'version', 'domain', 'client_id', 'issuer', 'endpoint', 'user_id', 'account_key', 'conversation_id', 'cursor', 'protocol_version'}
    return (isinstance(checkpoint, dict) and set(checkpoint) == keys
            and type(checkpoint.get('version')) is int and checkpoint['version'] in ((1, 2) if allow_read_only else (1,))
            and checkpoint.get('domain') == domain and checkpoint.get('client_id') == client
            and checkpoint.get('account_key') is None
            and all(isinstance(checkpoint.get(k), str) and checkpoint[k] for k in ('issuer', 'endpoint', 'user_id', 'conversation_id', 'protocol_version'))
            and (checkpoint.get('cursor') is None or isinstance(checkpoint['cursor'], str)))


def save_direct(domain: str, parent_checkpoint: dict[str, Any], invitation: dict[str, Any] | None) -> str:
    if not _signed_out_checkpoint(domain, parent_checkpoint):
        raise ValueError('A signed-out parent checkpoint is required')
    if invitation is not None and (not isinstance(invitation, dict) or set(invitation) != {'id', 'reason'}
                                   or not isinstance(invitation.get('id'), str) or not invitation['id']
                                   or not isinstance(invitation.get('reason'), str)):
        raise ValueError('Invalid delivered invitation')
    return _insert(domain, {'kind': 'direct', 'revision': 0, 'parent_checkpoint': parent_checkpoint,
                            'invitation': invitation, 'status': 'pending', 'intent': None,
                            'child_id': None, 'child_checkpoint': None, 'parent_notification': 'none', 'parent_observed': False})


class _Claim:
    def __init__(self, domain, reference, binding, data, expires):
        self.domain, self.reference, self.binding = domain, reference, binding
        self.data, self._consumed = data, False
        self.expires = expires

    @property
    def expired(self):
        return self.expires <= time.time()

    def update(self, data):
        if self._consumed:
            raise ValueError('Receipt already consumed')
        encoded = _encode(data)
        with _database(self.domain) as db:
            with db:
                changed = db.execute('UPDATE receipts SET data = ? WHERE ref = ? AND binding = ? AND (expires > ? OR ?)',
                                     (encoded, self.reference, self.binding, time.time(), self.data.get('direct') is not None)).rowcount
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
def claim(domain: str, ref: str) -> Iterator[_Claim]:
    """Caller must hold the operator console's OAuth lock until leaving the context."""
    binding = _binding(domain)
    if not isinstance(ref, str) or not _REF.fullmatch(ref):
        raise ValueError('Invalid continuation reference')
    with _database(domain) as db:
        row = db.execute('SELECT data, expires FROM receipts WHERE ref = ? AND binding = ?',
                         (ref, binding)).fetchone()
    if row is None or len(row[0]) > _LIMIT:
        raise ValueError('Continuation receipt is invalid or expired')
    data = json.loads(row[0])
    if not isinstance(data, dict) or data.get('kind') == 'direct':
        raise ValueError('Invalid account continuation data')
    if row[1] <= time.time() and (data.get('direct') is None or (isinstance(data['direct'], dict) and data['direct'].get('status') == 'closed_confirmed' and data['direct'].get('parent_settled') is True and not data['direct'].get('intent'))):
        raise ValueError('Continuation receipt is invalid or expired')
    yield _Claim(domain, ref, binding, data, row[1])


_DIRECT_TRANSITIONS = {
    'pending': {'pending', 'opening', 'declined_not_created', 'not_created'},
    'opening': {'opening', 'open', 'unknown', 'not_created', 'closed_confirmed', 'draining'},
    'unknown': {'unknown', 'open', 'closed_confirmed'},
    'open': {'open', 'closing', 'closed_confirmed', 'draining'},
    'closing': {'closing', 'closed_confirmed', 'draining'},
    'draining': {'draining', 'closed_confirmed'},
    'closed_confirmed': {'closed_confirmed'},
    'declined_not_created': {'declined_not_created'},
    'not_created': {'not_created'},
}


def _direct_row(domain, ref, *, expired=False):
    binding = _binding(domain)
    if not isinstance(ref, str) or not _REF.fullmatch(ref):
        raise ValueError('Invalid continuation reference')
    with _database(domain) as db:
        row = db.execute('SELECT data, expires FROM receipts WHERE ref = ? AND binding = ?', (ref, binding)).fetchone()
    if row is None or len(row[0]) > _LIMIT:
        raise ValueError('Direct receipt is invalid or expired')
    data = json.loads(row[0])
    if not isinstance(data, dict) or data.get('kind') != 'direct' or type(data.get('revision')) is not int:
        raise ValueError('Invalid direct receipt')
    if (not expired and row[1] <= time.time() and data.get('status') == 'pending'
            and data.get('intent') is None and data.get('parent_notification') == 'none'):
        raise ValueError('Direct receipt is invalid or expired')
    return binding, row[0], row[1], data


def get_direct(domain: str, ref: str) -> dict[str, Any]:
    return _direct_row(domain, ref)[3]


class _DirectClaim:
    def __init__(self, domain, ref, binding, raw, data):
        self.domain, self.reference, self.binding, self._raw, self.data = domain, ref, binding, raw, data

    def update(self, data):
        if not isinstance(data, dict):
            raise ValueError('Invalid direct update')
        old = json.loads(self._raw)
        if (set(data) - {'kind', 'revision', 'parent_checkpoint', 'invitation', 'status', 'intent', 'child_id', 'child_checkpoint', 'parent_notification', 'parent_observed', 'rejection'}
                or any(data.get(k) != old.get(k) for k in ('kind', 'revision', 'parent_checkpoint', 'invitation'))
                or data.get('status') not in _DIRECT_TRANSITIONS.get(old.get('status'), set())
                or data.get('parent_notification') not in ('none', 'sending', 'sent')):
            raise ValueError('Invalid direct transition')
        status, previous = data.get('status'), old.get('status')
        child = data.get('child_id')
        intent = data.get('intent')
        notification = data.get('parent_notification')
        checkpoint = data.get('child_checkpoint')
        if status == 'closed_confirmed' and isinstance(checkpoint, dict) and checkpoint.get('version') == 2:
            data = {**data, 'child_checkpoint': None}
            checkpoint = None
        parent = data['parent_checkpoint']
        if (not isinstance(data.get('parent_observed', False), bool)
                or (old.get('parent_observed') is True and data.get('parent_observed') is not True)
                or (checkpoint is not None and (not _signed_out_checkpoint(self.domain, checkpoint, allow_read_only=status in ('closing', 'draining'))
                    or checkpoint.get('conversation_id') != child
                    or any(checkpoint.get(k) != parent.get(k) for k in ('issuer', 'endpoint', 'user_id', 'client_id', 'domain'))))
                or (old.get('child_id') is not None and child != old['child_id'])
                or notification not in {'none': {'none', 'sending'}, 'sending': {'sending', 'sent'}, 'sent': {'sent'}}[old['parent_notification']]
                or (intent is not None and (not isinstance(intent, dict) or set(intent) != {'operation', 'id'}
                    or intent.get('operation') not in ('open', 'send', 'read', 'close', 'decline')
                    or (intent.get('operation') == 'read' and status not in ('open', 'draining'))
                    or not isinstance(intent.get('id'), str) or not intent['id']))
                or (status == 'opening' and (not isinstance(intent, dict) or intent.get('operation') != 'open'))
                or (previous == 'opening' and status == 'opening' and intent != old.get('intent'))
                or (status in ('open', 'draining') and (not isinstance(child, str) or not child or not isinstance(data.get('child_checkpoint'), dict)))
                or (status in ('closing', 'closed_confirmed') and (not isinstance(child, str) or not child))
                or (status in ('declined_not_created', 'not_created') and (child is not None or data.get('child_checkpoint') is not None or intent is not None))
                or (previous == 'opening' and status == 'not_created' and (not isinstance(data.get('rejection'), str) or not data['rejection']))
                or (status == 'declined_not_created' and data.get('invitation') is not None and notification != 'sent')):
            raise ValueError('Invalid direct transition')
        value = {**data, 'revision': old['revision'] + 1}
        encoded = _encode(value)
        with _database(self.domain) as db:
            with db:
                settled = status in ('closed_confirmed', 'declined_not_created', 'not_created') and previous != status
                changed = db.execute('UPDATE receipts SET data = ?, expires = CASE WHEN ? THEN ? ELSE expires END WHERE ref = ? AND binding = ? AND data = ? AND (expires > ? OR ?)',
                                     (encoded, settled, time.time() + _TTL if value.get('parent_observed') is True else _UNOBSERVED_EXPIRY, self.reference, self.binding, self._raw, time.time(), previous != 'pending')).rowcount
                if changed != 1:
                    raise ValueError('Direct receipt changed or expired')
        self._raw, self.data = encoded, value


@contextlib.contextmanager
def claim_direct(domain: str, ref: str) -> Iterator[_DirectClaim]:
    binding, raw, _, data = _direct_row(domain, ref)
    yield _DirectClaim(domain, ref, binding, raw, data)


def confirm_direct_closed(domain: str, ref: str, child_id: str) -> dict[str, Any]:
    with claim_direct(domain, ref) as receipt:
        data = receipt.data
        if (not isinstance(child_id, str) or not child_id or data.get('child_id') != child_id
                or data.get('status') not in ('open', 'closing')):
            raise ValueError('No matching open direct conversation')
        receipt.update({**data, 'status': 'draining'})
        return receipt.data


def cancel_expired_direct(domain: str, ref: str) -> dict[str, Any]:
    binding, raw, expires, data = _direct_row(domain, ref, expired=True)
    if (expires > time.time() or data.get('status') != 'pending' or data.get('intent') is not None
            or data.get('child_id') is not None or data.get('child_checkpoint') is not None
            or data.get('parent_notification') != 'none'):
        raise ValueError('Expired direct receipt may not be safely cancelled')
    updated = _encode({**data, 'status': 'not_created', 'revision': data['revision'] + 1})
    with _database(domain) as db:
        with db:
            changed = db.execute('UPDATE receipts SET data = ?, expires = ? WHERE ref = ? AND binding = ? AND data = ? AND expires <= ?',
                                 (updated, _UNOBSERVED_EXPIRY, ref, binding, raw, time.time())).rowcount
            if changed != 1:
                raise ValueError('Direct receipt changed')
    return json.loads(updated)


def retire_direct(domain: str, ref: str, parent_checkpoint: dict[str, Any]) -> None:
    for _ in range(4):
        binding, raw, _, data = _direct_row(domain, ref)
        status = data.get('status')
        if status not in ('draining', 'closed_confirmed', 'declined_not_created', 'not_created') or data.get('parent_checkpoint') != parent_checkpoint:
            raise ValueError('Direct receipt is not settled for this parent')
        if status == 'draining':
            try:
                _DirectClaim(domain, ref, binding, raw, data).update({**data, 'parent_observed': True})
                return
            except ValueError as exc:
                if str(exc) != 'Direct receipt changed or expired':
                    raise
                continue
        with _database(domain) as db:
            with db:
                changed = db.execute('DELETE FROM receipts WHERE ref = ? AND binding = ? AND data = ?', (ref, binding, raw)).rowcount
                if changed == 1:
                    return
    raise ValueError('Direct receipt changed')


@contextlib.contextmanager
def direct_terminal_lock(domain: str, ref: str) -> Iterator[None]:
    """Hold a nonblocking per-reference terminal lock; gateway reads use CAS."""
    _direct_row(domain, ref)
    from .auth import _state
    root, _ = _state(domain)
    with _private_lock_fd(root / '.direct-terminal.lock', error_message='Invalid direct terminal lock') as fd:
        offset = int.from_bytes(hashlib.sha256(ref.encode()).digest()[:7], 'big')
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, offset)
        except BlockingIOError as exc:
            raise DirectConsoleError('This conversation is already open in another terminal') from exc
        yield
