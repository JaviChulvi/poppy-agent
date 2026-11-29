"""Optional hosted public identity with locally owned P-256 keys."""
import base64
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils

from .conversation import Signer


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')


def _jwk(key):
    point = key.public_key().public_numbers()
    return {'kty': 'EC', 'crv': 'P-256', 'x': _b64(point.x.to_bytes(32, 'big')), 'y': _b64(point.y.to_bytes(32, 'big'))}


def _pem(key):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode('ascii')


def _key(pem):
    key = serialization.load_pem_private_key(pem.encode('ascii'), password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError('Invalid identity key')
    return key


def _origin(value):
    try:
        p = urlsplit(value)
        if p.scheme != 'https' or not p.hostname or p.username is not None or p.password is not None or p.port not in (None, 443) or p.query or p.fragment or any(part in ('.', '..') for part in p.path.split('/')) or '%' in p.path or '//' in p.path:
            raise ValueError
        return 'https://' + p.netloc.lower() + p.path.rstrip('/')
    except (TypeError, ValueError):
        raise ValueError('Provider must be an HTTPS origin') from None


class IdentityError(Exception):
    """A sanitized provider or local identity error."""


class HostedIdentityClient:
    """Manage one identity in a private local state file. Never share the file."""
    def __init__(self, provider, state_path, *, http=None):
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

    def _post(self, path, body):
        try:
            if self.http is None:
                with httpx.Client(timeout=10, follow_redirects=False, trust_env=False) as client:
                    response = client.post(self.provider + path, json=body)
            else:
                response = self.http.post(self.provider + path, json=body, follow_redirects=False)
            if response.status_code != 200:
                raise IdentityError('provider_error_' + str(response.status_code))
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError
            return data
        except (httpx.HTTPError, ValueError):
            raise IdentityError('provider_request_failed') from None

    def status(self):
        if not self.path.exists():
            raise IdentityError('identity_not_found')
        with self._locked():
            state = self._load()
            return {key: state.get(key) for key in ('provider', 'identity_id', 'client_id', 'jwks_uri', 'ask_url', 'user_id', 'status')} | {'pending': state.get('pending', {}).get('action')}

    def signer(self):
        with self._locked():
            state = self._load()
            if state.get('status') != 'active' or state.get('pending'):
                raise IdentityError('identity_unavailable')
            key = _key(state['key'])
            canonical = json.dumps(_jwk(key), sort_keys=True, separators=(',', ':')).encode()
            return Signer(key, _b64(hashlib.sha256(canonical).digest()))

    def enroll(self, *, invitation=None, ask=False):
        return self._operate('enroll', invitation=invitation, ask=ask)

    def rotate(self):
        return self._operate('rotate')

    def retire(self):
        return self._operate('retire')

    def _operate(self, action, *, invitation=None, ask=False):
        with self._locked():
            state = self._load()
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
                request = {'action': action}
                if action != 'enroll':
                    request['identity_id'] = state['identity_id']
                if action in ('enroll', 'rotate'):
                    request['public_jwk'] = _jwk(_key(pending['new_key']))
                if action == 'enroll':
                    request['ask'] = pending['ask']
                    if invitation is not None:
                        request['invitation'] = invitation
                challenge = self._post('/identity/challenges', request)
                try:
                    challenge_id = challenge['challenge_id']
                    if not isinstance(challenge_id, str) or not challenge_id:
                        raise ValueError
                    binding = {'base_url': self.provider, 'challenge_id': challenge_id, 'action': action,
                               'identity_id': state.get('identity_id') if action != 'enroll' else None,
                               'public_jwk': request.get('public_jwk'),
                               'ask': pending['ask'] if action == 'enroll' else bool(state.get('ask_url'))}
                    expected = 'poppy-identity-v1.' + _b64(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode())
                    if challenge['signing_input'] != expected:
                        raise ValueError
                    message = expected.encode('ascii')
                    def sign(key):
                        der = key.sign(message, ec.ECDSA(hashes.SHA256()))
                        r, s = utils.decode_dss_signature(der)
                        return _b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))
                    signer = _key(pending['new_key'] if action == 'enroll' else state['key'])
                    complete = {'challenge_id': challenge_id, 'signature': sign(signer)}
                    if action == 'rotate':
                        complete['new_signature'] = sign(_key(pending['new_key']))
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
                base = self.provider + '/identity/' + identity_id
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
            return {key: state.get(key) for key in ('provider', 'identity_id', 'client_id', 'jwks_uri', 'ask_url', 'user_id', 'status')}
