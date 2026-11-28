"""Operator-only device authorization; never registered as an agent tool."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import stat
import tempfile
import time
import unicodedata
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from poppy_agent import discover_async, _assert_safe_url, _authorize_url, _fetch, _safe_client
from poppy_agent.oauth import DeviceSignIn, DirectSignIn, OAuthError, Tokens, _url
from poppy_agent.openapi import ReadOnlyAPI
from poppy_agent.session import SignedOutSession
from .host import _identity
from .loopback import DirectLoopback


def _display(value):
    text = str(value)
    rendered = ''.join(f'\\u{ord(char):04x}' if unicodedata.category(char)[0] == 'C'
                       or unicodedata.category(char) in ('Zl', 'Zp') else char for char in text[:500])
    return rendered + ('...' if len(text) > 500 else '')


def _state(domain):
    root = Path(os.environ.get('POPPY_STATE_DIR', str(Path.home() / '.local/state/poppy-agent')))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('State directory is not private')
    user = os.environ['POPPY_USER_ID']
    client = os.environ['POPPY_CLIENT_ID']
    key = hashlib.sha256(json.dumps([domain.lower().rstrip('.'), user, client]).encode()).hexdigest()
    return root, root / ('oauth-' + key + '.json')


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    with os.fdopen(fd) as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Credential file is not private')
        return json.load(source)


def _write(root, path, data):
    fd, temporary = tempfile.mkstemp(prefix='.oauth-', dir=root)
    try:
        with os.fdopen(fd, 'w') as out:
            json.dump(data, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        directory = os.open(root, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _pack(tokens, domain, *, issued_at=None):
    key = tokens.dpop_key
    return {'domain': domain, 'issuer': tokens.issuer, 'client_id': tokens.client_id,
            'access_token': tokens.access_token, 'token_type': tokens.token_type,
            'refresh_token': tokens.refresh_token, 'scopes': sorted(tokens.scopes),
            'grant_scopes': sorted(tokens.grant_scopes), 'expires_in': tokens.expires_in,
            'access_expires_at': issued_at + tokens.expires_in if issued_at is not None and tokens.expires_in is not None else None,
            'resource': tokens.resource,
            'user_id': tokens.user_id,
            'refresh_status': tokens.refresh_status,
            'dpop_key': key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption()).decode() if key else None}


def _unpack(data):
    key = serialization.load_pem_private_key(data['dpop_key'].encode(), password=None) if data['dpop_key'] else None
    return Tokens(data['access_token'], data['token_type'], data['refresh_token'],
                  frozenset(data['scopes']), key, data['expires_in'], frozenset(data['grant_scopes']),
                  data['issuer'], data['client_id'], data['refresh_status'], resource=data.get('resource'),
                  user_id=data.get('user_id'))


async def _direct_sign_in(company, client_id, signer, pairwise, authorize, root, path, domain, scopes, port):
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError('An explicit loopback port is required')
    async with _safe_client() as http:
        metadata, _ = await _fetch(http, client_id, None)
    if metadata.get('client_id') != client_id or not isinstance(metadata.get('redirect_uris'), list):
        raise ValueError('Published client metadata is invalid')
    listener = await DirectLoopback().open(port)
    flow = None
    try:
        browser_binding = object()
        flow = DirectSignIn(company, client_id, signer, redirect_uri=listener.redirect_uri,
                            registered_redirect_uris=metadata['redirect_uris'],
                            authorize_callback=lambda proof: proof is browser_binding,
                            authorize_destination=authorize)
        print('Company:', _display(company.organization['name']), '(' + _display(company.organization['domain']) + ')')
        print('Requested scopes:', ', '.join(_display(scope) for scope in scopes))
        if input('Start direct sign-in in your own browser? Type OPEN: ') != 'OPEN':
            print('Sign-in cancelled')
            return
        details = await flow.start(scopes)
        await _assert_safe_url(details['authorization_url'])
        listener.authorization_url = details['authorization_url']
        async def complete(callback):
            issued_at = time.time()
            return await flow.finish(callback, provenance=browser_binding), issued_at
        listener.complete = complete
        print('Open this local URL in your own browser:', listener.launch_url, flush=True)
        tokens, issued_at = await asyncio.wait_for(listener.callback, timeout=min(180, details['expires_in'] or 180))
        tokens.bind_user(await pairwise(company.identifier))
        _write(root, path, _pack(tokens, domain, issued_at=issued_at))
        print('Connected')
    finally:
        await listener.close()
        if flow is not None:
            await flow.aclose()


async def _disconnect_selected(root, domains):
    selected = []
    client_id, signer, pairwise, authorize = _identity(domains[0], destinations_env='POPPY_AUTH_DESTINATIONS')
    anchor = await discover_async(domains[0])
    issuer = anchor.identifier
    metadata = anchor.issuer_metadata
    if not isinstance(metadata, dict) or metadata.get('issuer') != issuer:
        raise ValueError('Selected issuer metadata is invalid')
    endpoint = metadata['revocation_endpoint']
    _url(endpoint)
    await _assert_safe_url(endpoint)
    flow = None
    try:
        for domain in domains:
            _, path = _state(domain)
            stored = _read(path)
            if stored is None:
                raise ValueError('A selected credential was not found')
            selected_client, _, selected_pairwise, selected_authorize = _identity(domain, destinations_env='POPPY_AUTH_DESTINATIONS')
            company = anchor if domain == domains[0] else await discover_async(domain)
            if (company.identifier != issuer or selected_client != client_id or
                    not isinstance(company.issuer_metadata, dict) or company.issuer_metadata.get('issuer') != issuer or
                    company.issuer_metadata.get('revocation_endpoint') != endpoint):
                raise ValueError('Selected issuer metadata does not match')
            if selected_authorize is not None:
                await _authorize_url(endpoint, selected_authorize)
            if stored.get('refresh_status') == 'revoked':
                if stored.get('issuer', issuer) != issuer:
                    raise ValueError('Selected credential issuer changed')
                selected.append((domain, path, stored, None))
                continue
            if (stored.get('domain', '').lower().rstrip('.') != domain or stored.get('issuer') != company.identifier
                    or stored.get('client_id') != client_id or stored.get('user_id') != await selected_pairwise(issuer)):
                raise ValueError('Selected credential identity does not match')
            tokens = _unpack(stored)
            if tokens.refresh_status not in ('ready', 'unknown') or not isinstance(tokens.refresh_token, str) or not tokens.refresh_token:
                raise ValueError('Selected credential cannot be revoked')
            selected.append((domain, path, stored, tokens))

        if any(tokens is not None for _, _, _, tokens in selected):
            flow = DeviceSignIn(anchor, client_id, signer, authorize_destination=authorize)
        failed = False
        for domain, path, stored, tokens in selected:
            if tokens is None:
                print(_display(domain) + ': already revoked locally')
                continue
            stored['refresh_status'] = 'unknown'
            _write(root, path, stored)
            try:
                await flow.revoke(tokens)
            except Exception:
                failed = True
                print(_display(domain) + ': revocation failed or outcome unknown; credential retained')
            finally:
                saved = {'refresh_status': 'revoked', 'issuer': issuer} if tokens.refresh_status == 'revoked' else _pack(tokens, domain)
                if tokens.refresh_status != 'revoked':
                    saved['access_expires_at'] = stored.get('access_expires_at')
                _write(root, path, saved)
            if tokens.refresh_status == 'revoked':
                print(_display(domain) + ': revocation accepted')
        print('Only selected credentials were processed; account-wide revocation is not confirmed.')
        if failed:
            raise ValueError('Some selected revocations failed')
    finally:
        if flow is not None:
            await flow.aclose()


async def run(action, domain, scopes, *, operation=None, api_index=0, port=None, same_account=()):
    if same_account:
        if action != 'disconnect':
            raise ValueError('Same-account selection requires disconnect')
        domains = list(dict.fromkeys(value.lower().rstrip('.') for value in (domain, *same_account)))
        if any(not value or len(value) > 253 or any(c in value for c in '/?#@:') or any(ord(c) < 33 or ord(c) == 127 for c in value) for value in domains):
            raise ValueError('Invalid selected domain')
        domain = domains[0]
    root, path = _state(domain)
    lock_fd = os.open(root / '.oauth.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(lock_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Credential lock is not private')
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if same_account:
            await _disconnect_selected(root, domains)
            return
        stored = _read(path)
        if action == 'status':
            print('Not connected' if stored is None else 'Credential status: ' + _display(stored['refresh_status']))
            return
        if action == 'forget':
            if stored is None:
                raise ValueError('No credential for this user and company')
            if input('Delete local credential without confirming remote revocation? Type FORGET: ') != 'FORGET':
                print('Local credential retained')
                return
            path.unlink()
            directory = os.open(root, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            print('Local credential deleted; remote revocation was not confirmed')
            return
        if action in ('sign-in', 'direct-sign-in') and stored is not None and stored['refresh_status'] != 'revoked':
            raise ValueError('A credential already exists; disconnect it first')
        if action not in ('sign-in', 'direct-sign-in') and (stored is None or stored['refresh_status'] == 'revoked'):
            raise ValueError('No credential for this user and company')
        client_id, signer, pairwise_user_id, authorize = _identity(domain, destinations_env='POPPY_AUTH_DESTINATIONS')
        company = await discover_async(domain)
        if stored is not None and stored['refresh_status'] != 'revoked' and stored['issuer'] != company.identifier:
            raise ValueError('Company issuer changed; existing credential retained')
        if action == 'direct-sign-in':
            await _direct_sign_in(company, client_id, signer, pairwise_user_id, authorize, root, path, domain, scopes, port)
            return
        flow = DeviceSignIn(company, client_id, signer, authorize_destination=authorize)
        try:
            if action == 'sign-in':
                details = await flow.start(scopes)
                print('Company:', _display(details['organization']), '(' + _display(details['domain']) + ')')
                print('Open:', _display(details['verification_uri']))
                print('Code:', _display(details['user_code']), flush=True)
                while True:
                    await asyncio.sleep(flow.poll_after)
                    try:
                        issued_at = time.time()
                        tokens = await flow.poll()
                        break
                    except OAuthError as exc:
                        if exc.code not in ('authorization_pending', 'slow_down', 'poll_too_early', 'retry_later'):
                            raise
                        if exc.retry_after:
                            await asyncio.sleep(exc.retry_after)
                tokens.bind_user(await pairwise_user_id(company.identifier))
                _write(root, path, _pack(tokens, domain, issued_at=issued_at))
                print('Connected')
            elif action == 'read':
                _, _, pairwise, api_authorize = _identity(domain, destinations_env='POPPY_API_DESTINATIONS')
                async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise,
                                            signer=signer, authorize_destination=api_authorize) as session:
                    if session.company.identifier != stored['issuer']:
                        raise ValueError('Company issuer changed; existing credential retained')
                    coverage = await session.task_coverage()
                    api = await ReadOnlyAPI.load(session, api_index=api_index, authorize_destination=api_authorize)
                    selected = next((item for item in api.account_operations() if item['operation_id'] == operation), None)
                    if selected is None:
                        raise ValueError('Account operation is not supported')
                    token = _unpack(stored)
                    selected_scopes = next((option for option in selected['scope_options'] if set(option) <= token.grant_scopes), None)
                    if selected_scopes is None:
                        raise ValueError('Account grant does not cover this operation')
                    resource = await api.resource_for(operation, authorize_destination=api_authorize)
                    details = json.dumps({'company': company.organization, 'coverage': coverage, 'operation': selected,
                                          'resource': resource, 'scopes': selected_scopes or sorted(token.grant_scopes)}, ensure_ascii=True)
                    if len(details) > 30000:
                        raise ValueError('Consent details are too large')
                    print('Review company, task coverage, operation, resource and scopes:', details)
                    parameters = json.loads(input('Parameters as a JSON object: '))
                    if input('Refresh this account token for this read? Type READ: ') != 'READ':
                        print('Read cancelled')
                        return
                    token.bind_user(session.user_id)
                    stored['refresh_status'] = 'unknown'
                    _write(root, path, stored)
                    refreshed = False
                    issued_at = time.time()
                    try:
                        token = await flow.refresh(token, scopes=selected_scopes or None, resource=resource)
                        refreshed = True
                    finally:
                        saved = _pack(token, domain, issued_at=issued_at if refreshed else None)
                        if not refreshed:
                            saved['access_expires_at'] = stored.get('access_expires_at')
                        _write(root, path, saved)
                    def approve(url):
                        if len(url) > 4000:
                            return False
                        print('Account data destination:', json.dumps(url, ensure_ascii=True))
                        return input('Send this signed-in read? Type SEND: ') == 'SEND'
                    response = await api.signed_in_get(operation, token, parameters,
                                                       authorize_account=approve, authorize_destination=api_authorize)
                    print('HTTP status:', response.status_code)
                    if getattr(response, 'auth_error', None):
                        print('Authentication error:', _display(response.auth_error))
                    if getattr(response, 'required_scope', None):
                        print('Required scope:', _display(response.required_scope))
                    print(json.dumps(response.data, ensure_ascii=True))
            else:
                tokens = _unpack(stored)
                stored['refresh_status'] = 'unknown'
                _write(root, path, stored)
                refreshed = False
                issued_at = time.time()
                try:
                    if action == 'refresh':
                        tokens = await flow.refresh(tokens)
                        refreshed = True
                    else:
                        await flow.revoke(tokens)
                finally:
                    saved = ({'refresh_status': 'revoked', 'issuer': tokens.issuer} if tokens.refresh_status == 'revoked'
                             else _pack(tokens, domain, issued_at=issued_at if refreshed else None))
                    if not refreshed and tokens.refresh_status != 'revoked':
                        saved['access_expires_at'] = stored.get('access_expires_at')
                    _write(root, path, saved)
                print('Refreshed' if action == 'refresh' else _display(domain) + ': revocation accepted for this credential; account-wide revocation is not confirmed')
        finally:
            await flow.aclose()
    finally:
        os.close(lock_fd)


def main():
    parser = argparse.ArgumentParser(description='Manage Poppy sign-in from a private operator terminal')
    parser.add_argument('action', choices=('sign-in', 'direct-sign-in', 'status', 'refresh', 'disconnect', 'forget', 'read'))
    parser.add_argument('domain')
    parser.add_argument('--scope', action='append', default=[])
    parser.add_argument('--operation')
    parser.add_argument('--api-index', type=int, default=0)
    parser.add_argument('--port', type=int)
    parser.add_argument('--same-account', action='append', default=[], metavar='DOMAIN', help='also disconnect this explicitly selected same-account domain')
    args = parser.parse_args()
    if not os.isatty(0) or not os.isatty(1):
        parser.error('Use a private interactive terminal')
    try:
        asyncio.run(run(args.action, args.domain, args.scope, operation=args.operation, api_index=args.api_index, port=args.port, same_account=args.same_account))
    except Exception as exc:
        print('Sign-in operation failed:', exc.code if isinstance(exc, OAuthError) else 'configuration or state error')
        raise SystemExit(1)
