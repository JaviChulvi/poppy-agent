"""Operator-only device authorization; never registered as an agent tool."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import secrets
import shlex
import stat
import tempfile
import time
import unicodedata

from cryptography.hazmat.primitives import serialization
from poppy_agent import DiscoveryError, discover_async, _assert_safe_url, _authorize_url, _fetch, _safe_client
from poppy_agent.oauth import DeviceSignIn, DirectSignIn, OAuthError, Tokens, _url, _scopes
from poppy_agent.openapi import ReadOnlyAPI
from poppy_agent.session import SignedOutSession
from .continuation import DirectConsoleError
from .host import _identity, _identity_ids, _private_state_dir
from .loopback import DirectLoopback


def _display(value):
    text = str(value)
    rendered = ''.join(f'\\u{ord(char):04x}' if unicodedata.category(char)[0] == 'C'
                       or unicodedata.category(char) in ('Zl', 'Zp') else char for char in text[:500])
    return rendered + ('...' if len(text) > 500 else '')


def _state(domain):
    root = _private_state_dir()
    user, client = _identity_ids()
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
            'offline_access_granted': bool(getattr(tokens, 'offline_access_granted', False)),
            'dpop_key': key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption()).decode() if key else None}


def _unpack(data):
    offline = data.get('offline_access_granted', False)
    if not isinstance(offline, bool):
        raise ValueError('Invalid offline_access_granted field')
    key = serialization.load_pem_private_key(data['dpop_key'].encode(), password=None) if data['dpop_key'] else None
    return Tokens(data['access_token'], data['token_type'], data['refresh_token'],
                  frozenset(data['scopes']), key, data['expires_in'], frozenset(data['grant_scopes']),
                  data['issuer'], data['client_id'], data['refresh_status'], resource=data.get('resource'),
                  user_id=data.get('user_id'), offline_access_granted=offline)


async def _direct_sign_in(company, client_id, signer, authorize, scopes, port):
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
        async def start_browser():
            details = await flow.start(scopes)
            await _assert_safe_url(details['authorization_url'])
            return details['authorization_url']
        if company.issuer_metadata.get('pushed_authorization_request_endpoint'):
            company_auth = company.document.get('auth')
            if isinstance(company_auth, dict) and company_auth.get('disabled') is True:
                raise OAuthError('sign_in_disabled')
            if 'authorization_code' not in company.issuer_metadata.get('grant_types_supported', []):
                raise OAuthError('direct_sign_in_unavailable')
            if not (_scopes(scopes) - {'offline_access'}):
                raise ValueError('At least one valid scope is required')
            listener.start = start_browser
        else:
            listener.authorization_url = await start_browser()
        async def complete(callback):
            issued_at = time.time()
            return await flow.finish(callback, provenance=browser_binding), issued_at
        listener.complete = complete
        print('Open this local URL in your own browser:', listener.launch_url, flush=True)
        await asyncio.wait_for(listener.launched, timeout=180)
        tokens, issued_at = await asyncio.wait_for(listener.callback, timeout=180)
        return tokens, issued_at
    finally:
        await listener.close()
        if flow is not None:
            await flow.aclose()


def _keep_cleanup(saved, previous):
    if previous and previous.get('cleanup_pending') is not None:
        saved['cleanup_pending'] = previous['cleanup_pending']
    if previous and previous.get('grant_instance') and saved.get('refresh_status') != 'revoked':
        saved['grant_instance'] = previous['grant_instance']
    return saved


async def _refresh_and_save(flow, token, stored, root, path, domain, *, scopes, resource):
    stored['refresh_status'] = 'unknown'
    _write(root, path, stored)
    refreshed = False
    issued_at = time.time()
    try:
        token = await flow.refresh(token, scopes=scopes, resource=resource)
        refreshed = True
        return token
    finally:
        saved = _pack(token, domain, issued_at=issued_at if refreshed else None)
        if not refreshed:
            saved['access_expires_at'] = stored.get('access_expires_at')
        _write(root, path, _keep_cleanup(saved, stored))


class _CleanupFailed(Exception):
    pass


async def _cleanup(root, path, stored, flow, domain, pairwise):
    old = stored.get('cleanup_pending')
    if old is None:
        raise ValueError('No pending cleanup')
    if (old.get('issuer') != flow.company.identifier or old.get('client_id') != flow.client_id
            or old.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')
            or old.get('user_id') != await pairwise(flow.company.identifier)):
        raise ValueError('Cleanup credential identity mismatch')
    if stored.get('refresh_token') and old.get('refresh_token') == stored['refresh_token']:
        stored.pop('cleanup_pending')
        _write(root, path, stored)
        print('Pending credential matches the current token; no revocation was sent')
        return
    role = old.get('cleanup_role', 'previous credential')
    print('Cleanup will revoke the', _display(role) + '; the issuer may also revoke related tokens.')
    token = _unpack(old)
    old['refresh_status'] = 'unknown'
    _write(root, path, stored)
    try:
        await flow.revoke(token)
    except Exception as exc:
        raise _CleanupFailed() from exc
    finally:
        if token.refresh_status == 'revoked':
            stored.pop('cleanup_pending')
        else:
            stored['cleanup_pending'] = _pack(token, old['domain'])
            if old.get('cleanup_role'):
                stored['cleanup_pending']['cleanup_role'] = old['cleanup_role']
        _write(root, path, stored)
    print('Pending credential revocation accepted; account-wide revocation is not confirmed')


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
            pending = stored.get('cleanup_pending')
            if pending is not None:
                if (not isinstance(pending, dict) or pending.get('issuer') != issuer or pending.get('client_id') != client_id
                        or pending.get('domain', '').lower().rstrip('.') != domain or pending.get('user_id') != await selected_pairwise(issuer)):
                    raise ValueError('Cleanup credential identity mismatch')
                _unpack(pending)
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

        if any(tokens is not None or stored.get('cleanup_pending') is not None for _, _, stored, tokens in selected):
            flow = DeviceSignIn(anchor, client_id, signer, authorize_destination=authorize)
        failed = False
        for domain, path, stored, tokens in selected:
            if stored.get('cleanup_pending') is not None:
                try:
                    await _cleanup(root, path, stored, flow, domain, pairwise)
                except _CleanupFailed:
                    failed = True
                    print(_display(domain) + ': pending credential cleanup failed; attempting current credential')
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
                _write(root, path, _keep_cleanup(saved, stored))
            if tokens.refresh_status == 'revoked':
                print(_display(domain) + ': revocation accepted')
        print('Only selected credentials were processed; account-wide revocation is not confirmed.')
        if failed:
            raise ValueError('Some selected revocations failed')
    finally:
        if flow is not None:
            await flow.aclose()


async def run(action, domain, scopes, *, operation=None, api_index=0, port=None, same_account=(), replace=False, reference=None, complete=False, send_follow_up=False, direct=None):
    if direct and (action != 'continue-conversation' or complete or send_follow_up or not reference):
        raise ValueError('Direct action requires a continuation reference and cannot be combined with another action')
    if direct not in (None, 'open', 'read', 'send', 'close'):
        raise ValueError('Invalid direct action')
    if send_follow_up and (action != 'continue-conversation' or complete):
        raise ValueError('Follow-up requires a conversation continuation')
    if replace and (action not in ('sign-in', 'direct-sign-in') or same_account):
        raise ValueError('Replacement requires a sign-in action')
    if reference and action not in ('sign-in', 'direct-sign-in', 'continue-conversation', 'direct-conversation'):
        raise ValueError('Reference is not valid for this action')
    if replace or (reference and action in ('sign-in', 'direct-sign-in')):
        desired = _scopes(scopes)
    if same_account:
        if action != 'disconnect':
            raise ValueError('Same-account selection requires disconnect')
        domains = list(dict.fromkeys(value.lower().rstrip('.') for value in (domain, *same_account)))
        if any(not value or len(value) > 253 or any(c in value for c in '/?#@:') or any(ord(c) < 33 or ord(c) == 127 for c in value) for value in domains):
            raise ValueError('Invalid selected domain')
        domain = domains[0]
    root, path = _state(domain)
    if action == 'direct-conversation':
        from .direct import run_direct
        await run_direct(domain, reference)
        return
    if action == 'continue-conversation':
        await _continue_conversation(root, path, domain, reference, complete, send_follow_up, direct)
        return
    if action == 'feedback':
        await _feedback(root, domain)
        return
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
        fresh_receipt = fresh_snapshot = None
        if reference and action in ('sign-in', 'direct-sign-in'):
            from .continuation import claim, _signed_out_checkpoint
            with claim(domain, reference) as current:
                fresh_receipt = current.data
            checkpoint = fresh_receipt.get('checkpoint')
            authorization = fresh_receipt.get('authorization')
            if (not _signed_out_checkpoint(domain, checkpoint)
                    or not isinstance(authorization, dict)
                    or not isinstance(authorization.get('event_id'), str) or not authorization['event_id']
                    or not isinstance(authorization.get('error'), str) or not authorization['error']
                    or authorization['error'] == 'insufficient_scope'
                    or not isinstance(authorization.get('task'), str) or not authorization['task']
                    or not isinstance(authorization.get('scope'), str)):
                raise ValueError('A matching unbound authorization event is required')
            fresh_required = _scopes(authorization['scope'].split())
            prior_scopes = _unpack(stored).grant_scopes if replace and stored is not None else frozenset()
            if not fresh_required <= desired or not desired <= fresh_required | prior_scopes:
                raise ValueError('Requested scopes must cover the event and may retain only prior grant scopes')
            fresh_snapshot = json.dumps(fresh_receipt, sort_keys=True, ensure_ascii=True)
        if action == 'status':
            print('Not connected' if stored is None else 'Credential status: ' + _display(stored['refresh_status']))
            if stored and stored.get('refresh_status') == 'unknown':
                print('Refresh outcome is unknown. Run disconnect with the same domain, then status. If revocation cannot be confirmed, contact the company; forget only deletes local state.')
            if stored and stored.get('cleanup_pending') is not None:
                print('Pending cleanup:', _display(stored['cleanup_pending'].get('cleanup_role', 'previous credential')))
            return
        if action == 'forget':
            if stored is None:
                raise ValueError('No credential for this user and company')
            if input('Delete local credential and any pending cleanup without confirming remote revocation? Type FORGET: ') != 'FORGET':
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
        if action in ('sign-in', 'direct-sign-in') and stored is not None and stored.get('cleanup_pending') is not None:
            raise ValueError('Clean up the pending credential first')
        if replace and (stored is None or stored.get('refresh_status') != 'ready'):
            raise ValueError('A ready credential is required for replacement')
        if not replace and action in ('sign-in', 'direct-sign-in') and stored is not None and stored['refresh_status'] != 'revoked':
            print('A credential is already connected. To request a different full set of scopes, use sign-in --replace with explicit --scope values.')
            raise ValueError('A credential already exists; disconnect it first')
        if action not in ('sign-in', 'direct-sign-in', 'cleanup') and (stored is None or (stored['refresh_status'] == 'revoked' and not (action == 'disconnect' and stored.get('cleanup_pending') is not None))):
            raise ValueError('No credential for this user and company')
        if action == 'cleanup' and (stored is None or stored.get('cleanup_pending') is None):
            raise ValueError('No pending cleanup')
        client_id, signer, pairwise_user_id, authorize = _identity(domain, destinations_env='POPPY_AUTH_DESTINATIONS')
        company = await discover_async(domain)
        if fresh_receipt is not None:
            checkpoint = fresh_receipt['checkpoint']
            if (checkpoint['issuer'] != company.identifier or checkpoint['client_id'] != client_id
                    or checkpoint['user_id'] != await pairwise_user_id(company.identifier)):
                raise ValueError('Continuation identity does not match the company')
        if stored is not None and stored['refresh_status'] != 'revoked' and stored['issuer'] != company.identifier:
            raise ValueError('Company issuer changed; existing credential retained')
        if replace:
            if (stored.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.') or stored.get('client_id') != client_id
                    or stored.get('issuer') != company.identifier or stored.get('user_id') != await pairwise_user_id(company.identifier)):
                raise ValueError('Existing credential identity does not match')
            old = _unpack(stored)
            if not isinstance(old.refresh_token, str) or not old.refresh_token:
                raise ValueError('Existing credential has no refresh token')
            print('Current granted scopes:', ', '.join(_display(scope) for scope in sorted(old.grant_scopes)))
            print('Desired full scopes:', ', '.join(_display(scope) for scope in sorted(desired)))
            print('Scopes not requested:', ', '.join(_display(scope) for scope in sorted(old.grant_scopes - desired)) or '(none)')
            print('After saving the new grant, the previous token will be revoked; the issuer may revoke related tokens too.')
            if input('Confirm sign-in to the same merchant account. Type SAME ACCOUNT: ') != 'SAME ACCOUNT':
                print('Replacement cancelled; existing credential retained')
                return
        flow = DeviceSignIn(company, client_id, signer, authorize_destination=authorize)
        try:
            if action == 'cleanup':
                await _cleanup(root, path, stored, flow, domain, pairwise_user_id)
            elif action in ('sign-in', 'direct-sign-in'):
                if action == 'direct-sign-in':
                    result = await _direct_sign_in(company, client_id, signer, authorize, scopes, port)
                    if result is None:
                        return
                    tokens, issued_at = result
                else:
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
                if tokens.issuer != company.identifier or tokens.client_id != client_id:
                    raise ValueError('New credential identity mismatch')
                missing = (fresh_required - (tokens.grant_scopes & tokens.scopes)) if fresh_receipt is not None else frozenset()
                if fresh_receipt is not None and (not isinstance(tokens.refresh_token, str) or not tokens.refresh_token):
                    print('The sign-in returned no refresh token. The existing credential was retained, if any; its issuer status is unconfirmed. Repeat the same sign-in command.')
                    return
                saved = _pack(tokens, domain, issued_at=issued_at)
                saved['grant_instance'] = secrets.token_urlsafe(24)
                if fresh_receipt is not None and missing and replace and tokens.refresh_token != old.refresh_token:
                    saved['cleanup_role'] = 'insufficient replacement'
                    stored['cleanup_pending'] = saved
                    _write(root, path, stored)
                    print('The new credential lacks requested scopes:', ', '.join(_display(scope) for scope in sorted(missing)))
                    print('The previous credential remains stored; its issuer status is unconfirmed. Cleanup will revoke the insufficient replacement and may affect related tokens. Run cleanup before retrying sign-in.')
                    return
                if replace and tokens.refresh_token != old.refresh_token:
                    saved['cleanup_pending'] = stored
                _write(root, path, saved)
                print('Replacement saved' if replace else 'Connected')
                association_failed = False
                if fresh_receipt is not None:
                    if missing:
                        print('The new credential lacks requested scopes:', ', '.join(_display(scope) for scope in sorted(missing)))
                        print('The new grant was saved. Use sign-in --replace with this reference and the required scopes.')
                    else:
                        try:
                            with claim(domain, reference) as current:
                                if json.dumps(current.data, sort_keys=True, ensure_ascii=True) != fresh_snapshot:
                                    raise ValueError('Continuation changed')
                                current.data['fresh_authorization'] = {'event_id': authorization['event_id'],
                                                                       'grant_instance': saved['grant_instance']}
                                current.update(current.data)
                        except ValueError:
                            association_failed = True
                cleanup_failed = False
                if replace:
                    print('Granted scopes:', ', '.join(_display(scope) for scope in sorted(tokens.grant_scopes)))
                    if saved.get('cleanup_pending') is not None:
                        try:
                            await _cleanup(root, path, saved, flow, domain, pairwise_user_id)
                        except Exception:
                            cleanup_failed = True
                            if not association_failed:
                                print('Replacement is saved locally; credential cleanup remains pending. Run cleanup for this domain. The issuer may have affected the new grant.')
                                raise
                if association_failed:
                    status = 'Previous credential cleanup remains pending; run cleanup.' if cleanup_failed else 'No credential cleanup remains pending.'
                    raise DirectConsoleError('The new grant was saved, but no continuation receipt was authorized. ' + status + ' Obtain a fresh continuation if possible.')
            elif action == 'mcp-read':
                from poppy_agent.mcp import MCPClient
                from .mcp import _bound_tools
                required = _scopes(scopes)
                if not required:
                    raise ValueError('Explicit scopes are required')
                token = _unpack(stored)
                if (stored.get('refresh_status') != 'ready' or not required <= token.grant_scopes
                        or stored.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')
                        or token.client_id != client_id or token.user_id != await pairwise_user_id(company.identifier)):
                    raise ValueError('A matching ready grant covering these scopes is required')
                if isinstance(api_index, bool) or not isinstance(api_index, int) or not 0 <= api_index < 20:
                    raise ValueError('Invalid MCP API index')
                _, _, pairwise, api_authorize = _identity(domain, destinations_env='POPPY_API_DESTINATIONS')
                async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise,
                                            signer=signer, authorize_destination=api_authorize) as session:
                    if session.company.identifier != stored['issuer']:
                        raise ValueError('Company issuer changed')
                    coverage = await session.task_coverage()
                    apis = [a for a in session.company.document.get('apis', []) if isinstance(a, dict) and a.get('type') == 'mcp']
                    if api_index >= len(apis):
                        raise ValueError('MCP API not advertised')
                    endpoint = apis[api_index]['url']
                    policy_host = getattr(session, 'company_host', session.domain)
                    allowed = [name for name in _bound_tools(policy_host, endpoint) if isinstance(name, str) and name]
                    print('Locally allowed tools:', json.dumps(allowed, ensure_ascii=True))
                    if not allowed:
                        print('No tools are locally bound to this endpoint; no account token was refreshed.')
                        return
                    selected_tool = input('Exact locally bound tool name (empty to stop): ')
                    if not selected_tool:
                        return
                    if selected_tool not in allowed:
                        raise ValueError('Tool is not locally bound')
                    def approve_tool(url, name, arguments):
                        if url != endpoint or name != selected_tool or name not in _bound_tools(policy_host, url):
                            return False
                        print('Exact tool call:', json.dumps({'endpoint': url, 'tool': name, 'arguments': arguments}, ensure_ascii=True))
                        return input('Send this read-only tool call? Type SEND: ') == 'SEND'
                    mcp = MCPClient(session, endpoint, authorize_tool=approve_tool)
                    resource = await mcp.account_resource()
                    print('Review company, task coverage, endpoint, resource and scopes:', json.dumps(
                        {'company': company.organization, 'coverage': coverage, 'endpoint': endpoint,
                         'resource': resource, 'scopes': sorted(required)}, ensure_ascii=True))
                    if input('Approve token refresh and this account-bound MCP session (connect, list, selected call after separate approval, and terminate) for this endpoint and scopes? Type READ: ') != 'READ':
                        print('Read cancelled')
                        return
                    token.bind_user(session.user_id)
                    token = await _refresh_and_save(flow, token, stored, root, path, domain,
                                                    scopes=sorted(required), resource=resource)
                    if token.scopes != required:
                        raise ValueError('Refreshed token scopes changed; no account request was sent')
                    def approve_account(method, url, approved_scopes):
                        return method in ('POST', 'DELETE') and url == endpoint and approved_scopes == required
                    await mcp.attach_account(token, required_scopes=required, authorize_account=approve_account)
                    try:
                        await mcp.connect()
                        cursor = None
                        seen_cursors = set()
                        selected = None
                        for _ in range(10):
                            page = await mcp.list_tools(cursor=cursor)
                            selected = next((tool for tool in page['tools'] if tool['name'] == selected_tool), None)
                            if selected:
                                break
                            cursor = page.get('next_cursor')
                            if not cursor:
                                break
                            if cursor in seen_cursors:
                                raise ValueError('MCP tool pagination repeated a cursor')
                            seen_cursors.add(cursor)
                        if selected is None:
                            raise ValueError('Locally bound tool not found in the first 10 pages')
                        print('Selected MCP tool:', json.dumps(selected, ensure_ascii=True))
                        arguments = json.loads(input('Tool arguments as a JSON object: '))
                        result = await mcp.call_tool(selected_tool, arguments)
                        print('MCP result:', json.dumps(result, ensure_ascii=True))
                    finally:
                        try:
                            await mcp.close()
                        finally:
                            await mcp.release_local()
                            await mcp.detach_account()
            elif action == 'read':
                token = _unpack(stored)
                if (stored.get('refresh_status') != 'ready'
                        or stored.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')
                        or token.client_id != client_id
                        or (token.user_id is not None and (not callable(pairwise_user_id) or token.user_id != await pairwise_user_id(company.identifier)))):
                    raise ValueError('A matching ready grant is required')
                _, _, pairwise, api_authorize = _identity(domain, destinations_env='POPPY_API_DESTINATIONS')
                async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise,
                                            signer=signer, authorize_destination=api_authorize) as session:
                    if session.company.identifier != stored['issuer']:
                        raise ValueError('Company issuer changed; existing credential retained')
                    coverage = await session.task_coverage()
                    api = await ReadOnlyAPI.load(session, api_index=api_index, authorize_destination=api_authorize)
                    selected = next((item for item in api.account_operations() if item['operation_id'] == operation), None)
                    challenge = False
                    if selected is None:
                        selected = next((item for item in api.operations() if item['operation_id'] == operation
                                         and item.get('challenge_account_read_supported') is True), None)
                        if selected is None:
                            raise ValueError('Account operation is not supported')
                        challenge = True
                    selected_scopes = (sorted(token.scopes) if challenge and token.scopes and token.scopes <= token.grant_scopes
                                       else None) if challenge else next((option for option in selected['scope_options'] if set(option) <= token.grant_scopes), None)
                    if selected_scopes is None:
                        if challenge:
                            raise ValueError('A previously approved scope-limited token is required for this read')
                        print('Current granted scopes:', ', '.join(_display(scope) for scope in sorted(token.grant_scopes)))
                        if selected['scope_options']:
                            print('One required scope alternative:', ', '.join(_display(scope) for scope in selected['scope_options'][0][:20]))
                        print('To request a different full set, use sign-in --replace with explicit --scope values; no account read was sent.')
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
                    token = await _refresh_and_save(flow, token, stored, root, path, domain,
                                                    scopes=selected_scopes or None, resource=resource)
                    if challenge and token.scopes != frozenset(selected_scopes):
                        raise ValueError('Refreshed token scopes changed; no account read was sent')
                    def approve(url, challenge_scopes=None):
                        if len(url) > 4000:
                            return False
                        print('Account data destination:', json.dumps(url, ensure_ascii=True))
                        if challenge_scopes is not None:
                            print('Challenge scopes:', json.dumps(sorted(challenge_scopes), ensure_ascii=True))
                        return input('Send this signed-in read? Type SEND: ') == 'SEND'
                    read = api.challenge_signed_in_get if challenge else api.signed_in_get
                    response = await read(operation, token, parameters,
                                          authorize_account=approve, authorize_destination=api_authorize)
                    print('HTTP status:', response.status_code)
                    if getattr(response, 'auth_error', None):
                        print('Authentication error:', _display(response.auth_error))
                    if getattr(response, 'required_scope', None):
                        print('Required scope:', _display(response.required_scope))
                    print(json.dumps(response.data, ensure_ascii=True))
            else:
                cleanup_failed = False
                if action == 'disconnect' and stored.get('cleanup_pending') is not None:
                    pending = stored['cleanup_pending']
                    if (pending.get('issuer') != company.identifier or pending.get('client_id') != client_id
                            or pending.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')
                            or pending.get('user_id') != await pairwise_user_id(company.identifier)):
                        raise ValueError('Cleanup credential identity mismatch')
                    _unpack(pending)
                    try:
                        await _cleanup(root, path, stored, flow, domain, pairwise_user_id)
                    except _CleanupFailed:
                        cleanup_failed = True
                        print('Pending credential cleanup failed; attempting current credential')
                    if stored['refresh_status'] == 'revoked':
                        print(_display(domain) + ': current credential was already revoked locally')
                        if cleanup_failed:
                            raise ValueError('Pending credential cleanup failed')
                        return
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
                    _write(root, path, _keep_cleanup(saved, stored))
                print('Refreshed' if action == 'refresh' else _display(domain) + ': revocation accepted for this credential; account-wide revocation is not confirmed')
                if cleanup_failed:
                    raise ValueError('Pending credential cleanup failed')
        finally:
            await flow.aclose()
    finally:
        os.close(lock_fd)


def _show_sign_in_guidance(company, domain, scopes, *, replace=False, reference=None):
    from . import _sign_in_capabilities
    capabilities = _sign_in_capabilities(company)
    if capabilities['sign_in_disabled']:
        print('The company has disabled sign-in; no sign-in command is available.')
        return False
    suffix = (' --replace' if replace else '') + (' --reference ' + shlex.quote(reference) if reference else '') + ''.join(' --scope ' + shlex.quote(s) for s in sorted(scopes))
    shown = False
    if capabilities['direct']['enabled'] is True:
        print('Private browser sign-in:', 'poppy-hermes-auth direct-sign-in ' + shlex.quote(domain) + ' --port PORT' + suffix)
        print('Replace PORT with the registered loopback listener port; use a trusted tunnel for a remote host.')
        shown = True
    if capabilities['device']['enabled'] is True:
        print('Private device sign-in:', 'poppy-hermes-auth sign-in ' + shlex.quote(domain) + suffix)
        shown = True
    if replace and shown:
        print('Supply the complete desired scope set; scopes omitted from this example may be discarded.')
    if not shown:
        print('No supported sign-in flow is verified in the company metadata.')
    return shown


async def _continue_conversation(root, path, domain, reference, complete, send_follow_up=False, direct=None):
    lock_fd = os.open(root / '.oauth.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(lock_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Credential lock is not private')
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        await _continue_locked(root, path, domain, reference, complete, lock_fd, send_follow_up, direct)
    finally:
        os.close(lock_fd)


async def _continue_locked(root, path, domain, reference, complete, lock_fd, send_follow_up=False, direct=None):
    from poppy_agent.conversation import ProtocolError, RetryLater, SignedOutConversation
    from .continuation import claim

    if not reference:
        raise ValueError('A continuation reference is required')
    with claim(domain, reference) as receipt:
        if direct:
            child = receipt.data.get('direct')
            retry_open = isinstance(child, dict) and child.get('status') == 'opening'
            if (direct == 'open' and not retry_open
                    and (not receipt.data.get('follow_up_ready') or receipt.data.get('follow_up_pending')
                         or receipt.data.get('closed_observed'))):
                raise DirectConsoleError('A completed, open parent read is required before opening a direct conversation.')
            from .account_direct import run_account_direct
            await run_account_direct(domain, direct, receipt, root, path, lock_fd)
            return
        snapshot = json.dumps(receipt.data, sort_keys=True, ensure_ascii=True)
        def recheck():
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            with claim(domain, reference) as current:
                if json.dumps(current.data, sort_keys=True, ensure_ascii=True) != snapshot:
                    raise ValueError('Continuation changed during review')
                return current
        child = receipt.data.get('direct')
        child_unsettled = child is not None and (not isinstance(child, dict) or (child.get('status') != 'closed_confirmed' or child.get('parent_settled') is not True or child.get('intent')))
        if (complete or send_follow_up) and (child_unsettled or receipt.expired):
            raise DirectConsoleError('The direct conversation must be settled and followed by a complete parent read before this action.')
        if complete:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            if input('Delete this local continuation reference? Type DELETE: ') == 'DELETE':
                receipt = recheck()
                receipt.consume()
                print('Local reference deleted; the company conversation was not closed.')
            return
        data = receipt.data
        if data.get('retry_at', 0) > time.time():
            raise DirectConsoleError('The company asked this conversation to wait. Try the private read again after the retry interval.')
        if send_follow_up and data.get('follow_up_pending'):
            raise DirectConsoleError('A previous follow-up is unresolved. Do not resend; continue with a private read to check for its message.')
        if send_follow_up and (not data.get('follow_up_ready') or data.get('closed_observed')
                               or not data['checkpoint'].get('account_key')):
            raise DirectConsoleError('Follow-up requires a completed, open account read. Continue with a private read first.')
        if send_follow_up and (not os.isatty(0) or not os.isatty(1)):
            raise ValueError('Follow-up requires a private interactive terminal')
        authorization = data['authorization']
        required = _scopes(authorization['scope'].split())
        client_id, signer, pairwise, conversation_authorize = _identity(domain)
        _, _, _, auth_authorize = _identity(domain, destinations_env='POPPY_AUTH_DESTINATIONS')
        async with SignedOutConversation(domain, client_id=client_id, pairwise_user_id=pairwise,
                                         signer=signer, authorize_destination=conversation_authorize) as conversation:
            conversation.resume_checkpoint(data['checkpoint'])
            coverage = await conversation.task_coverage()
            resource = await conversation.account_resource()
            target = conversation.endpoint.rstrip('/') + '/' + conversation.conversation_id + '/events'
            from . import _normalize_scope_hints
            company_auth = getattr(conversation.company, 'document', {}).get('auth', {})
            descriptions = company_auth.get('scopes', {}) if isinstance(company_auth, dict) else {}
            hints = company_auth.get('scope_hints', {}) if isinstance(company_auth, dict) else {}
            selected_hints = {s: hints[s] for s in required if isinstance(hints, dict) and s in hints}
            normalized_hints, _ = _normalize_scope_hints(selected_hints, limit=len(selected_hints) or 1, max_scope_length=None)
            details = {'company': conversation.company.organization, 'task': authorization.get('task'),
                       'required_scopes': sorted(required),
                       'scope_descriptions': {s: descriptions[s] for s in required if isinstance(descriptions, dict) and s in descriptions},
                       'scope_hints': normalized_hints or {},
                       'coverage': coverage, 'resource': resource, 'method': 'GET', 'destination': target,
                       'result_audience': 'private operator terminal'}
            stored = _read(path)
            bound = data['checkpoint'].get('account_key')
            fresh = authorization.get('error') != 'insufficient_scope'
            if fresh and stored is not None and stored.get('cleanup_pending') is not None:
                print('Credential cleanup is pending. Run cleanup for this domain before continuing.')
                return
            if stored is not None and stored.get('refresh_status') == 'unknown':
                print('The stored credential has an unknown refresh outcome. In this private terminal, run poppy-hermes-auth disconnect DOMAIN using the same domain, then status DOMAIN. If revocation cannot be confirmed, contact the company; forget only removes local state and does not revoke access.')
                return
            if stored is None or stored.get('refresh_status') != 'ready':
                if bound:
                    print('The bound account grant is unavailable; a new grant cannot be verified as the same merchant account for this conversation.')
                    return
                print('A ready account grant is required.')
                available = _show_sign_in_guidance(conversation.company, domain, required,
                                                   reference=reference if fresh else None)
                if available:
                    print('Then repeat this continuation with the same reference.')
                return
            if (stored.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')
                    or stored.get('issuer') != conversation.issuer or stored.get('client_id') != client_id
                    or stored.get('user_id') != conversation.user_id):
                raise ValueError('Credential identity does not match the conversation')
            token = _unpack(stored)
            selected_grant = stored.get('grant_instance')
            if bound and (not selected_grant or selected_grant != bound):
                raise ValueError('This conversation is bound to a different local grant')
            if fresh:
                proof = data.get('fresh_authorization')
                if (not isinstance(authorization.get('event_id'), str) or not authorization['event_id']
                        or not isinstance(proof, dict) or not selected_grant
                        or proof != {'event_id': authorization['event_id'], 'grant_instance': selected_grant}):
                    if bound:
                        print('The bound account grant cannot be replaced without verified merchant account continuity.')
                        return
                    print('This authorization requires a fresh sign-in for this event.')
                    _show_sign_in_guidance(conversation.company, domain, required, replace=True, reference=reference)
                    return
            if not selected_grant:
                selected_grant = secrets.token_urlsafe(24)
                stored['grant_instance'] = selected_grant
                _write(root, path, stored)
            if not required <= token.grant_scopes:
                if bound:
                    print('The bound grant lacks required scopes. A replacement grant cannot be verified as the same merchant account for this conversation.')
                else:
                    print('The existing grant lacks required scopes.')
                    _show_sign_in_guidance(conversation.company, domain, required, replace=True)
                return
            message_id = draft = payload = None
            if send_follow_up:
                from urllib.parse import urlencode
                from .direct import _words
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                print('Paste a NEW, unchanged message drafted by your personal agent. You will review and approve it before it is sent.')
                draft = _words()
                receipt = recheck()
                original_task = authorization.get('task')
                if (not draft.strip() or isinstance(original_task, str) and draft.rstrip('\n') == original_task.rstrip('\n')
                        or len(draft) > 10000
                        or any((ord(c) < 32 and c not in '\n\t') or ord(c) == 127 for c in draft)):
                    raise ValueError('Invalid follow-up message')
                message_id = secrets.token_urlsafe(24)
                message = {'author': {'type': 'agent'}, 'text': draft}
                if conversation.cursor:
                    message['as_of_cursor'] = conversation.cursor
                payload = {'id': message_id, 'message': message}
                query = {'wait': 10}
                if conversation.cursor:
                    query['cursor'] = conversation.cursor
                target = conversation.endpoint.rstrip('/') + '/' + conversation.conversation_id + '/messages'
                details.update(method='POST', destination=target + '?' + urlencode(query), payload=payload)
            rendered = json.dumps(details, ensure_ascii=True)
            if len(rendered) > 30000:
                raise ValueError('Continuation review is too large')
            print('Review the company, original task, exclusions, account scopes and destination:', rendered)
            if send_follow_up:
                print('Confirm that your personal agent drafted this unchanged message. It will be sent as agent-authored to the existing account conversation.')
            else:
                print('This reads the existing conversation without resending the original message. '
                      'The first signed-in request may bind it to the selected merchant account.')
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            prompt = 'Approve this exact account message? Type SEND: ' if send_follow_up else 'Approve these scopes and this private account read? Type READ: '
            if input(prompt) != ('SEND' if send_follow_up else 'READ'):
                print('Continuation cancelled; no account request was sent.')
                return
            receipt = recheck()
            data = receipt.data
            conversation.approve_task_coverage(lambda _: True, task=draft if send_follow_up else authorization.get('task'))
            stored = _read(path)
            if (not stored or stored.get('refresh_status') != 'ready'
                    or (fresh and stored.get('cleanup_pending') is not None)
                    or stored.get('grant_instance') != selected_grant
                    or stored.get('issuer') != conversation.issuer or stored.get('client_id') != client_id
                    or stored.get('user_id') != conversation.user_id
                    or stored.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')):
                raise ValueError('Account grant changed during review')
            token = _unpack(stored)
            if not required <= token.grant_scopes:
                raise ValueError('Account grant scopes changed during review')
            grant = selected_grant
            if data.get('follow_up_ready'):
                data['follow_up_ready'] = False
                receipt.update(data)
            flow = DeviceSignIn(conversation.company, client_id, signer, authorize_destination=auth_authorize)
            try:
                token = await _refresh_and_save(flow, token, stored, root, path, domain,
                                                scopes=sorted(required), resource=resource)
                if token.resource != resource or not required <= token.scopes:
                    raise ValueError('Refreshed token does not cover the approved request')
                data['checkpoint']['account_key'] = grant
                receipt.update(data)
                reviewed_sid = conversation.sid
                reviewed_cursor = conversation.cursor
                approved_target = details['destination']
                def approve(method, url, body):
                    from urllib.parse import parse_qsl, urlsplit
                    requested, expected = urlsplit(url), urlsplit(approved_target)
                    if send_follow_up:
                        return (method == 'POST' and requested == expected and body == payload
                                and conversation.sid == reviewed_sid and conversation.cursor == reviewed_cursor)
                    query = [('wait', '10')]
                    if reviewed_cursor:
                        query.append(('cursor', reviewed_cursor))
                    return (method == 'GET' and body is None and requested.scheme == expected.scheme
                            and requested.netloc == expected.netloc and requested.path == expected.path
                            and sorted(parse_qsl(requested.query, keep_blank_values=True)) == sorted(query)
                            and conversation.sid == reviewed_sid)
                await conversation.attach_account(token, account_key=grant, required_scopes=required,
                                                  authorize_account=approve)
                if send_follow_up:
                    data['follow_up_pending'] = {'id': message_id}
                    data['follow_up_ready'] = False
                    receipt.update(data)
                try:
                    page = (await conversation.send(draft, wait=10, message_id=message_id) if send_follow_up
                            else await conversation.read_events(wait=10, allow_cursor_replay=False))
                except BaseException as exc:
                    if isinstance(exc, RetryLater):
                        if send_follow_up:
                            data.pop('follow_up_pending', None)
                        if exc.retry_after is not None:
                            data['retry_at'] = time.time() + exc.retry_after
                        receipt.update(data)
                        delay = f' after {exc.retry_after} seconds' if exc.retry_after is not None else ' later'
                        raise DirectConsoleError('The company rate-limited this request. Repeat the private read' + delay + '.') from None
                    if send_follow_up:
                        if isinstance(exc, ProtocolError):
                            data.pop('follow_up_pending', None)
                            receipt.update(data)
                            print('The company refused the follow-up. Continue with a private read before trying another message.', flush=True)
                        else:
                            print('The follow-up outcome was not confirmed. Do not resend; continue with a private read to check for its message.', flush=True)
                    elif isinstance(exc, ProtocolError) and exc.code == 'cursor_expired':
                        print('The company no longer accepts this cursor. No earlier history was fetched; new review is required.')
                    raise
                output = json.dumps(page.model_dump(mode='json', exclude_none=True), ensure_ascii=True)
                # The SDK bounds wire pages to 1 MiB. Allow JSON escaping for terminal display.
                if len(output) > 7 * 1024 * 1024:
                    raise ValueError('Conversation response is too large to display safely')
                print('Private conversation result:', output, flush=True)
                requests = [event for event in getattr(page, 'events', []) if event.get('type') == 'authorization']
                if requests and data.pop('fresh_authorization', None) is not None:
                    receipt.update(data)
                if len(requests) > 1:
                    print('Multiple authorization requests need review; the previous cursor was retained.')
                    return
                if requests:
                    event = requests[0]
                    _scopes(event['scope'].split())
                    if not isinstance(event.get('error'), str) or not isinstance(event.get('id'), str):
                        raise ValueError('Invalid account authorization event')
                    data['authorization'] = {**authorization, 'scope': event['scope'],
                                             'error': event['error'], 'event_id': event['id']}
                child = data.get('direct')
                if isinstance(child, dict):
                    for event in getattr(page, 'events', []):
                        if (event.get('type') == 'direct_closed' and child.get('child_id')
                                and event.get('conversation_id') == child['child_id']
                                and child.get('status') in ('opening', 'open', 'closing')):
                            child['status'] = 'draining'
                    if (child.get('status') == 'closed_confirmed' and not child.get('intent') and not requests
                            and not getattr(page, 'working', False) and not getattr(page, 'has_more', False)):
                        child['parent_settled'] = True
                conversation.acknowledge_events()
                data['checkpoint'] = conversation.export_checkpoint()
                pending = data.get('follow_up_pending') or {}
                confirmed = any(event.get('type') == 'message'
                                and isinstance(event.get('message'), dict)
                                and event['message'].get('id') == pending.get('id')
                                and event['message'].get('role') == 'user'
                                and event['message'].get('author', {}).get('type') == 'agent'
                                for event in getattr(page, 'events', []))
                if send_follow_up or confirmed:
                    data.pop('follow_up_pending', None)
                if getattr(page, 'closed', False):
                    data['closed_observed'] = True
                elif not getattr(page, 'has_more', False):
                    data.pop('closed_observed', None)
                data['follow_up_ready'] = not (requests or data.get('closed_observed')
                                                or getattr(page, 'working', False) or getattr(page, 'has_more', False))
                receipt.update(data)
                if (getattr(page, 'closed', False) and not (getattr(page, 'working', False) or getattr(page, 'has_more', False))
                        and (data.get('direct') is None or (isinstance(data['direct'], dict) and data['direct'].get('status') == 'closed_confirmed' and data['direct'].get('parent_settled') is True and not data['direct'].get('intent')))):
                    receipt.consume()
                    print('The company reports this conversation closed.')
                elif requests:
                    print('The company requested authorization; a new scope review is required before another read.')
                elif getattr(page, 'working', False) or getattr(page, 'has_more', False):
                    print('The company reply is incomplete; repeat with the same reference to continue reading.')
                else:
                    print('The reference remains available for another private read until it expires.')
                    if data['follow_up_ready'] and not data.get('follow_up_pending'):
                        print('To review an agent-authored follow-up, repeat with --send-follow-up.')
            finally:
                await flow.aclose()


async def _feedback(root, domain):
    from poppy_agent import FeedbackNotSent, FeedbackOutcomeUnknown
    from poppy_agent.conversation import ProtocolError, RetryLater

    reference = input('Stable local task reference (reuse for this unmet task): ').strip()
    if not reference or len(reference) > 200 or any(ord(c) < 32 or ord(c) == 127 for c in reference):
        raise ValueError('Invalid task reference')
    user, client = _identity_ids()
    key = hashlib.sha256(json.dumps([domain.lower().rstrip('.'), user, client, reference], ensure_ascii=True).encode()).hexdigest()
    marker = root / ('feedback-' + key + '.json')
    if os.path.lexists(marker):
        print('This task reference is already reserved; a prior report may have been sent. Do not resend.')
        return
    print('Use generic, nonidentifying text. Do not include names, account details or secrets.')
    task = input('Unmet task: ')
    description = input('Description of what was missing: ')
    client_id, signer, pairwise, authorize = _identity(domain, destinations_env='POPPY_FEEDBACK_DESTINATIONS')
    async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise,
                                signer=signer, authorize_destination=authorize) as session:
        coverage = await session.task_coverage()
        task_key = ' '.join(task.casefold().split())
        excluded = next((item for item in (coverage or {}).get('excluded_tasks', [])
                         if ' '.join(item['task'].casefold().split()) == task_key), None)
        if excluded is not None:
            print('The company explicitly excludes this task; no report was sent.')
            if isinstance(excluded.get('alternative'), dict):
                _show_feedback_alternative(excluded['alternative'])
            return
        if not isinstance(coverage, dict) or not isinstance(coverage.get('feedback'), dict):
            print('The company does not advertise a feedback endpoint; no report was sent.')
            return
        cancelled = False
        reserved = False
        def approve(endpoint, proposed_task, proposed_description, coverage):
            nonlocal cancelled, reserved
            details = json.dumps({'endpoint': endpoint, 'task': proposed_task,
                                  'description': proposed_description, 'coverage': coverage}, ensure_ascii=True)
            if len(details) > 30000:
                print('Review details are too large; report was not approved.')
                return False
            print('Review the exact report and company task coverage:', details)
            if input('Send this report? Type SEND: ') != 'SEND':
                cancelled = True
                print('Report cancelled.')
                return False
            try:
                fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            except FileExistsError:
                print('This task reference is already reserved; do not resend.')
                return False
            reserved = True
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            directory = os.open(root, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            return True
        try:
            result = await session.send_feedback(task, description, authorize_report=approve)
        except FeedbackOutcomeUnknown:
            print('Report delivery is unknown; the reference is reserved. Do not resend.')
            raise
        except DiscoveryError as exc:
            if exc.code == 'url_not_authorized':
                print('Feedback destination is not authorized. Verify POPPY_FEEDBACK_DESTINATIONS; no report was sent.')
            raise
        except (FeedbackNotSent, RetryLater, ProtocolError, ValueError) as exc:
            if cancelled:
                return
            definitive = isinstance(exc, (FeedbackNotSent, RetryLater)) or (
                isinstance(exc, ProtocolError) and exc.code in ('feedback_rejected', 'coverage_required'))
            if definitive and reserved:
                marker.unlink()
                directory = os.open(root, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            if isinstance(exc, RetryLater):
                print('Report was not accepted; retry after', exc.retry_after, 'seconds using the same reference.')
            elif definitive and reserved:
                print('Report was not sent or was rejected; the reference is available again.')
            elif reserved:
                print('Report did not complete; the reference remains reserved. Do not resend without resolving its status.')
            raise
        except Exception:
            if reserved:
                print('Report did not complete; the reference remains reserved. Do not resend without resolving its status.')
            raise
        if result is None:
            print('Report accepted (202).')
        else:
            _show_feedback_alternative(result)


def _show_feedback_alternative(result):
    print('Company alternative; links are untrusted and are not opened:')
    rendered = json.dumps(result, ensure_ascii=True)
    if len(rendered) <= 30000:
        print(rendered)
    else:
        preview = {'instructions': _display(result.get('instructions', '')), 'references': []}
        for reference in result.get('references', []):
            candidate = {**preview, 'references': [*preview['references'], reference]}
            if len(json.dumps(candidate, ensure_ascii=True)) <= 29000:
                preview = candidate
        print(json.dumps(preview, ensure_ascii=True))
        print('Alternative was shortened; some instructions or references may be omitted.')


def main():
    parser = argparse.ArgumentParser(description='Manage Poppy sign-in from a private operator terminal')
    parser.add_argument('action', choices=('sign-in', 'direct-sign-in', 'status', 'refresh', 'disconnect', 'forget', 'read', 'mcp-read', 'cleanup', 'feedback', 'continue-conversation', 'direct-conversation'))
    parser.add_argument('domain')
    parser.add_argument('--scope', action='append', default=[])
    parser.add_argument('--operation')
    parser.add_argument('--api-index', type=int, default=0)
    parser.add_argument('--port', type=int)
    parser.add_argument('--same-account', action='append', default=[], metavar='DOMAIN', help='also disconnect this explicitly selected same-account domain')
    parser.add_argument('--replace', action='store_true', help='replace an existing grant after confirming the same account')
    parser.add_argument('--reference', help='private continuation reference')
    parser.add_argument('--complete', action='store_true', help='delete the local continuation reference after confirmation')
    parser.add_argument('--direct', choices=('open', 'read', 'send', 'close'), help='perform one direct child action')
    parser.add_argument('--send-follow-up', action='store_true', help='review and send an agent-authored account follow-up')
    args = parser.parse_args()
    if not os.isatty(0) or not os.isatty(1):
        parser.error('Use a private interactive terminal')
    try:
        asyncio.run(run(args.action, args.domain, args.scope, operation=args.operation, api_index=args.api_index, port=args.port, same_account=args.same_account, replace=args.replace, reference=args.reference, complete=args.complete, send_follow_up=args.send_follow_up, direct=args.direct))
    except DirectConsoleError as exc:
        parser.exit(1, f'{exc}\n')
    except Exception as exc:
        label = ('Feedback operation failed:' if args.action == 'feedback' else
                 'Conversation continuation failed:' if args.action in ('continue-conversation', 'direct-conversation') else 'Sign-in operation failed:')
        print(label, exc.code if isinstance(exc, OAuthError) else 'configuration or state error')
        print('Check the command arguments and private configuration. For credential recovery, run poppy-hermes-auth status DOMAIN with the same domain in this terminal.')
        raise SystemExit(1)
