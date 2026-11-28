"""Private, account-bound direct conversation operations."""
import copy
import fcntl
import hashlib
import json
import os
import secrets
import sys
import time
from urllib.parse import urlencode, urlsplit, parse_qsl

from poppy_agent.conversation import ProtocolError, RetryLater, SignedOutConversation
from poppy_agent.oauth import DeviceSignIn, _scopes
from .auth import _identity, _read, _write, _unpack, _pack, _keep_cleanup
from .continuation import DirectConsoleError, claim
from .direct import _words, _show, _delivered


async def run_account_direct(domain, operation, receipt, root, path, lock_fd):
    """Perform one reviewed operation under the parent continuation's OAuth lock."""
    if os.environ.get('POPPY_TRUSTED_OPERATOR_TERMINAL') != '1' or not sys.stdin.isatty() or not sys.stdout.isatty():
        raise DirectConsoleError('A trusted private operator terminal is required.')
    if operation not in ('open', 'read', 'send', 'close'):
        raise ValueError('Invalid direct operation')
    data = receipt.data
    if data.get('retry_at', 0) > time.time():
        raise DirectConsoleError('The company asked this conversation to wait before another request.')
    parent = data['checkpoint']
    grant = parent.get('account_key')
    if not grant:
        raise DirectConsoleError('A previously bound account conversation is required.')
    state = copy.deepcopy(data.get('direct'))
    retry_open = operation == 'open' and state and state.get('status') == 'opening'
    if data.get('closed_observed') and (operation == 'send' or (operation == 'open' and not retry_open)):
        raise DirectConsoleError('The parent conversation is closed; only child read or close is available.')
    if operation == 'open':
        if receipt.expired and not retry_open:
            raise DirectConsoleError('The parent continuation has expired.')
        if state and not retry_open and not (state.get('status') == 'closed_confirmed' and state.get('parent_settled')):
            raise DirectConsoleError('A direct conversation already exists or its opening is unresolved.')
    elif not state or state.get('status') == 'closed_confirmed':
        raise DirectConsoleError('There is no active direct conversation.')
    elif state.get('status') == 'opening':
        raise DirectConsoleError('The opening outcome is unknown; do not open another conversation.')
    elif state.get('authorization_pending') and operation == 'send':
        raise DirectConsoleError('The child requested authorization; new scope consent is not supported. Read or close using the bound grant.')
    elif operation != 'read' and (state.get('status') != 'open' or state.get('intent') or not state.get('ready')):
        raise DirectConsoleError('A strict read is required before another direct operation.')
    required = _scopes(data['authorization']['scope'].split())
    client, signer, pairwise, authorize = _identity(domain)
    _, _, _, auth_authorize = _identity(domain, destinations_env='POPPY_AUTH_DESTINATIONS')
    stored = _read(path)

    def check_credential(value):
        if (not value or value.get('refresh_status') != 'ready' or value.get('cleanup_pending') is not None
                or value.get('grant_instance') != grant or value.get('issuer') != parent['issuer']
                or value.get('client_id') != client or value.get('user_id') != parent['user_id']
                or value.get('domain', '').lower().rstrip('.') != domain.lower().rstrip('.')):
            raise ValueError('Bound account grant is unavailable or changed')
        token = _unpack(value)
        if not required <= token.grant_scopes:
            raise ValueError('Bound account grant lacks required scopes')
        return token

    check_credential(stored)
    snapshot = json.dumps(data, sort_keys=True, ensure_ascii=True)
    credentials = json.dumps(stored, sort_keys=True, ensure_ascii=True)

    def recheck():
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        with claim(domain, receipt.reference) as current:
            if json.dumps(current.data, sort_keys=True, ensure_ascii=True) != snapshot:
                raise ValueError('Continuation changed during review')
            if json.dumps(_read(path), sort_keys=True, ensure_ascii=True) != credentials:
                raise ValueError('Account grant changed during review')
            return current

    async with SignedOutConversation(domain, client_id=client, pairwise_user_id=pairwise,
                                     signer=signer, authorize_destination=authorize) as child:
        if operation == 'open':
            parent_id = child.bind_direct_parent(parent)
        else:
            checkpoint = state['child_checkpoint']
            if any(checkpoint.get(k) != parent.get(k) for k in ('domain', 'client_id', 'issuer', 'endpoint', 'user_id', 'account_key')):
                raise ValueError('Direct conversation owner does not match parent')
            child.resume_checkpoint(checkpoint)
            if child.conversation_id != state['child_id']:
                raise ValueError('Direct conversation does not match its checkpoint')
        coverage = await child.task_coverage()
        resource = await child.account_resource()
        text = None
        if retry_open:
            print('The prior opening outcome is unknown. Re-enter the original exact text to review a retry with the same request ID.')
        if operation in ('open', 'send'):
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            try:
                text = _words()
            finally:
                receipt = recheck()
        if retry_open:
            intent = state.get('intent') or {}
            if intent.get('operation') != 'open' or not isinstance(intent.get('id'), str) or not isinstance(intent.get('body_hash'), str):
                raise DirectConsoleError('The original opening cannot be reconstructed for a safe retry.')
            request_id = intent['id']
        else:
            request_id = secrets.token_urlsafe(24) if operation != 'read' else None
        endpoint = child.endpoint.rstrip('/')
        cursor = child.cursor
        if operation == 'open':
            target = child.endpoint + '?' + urlencode({'wait': 10})
            payload = {'id': request_id, 'message': {'author': {'type': 'human'}, 'text': text}, 'parent_conversation_id': parent_id}
            body_hash = hashlib.sha256(json.dumps([target, payload, {k: parent[k] for k in ('domain', 'client_id', 'issuer', 'user_id', 'account_key')}], sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()
            if retry_open and body_hash != intent['body_hash']:
                raise DirectConsoleError('The text does not match the original opening; no request was sent.')
            method = 'POST'
        elif operation == 'send':
            query = {'wait': 10}
            if cursor: query['cursor'] = cursor
            target = endpoint + '/' + child.conversation_id + '/messages?' + urlencode(query)
            payload = {'id': request_id, 'message': {'author': {'type': 'human'}, 'text': text}}
            method = 'POST'
        elif operation == 'close':
            target = endpoint + '/' + child.conversation_id + '/close'
            payload, method = {'id': request_id}, 'POST'
        else:
            query = {'wait': 10}
            if cursor: query['cursor'] = cursor
            target = endpoint + '/' + child.conversation_id + '/events?' + urlencode(query)
            payload, method = None, 'GET'
        details = {'company': child.company.organization, 'domain': child.domain,
                   'operation': operation, 'coverage': coverage, 'scopes': sorted(required),
                   'resource': resource, 'method': method, 'destination': target, 'payload': payload,
                   'result_audience': 'private operator terminal'}
        _show('Review the exact account request:', details)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        try:
            approved = input('Approve this exact account request? Type ' + operation.upper() + ': ') == operation.upper()
        finally:
            receipt = recheck()
        if not approved:
            print('Cancelled; no account request was sent.')
            return
        child.approve_task_coverage(lambda actual: actual == coverage, task=text)
        stored = _read(path)
        token = check_credential(stored)
        flow = DeviceSignIn(child.company, client, signer, authorize_destination=auth_authorize)
        try:
            stored['refresh_status'] = 'unknown'
            _write(root, path, stored)
            refreshed = False
            issued_at = time.time()
            try:
                token = await flow.refresh(token, scopes=sorted(required), resource=resource)
                refreshed = True
            finally:
                saved = _pack(token, domain, issued_at=issued_at if refreshed else None)
                if not refreshed: saved['access_expires_at'] = stored.get('access_expires_at')
                _write(root, path, _keep_cleanup(saved, stored))
            if token.resource != resource or not required <= token.scopes:
                raise ValueError('Refreshed token does not cover the approved request')
            expected = urlsplit(target)
            def approve(actual_method, url, body):
                actual = urlsplit(url)
                return (actual_method == method and actual.scheme == expected.scheme and actual.netloc == expected.netloc
                        and actual.path == expected.path and sorted(parse_qsl(actual.query, keep_blank_values=True)) == sorted(parse_qsl(expected.query, keep_blank_values=True))
                        and body == payload and child.cursor == cursor)
            await child.attach_account(token, account_key=grant, required_scopes=required, authorize_account=approve)
            data = copy.deepcopy(receipt.data)
            before_request = copy.deepcopy(data)
            if operation == 'open':
                state = {'status': 'opening', 'intent': {'operation': 'open', 'id': request_id, 'body_hash': body_hash}, 'ready': False}
            elif operation in ('send', 'close'):
                state['intent'] = {'operation': operation, 'id': request_id}
                state['ready'] = False
                if operation == 'close': state['status'] = 'closing'
            data['direct'] = state
            receipt.update(data)
            try:
                if operation == 'open':
                    page = await child.start_direct(parent_id, text=text, request_id=request_id)
                elif operation == 'send':
                    page = await child.send_user(text, message_id=request_id)
                elif operation == 'close':
                    await child.close(request_id=request_id)
                    state['intent'] = None
                    data['direct'] = state
                    receipt.update(data)
                    print('Close accepted; use a strict read to confirm closure.')
                    return
                else:
                    page = await child.read_events(wait=10, allow_cursor_replay=False)
            except ProtocolError as exc:
                if isinstance(exc, RetryLater) and exc.retry_after is not None:
                    before_request['retry_at'] = time.time() + exc.retry_after
                receipt.update(before_request)
                raise
            _delivered(child, page, account_bound=True)
            if any(event.get('type') == 'authorization' for event in page.events):
                state['authorization_pending'] = True
            closed = getattr(page, 'closed', False)
            more = getattr(page, 'has_more', False) or getattr(page, 'working', False)
            if operation == 'send':
                state['intent'] = None
            pending = state.get('intent') or {}
            if pending.get('operation') == 'send':
                if any(e.get('type') == 'message' and isinstance(e.get('message'), dict)
                       and e['message'].get('id') == pending['id'] and e['message'].get('role') == 'user'
                       and e['message'].get('author', {}).get('type') == 'human' for e in page.events):
                    state['intent'] = None
            if closed and not more:
                # Closure alone does not prove whether an earlier send was delivered.
                pending = state.get('intent')
                if (pending or {}).get('operation') != 'send':
                    pending = None
                state.update(status='closed_confirmed', intent=pending, ready=False)
            else:
                state['status'] = 'draining' if closed or state.get('status') in ('closing', 'draining') else 'open'
                state['ready'] = not (closed or more or state['status'] != 'open')
                if operation in ('open', 'send'): state['intent'] = None
                if state.get('intent'): state['ready'] = False
                state['child_id'] = child.conversation_id
                try:
                    state['child_checkpoint'] = child.export_read_checkpoint() if state['status'] in ('closing', 'draining') else child.export_checkpoint()
                except ValueError:
                    state['child_checkpoint'] = child.export_checkpoint()
            data['direct'] = state
            receipt.update(data)
        finally:
            await flow.aclose()
