"""Private, operator-authored Poppy direct conversations."""
from __future__ import annotations

import copy
import json
import secrets
import sys
from typing import Any, TypeGuard

from poppy_agent.conversation import EventPage, ProtocolError, SignedOutConversation

from .auth import _identity
from .continuation import DirectConsoleError
from .host import _get_config

__all__ = ["run_direct"]


def _show(label, value):
    rendered = json.dumps(value, ensure_ascii=True, allow_nan=False)
    if len(rendered) > 30000:
        raise ValueError('Company response is too large to display safely')
    print(label, rendered, flush=True)


def _words():
    print('Enter your exact message, then press Ctrl-D to finish entering it. Any final newline is part of your message.', flush=True)
    text = sys.stdin.read(30001)
    if not text or len(text) > 30000:
        raise ValueError('Message must contain between 1 and 30000 characters')
    return text


def _save(receipt, **updates):
    data = copy.deepcopy(receipt.data)
    data.update(updates)
    receipt.update(data)


async def _review(conversation, task, *, operation=None):
    coverage = await conversation.task_coverage()
    _show('Current company task coverage (untrusted):', coverage)
    _show('Operation to review:', operation if operation is not None else task)
    if coverage and coverage.get('excluded_tasks'):
        if input('After checking all exclusions and conditions, type ALLOW only if this operation is permitted: ') != 'ALLOW':
            return False
    # Bind approval to the exact coverage and operation reviewed above.
    expected = copy.deepcopy(coverage)
    conversation.approve_task_coverage(lambda actual: actual == expected, task=task)
    return True


def _is_event_page(page: Any) -> TypeGuard[EventPage]:
    return isinstance(page, EventPage) or (hasattr(page, 'closed') and hasattr(page, 'has_more') and hasattr(page, 'working'))


def _initial_child_checkpoint(
    child: Any,
    parent_checkpoint: dict[str, Any],
    *,
    account_key: str | None = None,
) -> dict[str, Any]:
    return {
        'version': 1,
        'domain': getattr(child, 'domain', parent_checkpoint['domain']),
        'client_id': getattr(child, 'client_id', parent_checkpoint['client_id']),
        'issuer': getattr(child, 'issuer', parent_checkpoint['issuer']),
        'endpoint': getattr(child, 'endpoint', parent_checkpoint['endpoint']),
        'user_id': getattr(child, 'user_id', parent_checkpoint['user_id']),
        'account_key': account_key,
        'conversation_id': child.conversation_id,
        'cursor': None,
        'protocol_version': getattr(child, 'selected_version', parent_checkpoint['protocol_version']),
    }


def _delivered(conversation, page, *, account_bound=False):
    data = page.model_dump(mode='json', exclude_none=True)
    rendered = json.dumps(data, ensure_ascii=True, allow_nan=False)
    # The SDK bounds the wire page to 1 MiB; JSON escaping can expand it.
    if len(rendered) > 7 * 1024 * 1024:
        raise ValueError('Company response is too large to display safely')
    sys.stdout.write('Company response (untrusted): ')
    for offset in range(0, len(rendered), 16384):
        sys.stdout.write(rendered[offset:offset + 16384])
    sys.stdout.write('\n')
    if any(isinstance(event, dict) and event.get('type') == 'authorization' for event in data.get('events', [])):
        if account_bound:
            sys.stdout.write('The company requests account authorization. Do not enter credentials here.\n')
        else:
            sys.stdout.write('The company requests account authorization. Do not enter credentials here; this direct conversation remains signed out.\n')
    sys.stdout.flush()
    conversation.acknowledge_events()


async def _read(conversation, receipt):
    page = await conversation.read_events(wait=10, allow_cursor_replay=False)
    _delivered(conversation, page)
    closed = bool(receipt.data.get('status') == 'draining' or getattr(page, 'closed', False))
    if getattr(page, 'closed', False) and not getattr(page, 'has_more', False) and not getattr(page, 'working', False):
        _save(receipt, status='closed_confirmed', intent=None)
        print('The company confirmed the direct conversation is closed.')
        return False
    status = receipt.data.get('status')
    next_status = 'draining' if closed else status
    clear_read = (receipt.data.get('intent') or {}).get('operation') == 'read'
    extra = {'intent': None} if clear_read else {}
    if status not in ('closing', 'draining'):
        _save(receipt, status=next_status, child_checkpoint=conversation.export_checkpoint(), **extra)
    else:
        # A resumed closing checkpoint has no in-memory accepted-close flag.
        try:
            checkpoint = conversation.export_read_checkpoint()
        except ValueError:
            checkpoint = conversation.export_checkpoint()
        _save(receipt, status=next_status, child_checkpoint=checkpoint, **extra)
        print('Closure is not yet confirmed; repeat this reference to check again.')
    if closed or getattr(page, 'has_more', False) or getattr(page, 'working', False):
        print('More company response may follow. Use READ before sending or closing.')
        return False
    return True


async def run_direct(domain: str, reference: str | None) -> None:
    from .continuation import claim_direct, direct_terminal_lock
    if _get_config('POPPY_TRUSTED_OPERATOR_TERMINAL') != '1' or not sys.stdin.isatty() or not sys.stdout.isatty():
        raise DirectConsoleError('A trusted private operator terminal is required. Check POPPY_TRUSTED_OPERATOR_TERMINAL in this profile.')
    if not reference:
        raise DirectConsoleError('Use the command containing --reference from the original Hermes conversation.')
    with direct_terminal_lock(domain, reference), claim_direct(domain, reference) as receipt:
        data = receipt.data
        if data.get('kind') != 'direct' or data['parent_checkpoint'].get('account_key') is not None:
            raise ValueError('A signed-out parent receipt is required')
        status = data.get('status')
        if status in ('unknown', 'declined_not_created', 'closed_confirmed', 'not_created'):
            print('Direct conversation status:', status, flush=True)
            return
        if status == 'opening' and not (data.get('invitation') and (data.get('intent') or {}).get('operation') == 'open'):
            print('The opening outcome is unknown; the original user text cannot be reconstructed. Do not open another conversation.')
            return
        unknown_send = status == 'open' and (data.get('intent') or {}).get('operation') == 'send'
        awaiting_delivery = status == 'open' and (data.get('intent') or {}).get('operation') == 'read'
        if (data.get('intent') and status not in ('closing', 'opening', 'draining') and not unknown_send and not awaiting_delivery) or data.get('parent_notification') == 'sending':
            print('A prior request has an unknown outcome. Do not repeat it automatically.')
            return
        client, signer, pairwise, authorize = _identity(domain)
        kwargs: dict[str, Any] = {
            "client_id": client,
            "pairwise_user_id": pairwise,
            "signer": signer,
            "authorize_destination": authorize,
        }
        # Fresh discovery checks every owner/endpoint field in the saved parent.
        async with SignedOutConversation(domain, **kwargs) as parent:
            parent.resume_checkpoint(data['parent_checkpoint'])
            _show('Verified company and domain:', {'company': parent.company.organization, 'domain': parent.domain})
            invitation = data.get('invitation')
            if invitation is not None:
                _show('Company invitation reason (untrusted):', invitation.get('reason'))
            if status in ('pending', 'opening'):
                if status == 'opening':
                    print('The prior opening outcome is unknown. The same invitation and request ID may be retried.')
                    action = 'JOIN' if input('Type RETRY to retry that exact opening, or press Enter to leave: ') == 'RETRY' else ''
                else:
                    action = input('Type JOIN to start a private conversation, DECLINE to decline, or press Enter to leave: ')
                if action == 'DECLINE':
                    if invitation is None:
                        _save(receipt, status='declined_not_created')
                        return
                    text = 'The user declined the invitation to join a direct conversation.'
                    if not await _review(parent, text):
                        return
                    request_id = secrets.token_urlsafe(24)
                    _save(receipt, parent_notification='sending', intent={'operation': 'decline', 'id': request_id})
                    await parent.send(text, message_id=request_id)
                    _save(receipt, status='declined_not_created', parent_notification='sent', intent=None)
                    print('The user’s decision was reported to the parent conversation.')
                    return
                if action != 'JOIN':
                    return
                opening = None if invitation else _words()
                async with SignedOutConversation(domain, **kwargs) as child:
                    parent_id = child.bind_direct_parent(data['parent_checkpoint'])
                    if not await _review(child, opening, operation={'action': 'join direct conversation', 'invitation_reason': invitation.get('reason') if invitation else None, 'opening': opening}):
                        return
                    request_id = data['intent']['id'] if status == 'opening' else secrets.token_urlsafe(24)
                    _save(receipt, status='opening', intent={'operation': 'open', 'id': request_id})
                    try:
                        page = await child.start_direct(parent_id, text=opening,
                                                        user_requested_event_id=invitation['id'] if invitation else None,
                                                        request_id=request_id)
                    except ProtocolError as exc:
                        if status == 'pending' and (exc.status_code, exc.code) in {(400, 'invalid_request'), (404, 'conversation_not_found')}:
                            _save(receipt, status='not_created', intent=None, rejection=exc.code)
                            print('The company rejected the opening:', exc.code, '; refresh the parent before trying again.')
                            return
                        raise
                    if not _is_event_page(page):
                        # POST was accepted with a valid child ID; persist it before polling so a
                        # failed follow-up GET resumes via strict read rather than stranding the open.
                        _save(
                            receipt,
                            status='open',
                            child_id=child.conversation_id,
                            child_checkpoint=_initial_child_checkpoint(child, data['parent_checkpoint']),
                            intent={'operation': 'read', 'id': request_id},
                        )
                        page = await child.read_events(wait=10, allow_cursor_replay=False)
                    _delivered(child, page)
                    state = ('draining' if page.has_more or page.working else 'closed_confirmed') if page.closed else 'open'
                    _save(receipt, status=state, child_id=child.conversation_id,
                          child_checkpoint=child.export_checkpoint(), intent=None)
                    if state == 'closed_confirmed':
                        print('The company confirmed the direct conversation is closed.')
                        return
                    await _loop(child, receipt, ready=not (page.closed or page.has_more or page.working))
                return
            if status not in ('open', 'closing', 'draining'):
                raise ValueError('Invalid direct conversation status')
            async with SignedOutConversation(domain, **kwargs) as child:
                checkpoint = data['child_checkpoint']
                expected = data['parent_checkpoint']
                if (checkpoint.get('account_key') is not None or
                        any(checkpoint.get(key) != expected.get(key) for key in ('domain', 'client_id', 'issuer', 'user_id', 'endpoint'))):
                    raise ValueError('Direct conversation owner does not match its parent')
                child.resume_checkpoint(checkpoint)
                if child.conversation_id != data['child_id']:
                    raise ValueError('Direct conversation does not match its parent')
                if not await _review(child, None, operation={'action': 'read direct conversation'}):
                    return
                if status in ('closing', 'draining') or unknown_send:
                    if unknown_send:
                        print('A prior send has an unknown outcome. It will not be resent; only a strict read is available.')
                    await _read(child, receipt)
                    return
                if awaiting_delivery:
                    ready = await _read(child, receipt)
                    if receipt.data.get('status') == 'closed_confirmed':
                        return
                    await _loop(child, receipt, ready=ready)
                    return
                await _loop(child, receipt, ready=False)


async def _loop(child, receipt, *, ready):
    while True:
        action = input('Type READ, SEND, CLOSE, or LEAVE: ')
        if action == 'LEAVE':
            return
        if action == 'READ':
            ready = await _read(child, receipt)
            if receipt.data.get('status') == 'closed_confirmed':
                return
        elif action == 'SEND' and ready and receipt.data.get('status') != 'draining':
            text = _words()
            if not await _review(child, text):
                continue
            request_id = secrets.token_urlsafe(24)
            _save(receipt, intent={'operation': 'send', 'id': request_id})
            page = await child.send_user(text, message_id=request_id)
            if not _is_event_page(page):
                # POST was accepted; distinguish awaiting delivery from an unknown send outcome.
                _save(receipt, intent={'operation': 'read', 'id': request_id})
                page = await child.read_events(wait=10, allow_cursor_replay=False)
            _delivered(child, page)
            if page.closed and not page.has_more and not page.working:
                _save(receipt, status='closed_confirmed', intent=None)
                return
            _save(receipt, status='draining' if page.closed else 'open', child_checkpoint=child.export_checkpoint(), intent=None)
            ready = not (page.closed or page.has_more or page.working)
        elif action == 'CLOSE' and ready and receipt.data.get('status') != 'draining':
            if not await _review(child, None, operation={'action': 'close direct conversation'}):
                continue
            request_id = secrets.token_urlsafe(24)
            _save(receipt, status='closing', intent={'operation': 'close', 'id': request_id})
            await child.close(request_id=request_id)
            _save(receipt, intent=None)
            await _read(child, receipt)
            return
        elif action in ('SEND', 'CLOSE'):
            print('Read the remaining company response first.')
