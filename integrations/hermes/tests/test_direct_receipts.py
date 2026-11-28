import sqlite3
import pytest

from poppy_hermes.continuation import (save, claim, save_direct, get_direct, claim_direct,
                                       confirm_direct_closed, cancel_expired_direct)


@pytest.fixture
def state(monkeypatch, tmp_path):
    for key, value in {'POPPY_SINGLE_USER': '1', 'POPPY_USER_ID': 'operator',
                       'POPPY_CLIENT_ID': 'https://agent.example/client',
                       'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(key, value)
    return tmp_path / 'state'


PARENT = {'version': 1, 'domain':'example.com', 'client_id':'https://agent.example/client', 'issuer':'https://example.com', 'endpoint':'https://example.com/conversations', 'user_id':'pairwise', 'conversation_id':'parent', 'account_key':None, 'cursor':'cursor', 'protocol_version':'1.0'}


def test_typed_receipts_are_bound_and_account_receipts_unaffected(state, monkeypatch):
    account = save('example.com', {'account': 'checkpoint'}, {'scope': 'read'})
    direct = save_direct('example.com', PARENT, {'id': 'event', 'reason': 'Please join'})
    assert get_direct('example.com', direct)['status'] == 'pending'
    with claim('example.com', account) as receipt:
        assert receipt.data['checkpoint'] == {'account': 'checkpoint'}
    with pytest.raises(ValueError):
        with claim('example.com', direct): pass
    with pytest.raises(ValueError): get_direct('example.com', account)
    monkeypatch.setenv('POPPY_USER_ID', 'someone-else')
    with pytest.raises(ValueError): get_direct('example.com', direct)


def test_durable_intent_and_revision_cas_prevent_duplicate_and_aba(state):
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as first, claim_direct('example.com', ref) as stale:
        first.update({**first.data, 'status': 'opening', 'intent': {'operation':'open','id':'request'}})
        with pytest.raises(ValueError):
            stale.update({**stale.data, 'status':'opening', 'intent': {'operation':'open','id':'other'}})
    assert get_direct('example.com', ref)['status'] == 'opening'
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'open', 'intent':None, 'child_id':'child', 'child_checkpoint':{**PARENT,'conversation_id':'child'}})
        before = item.data.copy()
        item.update({**item.data, 'intent':{'operation':'send', 'id':'send-id'}})
        item.update({**item.data, 'intent':None})
        with pytest.raises(ValueError): item.update(before)
        assert item.data['revision'] > before['revision']


def test_closure_requires_known_matching_child_and_invalidates_other_claim(state):
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'open-id'}})
        with pytest.raises(ValueError): confirm_direct_closed('example.com', ref, 'child')
        item.update({**item.data, 'status':'open', 'intent':None, 'child_id':'child', 'child_checkpoint':{**PARENT,'conversation_id':'child'}})
        with pytest.raises(ValueError): confirm_direct_closed('example.com', ref, 'wrong')
        assert confirm_direct_closed('example.com', ref, 'child')['status'] == 'draining'
        with pytest.raises(ValueError): item.update({**item.data, 'intent':{'operation':'send','id':'stale'}})
    assert get_direct('example.com', ref)['status'] == 'draining'


def test_expiry_is_not_closure_and_only_untouched_pending_can_cancel(state):
    pending = save_direct('example.com', PARENT, None)
    opening = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', opening) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'request'}})
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        db.execute('UPDATE receipts SET expires = 0')
    with pytest.raises(ValueError): get_direct('example.com', pending)
    with pytest.raises(ValueError): cancel_expired_direct('example.com', opening)
    assert cancel_expired_direct('example.com', pending)['status'] == 'not_created'
    assert get_direct('example.com', pending)['status'] == 'not_created'
    # Other saves must not silently garbage-collect unresolved direct records.
    save('example.com', {}, {})
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM receipts WHERE ref=?', (opening,)).fetchone()[0] == 1
    with pytest.raises(ValueError): cancel_expired_direct('example.com', 'A' * 32)


def test_definitive_rejection_and_invitation_decline_are_explicit(state):
    ref = save_direct('example.com', PARENT, {'id':'event','reason':'Please join'})
    with claim_direct('example.com', ref) as item:
        with pytest.raises(ValueError): item.update({**item.data, 'status':'declined_not_created'})
        item.update({**item.data, 'parent_notification':'sending', 'intent':{'operation':'decline','id':'notify'}})
        item.update({**item.data, 'status':'declined_not_created', 'parent_notification':'sent', 'intent':None})
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'open'}})
        with pytest.raises(ValueError): item.update({**item.data, 'status':'not_created', 'intent':None})
        item.update({**item.data, 'status':'not_created', 'intent':None, 'rejection':'company rejected'})


def test_expired_open_remains_usable_until_confirmed_and_retired(state):
    from poppy_hermes.continuation import retire_direct
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'open'}})
        item.update({**item.data, 'status':'open', 'intent':None, 'child_id':'child', 'child_checkpoint':{**PARENT,'conversation_id':'child'}})
    with sqlite3.connect(state / 'continuations.sqlite3') as db: db.execute('UPDATE receipts SET expires = 0')
    assert get_direct('example.com', ref)['status'] == 'open'
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'closing', 'intent':{'operation':'close','id':'close'}})
    with pytest.raises(ValueError): retire_direct('example.com', ref, PARENT)
    assert confirm_direct_closed('example.com', ref, 'child')['status'] == 'draining'
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'closed_confirmed', 'intent':None})
    with pytest.raises(ValueError): retire_direct('example.com', ref, {'conversation_id':'wrong'})
    retire_direct('example.com', ref, PARENT)
    with pytest.raises(ValueError): get_direct('example.com', ref)


def test_expired_never_dispatched_compacts_and_settled_is_retained(state):
    pending = save_direct('example.com', PARENT, None)
    with sqlite3.connect(state / 'continuations.sqlite3') as db: db.execute('UPDATE receipts SET expires = 0')
    save('example.com', {}, {})
    assert get_direct('example.com', pending)['status'] == 'not_created'
    with sqlite3.connect(state / 'continuations.sqlite3') as db: db.execute('UPDATE receipts SET expires = 0 WHERE ref=?', (pending,))
    for _ in range(3): save('example.com', {}, {})
    assert get_direct('example.com', pending)['status'] == 'not_created'


def test_terminal_lock_is_process_exclusive_but_not_global(state):
    import subprocess
    import sys
    from poppy_hermes.continuation import direct_terminal_lock
    first, second = save_direct('example.com', PARENT, None), save_direct('example.com', PARENT, None)
    script = ('import sys; from poppy_hermes.continuation import direct_terminal_lock; '
              'lock=direct_terminal_lock("example.com", sys.argv[1]); lock.__enter__(); '
              'print("locked", flush=True); sys.stdin.read()')
    process = subprocess.Popen([sys.executable, '-c', script, first], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == 'locked'
        with pytest.raises(ValueError, match='already open'):
            with direct_terminal_lock('example.com', first): pass
        with direct_terminal_lock('example.com', second): pass
        process.kill()
        process.wait(timeout=5)
        with direct_terminal_lock('example.com', first): pass
    finally:
        if process.poll() is None: process.kill()
        process.wait(timeout=5)


def test_real_sdk_checkpoint_and_read_only_closing_checkpoint(state, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import httpx
    import poppy_agent
    from cryptography.hazmat.primitives.asymmetric import ec
    from poppy_agent.conversation import SignedOutConversation, Signer
    async def discover(_):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization':{'name':'Example','domain':'example.com'},
            'agent':{'protocols':[{'type':'poppy','endpoint':'https://example.com/conversations'}]}})
    async def safe(_): pass
    def response(req):
        return httpx.Response(201, json={'conversation_id':'parent','cursor':'cursor','events':[],
            'has_more':False,'working':False,'closed':False,'handoff':'none','responder':'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(response)))
    async def generate():
        async with SignedOutConversation('example.com', client_id='https://agent.example/client', pairwise_user_id='pairwise',
                                         signer=Signer(ec.generate_private_key(ec.SECP256R1()), 'key')) as c:
            await c.send('hello', wait=0)
            c.acknowledge_events()
            return c.export_checkpoint()
    checkpoint = asyncio.run(generate())
    assert checkpoint['protocol_version'] == '1.0'
    ref = save_direct('example.com', checkpoint, None)
    child = {**checkpoint, 'conversation_id':'child'}
    read_only = {**child, 'version':2}
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'id'}})
        with pytest.raises(ValueError):
            item.update({**item.data, 'status':'open','child_id':'child','child_checkpoint':read_only,'intent':None})
        item.update({**item.data, 'status':'open','child_id':'child','child_checkpoint':child,'intent':None})
        item.update({**item.data, 'status':'closing','child_checkpoint':read_only,'intent':{'operation':'close','id':'close'}})
        item.update({**item.data, 'status':'closed_confirmed','intent':None})
        assert item.data['child_checkpoint'] is None


def test_expired_unconfirmed_parent_notification_is_not_cancelled(state):
    ref = save_direct('example.com', PARENT, {'id':'event','reason':'join'})
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'parent_notification':'sending', 'intent':{'operation':'decline','id':'msg'}})
        # An interrupted write may leave a sending marker even if an intent is absent.
        item.update({**item.data, 'intent':None})
    with sqlite3.connect(state / 'continuations.sqlite3') as db: db.execute('UPDATE receipts SET expires = 0')
    with pytest.raises(ValueError): cancel_expired_direct('example.com', ref)
    save('example.com', {}, {})
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM receipts WHERE ref=?', (ref,)).fetchone()[0] == 1


def test_empty_invitation_reason_and_opening_to_draining(state):
    ref = save_direct('example.com', PARENT, {'id':'event', 'reason':''})
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'request'}})
        item.update({**item.data, 'status':'draining', 'intent':None, 'child_id':'child',
                     'child_checkpoint':{**PARENT, 'conversation_id':'child'}})
        assert item.data['status'] == 'draining'
        with pytest.raises(ValueError): item.update({**item.data, 'status':'open'})
        item.update({**item.data, 'status':'closed_confirmed'})


@pytest.mark.parametrize('status', ['closed_confirmed', 'declined_not_created', 'not_created'])
def test_unobserved_settled_receipts_survive_age_and_churn_without_active_quota(state, monkeypatch, status):
    import poppy_hermes.continuation as module
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as item:
        if status == 'closed_confirmed':
            item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'opening'}})
            item.update({**item.data, 'status':'closed_confirmed', 'child_id':'child', 'intent':None})
        else:
            item.update({**item.data, 'status':status})
    with sqlite3.connect(state / 'continuations.sqlite3') as db: db.execute('UPDATE receipts SET expires = 0 WHERE ref=?', (ref,))
    monkeypatch.setattr(module, '_MAX', 2)
    first = save_direct('example.com', PARENT, None)
    second = save_direct('example.com', PARENT, None)
    with pytest.raises(ValueError, match='limit'): save_direct('example.com', PARENT, None)
    assert get_direct('example.com', ref)['status'] == status
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        assert db.execute('SELECT expires FROM receipts WHERE ref=?', (ref,)).fetchone()[0] > 1e11
    assert get_direct('example.com', first)['status'] == get_direct('example.com', second)['status'] == 'pending'
    # Account receipts have a separate quota.
    assert save('example.com', {}, {})


def test_parent_observation_during_drain_preserves_child_until_drained(state):
    from poppy_hermes.continuation import retire_direct
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'opening'}})
        item.update({**item.data, 'status':'draining', 'intent':None, 'child_id':'child',
                     'child_checkpoint':{**PARENT,'conversation_id':'child'}})
    retire_direct('example.com', ref, PARENT)
    assert get_direct('example.com', ref)['parent_observed'] is True
    with claim_direct('example.com', ref) as item:
        assert item.data['status'] == 'draining' and item.data['child_checkpoint']['conversation_id'] == 'child'
        with pytest.raises(ValueError): item.update({**item.data, 'parent_observed':False})
        item.update({**item.data, 'status':'closed_confirmed'})
    with sqlite3.connect(state / 'continuations.sqlite3') as db: db.execute('UPDATE receipts SET expires=0 WHERE ref=?', (ref,))
    save('example.com', {}, {})
    with pytest.raises(ValueError): get_direct('example.com', ref)


def test_parent_ack_retries_concurrent_draining_cursor_advance(state, monkeypatch):
    import poppy_hermes.continuation as module
    ref = save_direct('example.com', PARENT, None)
    with claim_direct('example.com', ref) as item:
        item.update({**item.data, 'status':'opening', 'intent':{'operation':'open','id':'opening'}})
        item.update({**item.data, 'status':'draining', 'intent':None, 'child_id':'child',
                     'child_checkpoint':{**PARENT, 'conversation_id':'child', 'cursor':'c1'}})
    original = module._DirectClaim.update
    injected = []
    def racing_update(self, data):
        if data.get('parent_observed') and not injected:
            injected.append(True)
            with claim_direct('example.com', ref) as other:
                checkpoint = {**other.data['child_checkpoint'], 'cursor':'c2'}
                original(other, {**other.data, 'child_checkpoint':checkpoint})
        return original(self, data)
    monkeypatch.setattr(module._DirectClaim, 'update', racing_update)
    module.retire_direct('example.com', ref, PARENT)
    latest = get_direct('example.com', ref)
    assert injected and latest['parent_observed'] is True
    assert latest['status'] == 'draining' and latest['child_checkpoint']['cursor'] == 'c2'


def test_account_child_survives_expiry_until_parent_reconciled(state):
    ref = save('example.com', {'account_key': 'grant'}, {'scope': 'read'})
    with claim('example.com', ref) as receipt:
        receipt.update({**receipt.data, 'direct': {'status': 'opening'}})
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        db.execute('UPDATE receipts SET expires = 0 WHERE ref = ?', (ref,))
    save('example.com', {}, {})
    with claim('example.com', ref) as receipt:
        assert receipt.expired
        receipt.update({**receipt.data, 'direct': {'status': 'closed_confirmed', 'parent_settled': True}})
    with pytest.raises(ValueError):
        with claim('example.com', ref):
            pass
    save('example.com', {}, {})
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM receipts WHERE ref = ?', (ref,)).fetchone()[0] == 0


def test_expired_account_child_with_unresolved_intent_is_retained(state):
    ref = save('example.com', {}, {})
    with claim('example.com', ref) as receipt:
        receipt.update({**receipt.data, 'direct': {'status': 'closed_confirmed', 'parent_settled': True,
                                                   'intent': {'operation': 'send', 'id': 'uncertain'}}})
    with sqlite3.connect(state / 'continuations.sqlite3') as db:
        db.execute('UPDATE receipts SET expires = 0 WHERE ref = ?', (ref,))
    save('example.com', {}, {})
    with claim('example.com', ref) as receipt:
        assert receipt.data['direct']['intent']['id'] == 'uncertain'
