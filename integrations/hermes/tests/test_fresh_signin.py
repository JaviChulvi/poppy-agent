import asyncio
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from poppy_agent.oauth import Tokens
from poppy_hermes import auth


@pytest.fixture
def fresh_setup(monkeypatch, tmp_path):
    import poppy_agent.conversation as sdk
    import poppy_hermes.continuation as receipts
    monkeypatch.setenv('POPPY_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'client')
    async def pairwise(_): return 'pairwise'
    monkeypatch.setattr(auth, '_identity', lambda *a, **kw: ('client', None, pairwise, None))
    company = SimpleNamespace(identifier='issuer', organization={'domain': 'example.com', 'name': 'Example'},
                              protocol_version='1.0', document={}, issuer_metadata={'issuer': 'issuer',
                              'grant_types_supported': ['authorization_code', 'urn:ietf:params:oauth:grant-type:device_code']})
    async def discover(_): return company
    monkeypatch.setattr(auth, 'discover_async', discover)
    class Receipt:
        def __init__(self, event):
            self.data = {'checkpoint': {'version': 1, 'domain': 'example.com', 'client_id': 'client',
                                        'issuer': 'issuer', 'endpoint': 'https://example.com/conversations',
                                        'user_id': 'pairwise', 'account_key': None, 'conversation_id': 'cid',
                                        'cursor': None, 'protocol_version': '1.0'}, 'authorization': {
                'scope': 'orders:read', 'task': 'find order', 'event_id': event, 'error': 'stronger_auth'}}
        def update(self, value): self.data = copy.deepcopy(value)
        def consume(self): pytest.fail('receipt must remain available')
    records = {'first': Receipt('event-1'), 'second': Receipt('event-2')}
    real_claim = receipts.claim
    @contextmanager
    def claim(domain, reference):
        assert domain == 'example.com'
        if reference not in records: raise ValueError('unknown receipt')
        yield records[reference]
    monkeypatch.setattr(receipts, 'claim', claim)
    reads, prompts, next_events = [], [], []
    class Conversation:
        endpoint = 'https://example.com/conversations'
        conversation_id, sid, cursor = 'cid', 'sid', None
        issuer, user_id = 'issuer', 'pairwise'
        def __init__(self, *a, **kw): self.company = company
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def resume_checkpoint(self, value): self.checkpoint = copy.deepcopy(value)
        async def task_coverage(self): return {'excluded_tasks': []}
        async def account_resource(self): return self.endpoint
        def approve_task_coverage(self, callback, *, task): assert callback({})
        async def attach_account(self, token, *, account_key, required_scopes, authorize_account):
            assert authorize_account('GET', self.endpoint + '/cid/events?wait=10', None)
            self.checkpoint['account_key'] = account_key
        async def read_events(self, **kwargs):
            reads.append(kwargs)
            events = list(next_events)
            next_events.clear()
            return SimpleNamespace(working=True, has_more=False, closed=False, events=events,
                                   model_dump=lambda **kw: {'events': events, 'working': True})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return self.checkpoint
    monkeypatch.setattr(sdk, 'SignedOutConversation', Conversation)
    class Flow:
        poll_after = 0
        def __init__(self, company, client_id, *a, **kw): self.company, self.client_id = company, client_id
        async def start(self, scopes):
            return {'organization': 'Example', 'domain': 'example.com', 'verification_uri': 'https://example.com', 'user_code': 'CODE'}
        async def poll(self): return token('new')
        async def refresh(self, old, *, scopes=None, resource=None):
            old.refresh_status = 'replaced'
            return Tokens('access', 'Bearer', 'rotated', frozenset(scopes or old.grant_scopes), None,
                          issuer='issuer', client_id='client', user_id='pairwise', resource=resource)
        async def revoke(self, old): old.refresh_status = 'revoked'
        async def aclose(self): pass
    def token(secret):
        return Tokens('access', 'Bearer', secret, frozenset({'orders:read'}), None,
                      issuer='issuer', client_id='client', user_id='pairwise')
    async def direct(*a, **kw): return token('new'), 1
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    monkeypatch.setattr(auth, '_direct_sign_in', direct)
    def answer(prompt):
        prompts.append(prompt)
        return 'SAME ACCOUNT' if 'SAME ACCOUNT' in prompt else 'READ'
    monkeypatch.setattr('builtins.input', answer)
    root, path = auth._state('example.com')
    return SimpleNamespace(records=records, reads=reads, prompts=prompts, root=root, path=path, token=token, real_claim=real_claim, next_events=next_events)


@pytest.mark.parametrize('action', ['sign-in', 'direct-sign-in'])
@pytest.mark.parametrize('replace', [False, True])
def test_fresh_signin_is_receipt_and_event_specific_and_read_requires_approval(fresh_setup, action, replace):
    s = fresh_setup
    if replace:
        saved = auth._pack(s.token('old'), 'example.com')
        saved['grant_instance'] = 'old-grant'
        auth._write(s.root, s.path, saved)
    asyncio.run(auth.run(action, 'example.com', ['orders:read'], reference='first', replace=replace, port=1234))
    assert not s.reads
    grant = auth._read(s.path)['grant_instance']
    assert s.records['first'].data['fresh_authorization'] == {'event_id': 'event-1', 'grant_instance': grant}
    assert 'fresh_authorization' not in s.records['second'].data
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='second'))
    assert not s.reads
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert len(s.reads) == 1
    assert any('Type READ' in prompt for prompt in s.prompts)


def test_fresh_proof_rejects_unrelated_grant_and_new_event(fresh_setup):
    s = fresh_setup
    asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first'))
    stored = auth._read(s.path)
    stored['grant_instance'] = 'unrelated-grant'
    auth._write(s.root, s.path, stored)
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert not s.reads
    stored['grant_instance'] = s.records['first'].data['fresh_authorization']['grant_instance']
    auth._write(s.root, s.path, stored)
    s.records['first'].data['authorization']['event_id'] = 'new-event'
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert not s.reads


def test_existing_grant_and_refresh_do_not_qualify_as_fresh_signin(fresh_setup):
    s = fresh_setup
    saved = auth._pack(s.token('old'), 'example.com')
    saved['grant_instance'] = 'old-grant'
    auth._write(s.root, s.path, saved)
    asyncio.run(auth.run('refresh', 'example.com', []))
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert not s.reads
    assert 'fresh_authorization' not in s.records['first'].data


def test_fresh_signin_rejects_receipt_owned_by_another_user(fresh_setup, monkeypatch):
    import poppy_hermes.continuation as receipts
    s = fresh_setup
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setattr(receipts, 'claim', s.real_claim)
    data = s.records['first'].data
    reference = receipts.save('example.com', data['checkpoint'], data['authorization'])
    monkeypatch.setenv('POPPY_USER_ID', 'other-user')
    with pytest.raises(ValueError):
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference=reference))
    assert auth._read(s.path) is None
    monkeypatch.setenv('POPPY_USER_ID', 'user')
    with receipts.claim('example.com', reference) as receipt:
        assert 'fresh_authorization' not in receipt.data


def test_fresh_signin_does_not_approve_first_read(fresh_setup, monkeypatch):
    s = fresh_setup
    asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first'))
    monkeypatch.setattr('builtins.input', lambda _: 'NO')
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert not s.reads
    assert s.records['first'].data['checkpoint']['account_key'] is None


@pytest.mark.parametrize('verified', [False, True])
def test_bound_receipt_rejects_fresh_signin_even_after_prior_account_read(fresh_setup, verified):
    s = fresh_setup
    receipt = s.records['first'].data
    receipt['checkpoint']['account_key'] = 'old-grant'
    if verified:
        receipt['verified_account'] = {'grant_instance': 'old-grant', 'conversation_id': 'cid',
                                       'issuer': 'issuer', 'user_id': 'pairwise'}
    saved = auth._pack(s.token('old'), 'example.com')
    saved['grant_instance'] = 'old-grant'
    auth._write(s.root, s.path, saved)
    before = copy.deepcopy(receipt)
    with pytest.raises(ValueError):
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first', replace=True))
    assert auth._read(s.path) == saved
    assert s.records['first'].data == before
    assert not s.reads


@pytest.mark.parametrize('next_id', ['event-1', 'event-2'])
def test_fresh_unbound_grant_can_continue_reads_but_later_event_is_guarded(fresh_setup, next_id):
    s = fresh_setup
    asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first'))
    grant = auth._read(s.path)['grant_instance']
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert s.records['first'].data['checkpoint']['account_key'] == grant
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert len(s.reads) == 2
    s.next_events.append({'id': next_id, 'type': 'authorization', 'scope': 'orders:read', 'error': 'stronger_auth'})
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert len(s.reads) == 3
    before = copy.deepcopy(s.records['first'].data)
    assert before['authorization']['event_id'] == next_id
    assert 'fresh_authorization' not in before
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert len(s.reads) == 3
    with pytest.raises(ValueError):
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first', replace=True))
    assert s.records['first'].data == before
    assert auth._read(s.path)['grant_instance'] == grant


def test_fresh_signin_requires_exact_receipt_scopes(fresh_setup):
    s = fresh_setup
    with pytest.raises(ValueError):
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read', 'orders:write'], reference='first'))
    assert auth._read(s.path) is None
    assert 'fresh_authorization' not in s.records['first'].data


@pytest.mark.parametrize('version,allowed', [(1, True), (2, False)])
def test_fresh_signin_requires_supported_checkpoint(fresh_setup, version, allowed):
    s = fresh_setup
    s.records['first'].data['checkpoint']['version'] = version
    if allowed:
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first'))
        assert 'fresh_authorization' in s.records['first'].data
    else:
        with pytest.raises(ValueError):
            asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first'))
        assert auth._read(s.path) is None
        assert 'fresh_authorization' not in s.records['first'].data


@pytest.mark.parametrize('mode', ['narrower', 'no_refresh'])
def test_unusable_returned_grant_is_saved_without_receipt_proof(fresh_setup, monkeypatch, mode):
    s = fresh_setup
    async def direct(*a, **kw):
        return Tokens('new-access', 'Bearer', 'new-refresh' if mode == 'narrower' else None,
                      frozenset({'other'} if mode == 'narrower' else {'orders:read'}), None,
                      issuer='issuer', client_id='client', user_id='pairwise'), 1
    monkeypatch.setattr(auth, '_direct_sign_in', direct)
    asyncio.run(auth.run('direct-sign-in', 'example.com', ['orders:read'], reference='first', port=1234))
    saved = auth._read(s.path)
    assert saved['refresh_token'] == ('new-refresh' if mode == 'narrower' else None)
    assert saved['grant_scopes'] == (['other'] if mode == 'narrower' else ['orders:read'])
    assert 'fresh_authorization' not in s.records['first'].data
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert not s.reads


@pytest.mark.parametrize('additional,allowed', [('prior', True), ('unapproved', False)])
def test_replacement_may_retain_prior_scopes_only(fresh_setup, additional, allowed):
    s = fresh_setup
    old = Tokens('old-access', 'Bearer', 'old-refresh', frozenset({'prior'}), None,
                 issuer='issuer', client_id='client', user_id='pairwise')
    saved = auth._pack(old, 'example.com')
    saved['grant_instance'] = 'old-grant'
    auth._write(s.root, s.path, saved)
    if allowed:
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read', additional], reference='first', replace=True))
        assert s.records['first'].data['fresh_authorization']['grant_instance'] == auth._read(s.path)['grant_instance']
    else:
        with pytest.raises(ValueError):
            asyncio.run(auth.run('sign-in', 'example.com', ['orders:read', additional], reference='first', replace=True))
        assert auth._read(s.path) == saved
        assert 'fresh_authorization' not in s.records['first'].data


def test_actual_new_signin_may_reuse_refresh_token_bytes(fresh_setup, monkeypatch):
    s = fresh_setup
    old = auth._pack(s.token('same'), 'example.com')
    old['grant_instance'] = 'old-grant'
    auth._write(s.root, s.path, old)
    async def direct(*a, **kw): return s.token('same'), 1
    monkeypatch.setattr(auth, '_direct_sign_in', direct)
    asyncio.run(auth.run('direct-sign-in', 'example.com', ['orders:read'], reference='first', replace=True, port=1234))
    saved = auth._read(s.path)
    assert saved['refresh_token'] == 'same' and saved['grant_instance'] != 'old-grant'
    assert 'cleanup_pending' not in saved
    assert s.records['first'].data['fresh_authorization']['grant_instance'] == saved['grant_instance']


def test_changed_receipt_after_signin_keeps_new_grant_manageable(fresh_setup, monkeypatch):
    s = fresh_setup
    async def direct(*a, **kw):
        s.records['first'].data['authorization']['event_id'] = 'different-event'
        return s.token('new'), 1
    monkeypatch.setattr(auth, '_direct_sign_in', direct)
    with pytest.raises(ValueError, match='Continuation changed'):
        asyncio.run(auth.run('direct-sign-in', 'example.com', ['orders:read'], reference='first', port=1234))
    saved = auth._read(s.path)
    assert saved['refresh_token'] == 'new' and saved['grant_instance']
    assert 'fresh_authorization' not in s.records['first'].data
    asyncio.run(auth.run('refresh', 'example.com', []))
    assert auth._read(s.path)['refresh_token'] == 'rotated'


def test_receipt_linked_replacement_recovers_after_cleanup_failure(fresh_setup, monkeypatch):
    from poppy_agent.oauth import OAuthError
    s = fresh_setup
    saved = auth._pack(s.token('old'), 'example.com')
    saved['grant_instance'] = 'old-grant'
    auth._write(s.root, s.path, saved)
    calls = []
    original = auth.DeviceSignIn
    class Flow(original):
        async def revoke(self, token):
            calls.append(token.refresh_token)
            if len(calls) == 1:
                token.refresh_status = 'unknown'
                raise OAuthError('network_error')
            token.refresh_status = 'revoked'
    monkeypatch.setattr(auth, 'DeviceSignIn', Flow)
    with pytest.raises(auth._CleanupFailed):
        asyncio.run(auth.run('sign-in', 'example.com', ['orders:read'], reference='first', replace=True))
    new_grant = auth._read(s.path)['grant_instance']
    assert s.records['first'].data['fresh_authorization']['grant_instance'] == new_grant
    assert auth._read(s.path)['cleanup_pending']['refresh_token'] == 'old'
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert not s.reads
    asyncio.run(auth.run('cleanup', 'example.com', []))
    assert 'cleanup_pending' not in auth._read(s.path)
    assert calls == ['old', 'old']
    asyncio.run(auth.run('continue-conversation', 'example.com', [], reference='first'))
    assert len(s.reads) == 1
    assert s.records['first'].data['checkpoint']['account_key'] == new_grant
    assert any('Type READ' in prompt for prompt in s.prompts)
