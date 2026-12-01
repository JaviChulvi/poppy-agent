import asyncio
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from poppy_hermes import account_direct as console


@pytest.fixture
def env(monkeypatch, tmp_path):
    parent = dict(version=1, domain='example.com', client_id='client', issuer='issuer',
                  endpoint='https://example.com/conversations', user_id='user', account_key='grant',
                  conversation_id='parent', cursor='p1', protocol_version='1.0')
    checkpoint = dict(parent, conversation_id='child', cursor='c1')
    class Receipt:
        reference = 'ref'
        expired = False
        def __init__(self):
            self.data = {'checkpoint': parent, 'authorization': {'scope': 'orders:read'}}
            self.history = []
        def update(self, data):
            self.data = copy.deepcopy(data)
            self.history.append(copy.deepcopy(data))
    receipt = Receipt()
    stored = {'domain': 'example.com', 'issuer': 'issuer', 'client_id': 'client', 'user_id': 'user',
              'grant_instance': 'grant', 'refresh_status': 'ready'}
    token = SimpleNamespace(grant_scopes={'orders:read'}, scopes={'orders:read'},
                            resource='https://example.com/conversations', refresh_status='ready')
    changes = {'credential': stored, 'calls': [], 'page': SimpleNamespace(events=[], closed=False, has_more=False, working=False,
                         model_dump=lambda **kw: {'events': []}), 'input': None, 'fail': False}
    class Child:
        def __init__(self, *args, **kwargs): pass
        endpoint = parent['endpoint']
        domain = 'example.com'
        company = SimpleNamespace(organization='Example')
        cursor = None
        conversation_id = None
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def bind_direct_parent(self, cp): return cp['conversation_id']
        def resume_checkpoint(self, cp): self.conversation_id, self.cursor = cp['conversation_id'], cp['cursor']
        async def task_coverage(self): return {'excluded_tasks': []}
        async def account_resource(self): return token.resource
        def approve_task_coverage(self, callback, *, task):
            assert callback({'excluded_tasks': []}) and not callback({'excluded_tasks': ['changed']})
        async def attach_account(self, t, *, account_key, required_scopes, authorize_account):
            assert account_key == 'grant' and required_scopes == {'orders:read'}
            self.approve = authorize_account
        def check(self, method, url, body):
            assert self.approve(method, url, body)
            assert not self.approve(method, url, {'wrong': True})
            assert not self.approve(method, url.replace('example.com', 'evil.example'), body)
            changes['calls'].append((method, url, body))
            if changes['fail']: raise TimeoutError('unknown')
        async def start_direct(self, parent_id, *, text, request_id):
            assert receipt.data['direct']['intent']['id'] == request_id
            self.check('POST', self.endpoint + '?wait=10', {'id': request_id, 'message': {'author': {'type': 'human'}, 'text': text}, 'parent_conversation_id': parent_id})
            self.conversation_id = 'child'
            return changes['page']
        async def send_user(self, text, *, message_id):
            assert receipt.data['direct']['intent']['id'] == message_id
            self.check('POST', self.endpoint + '/child/messages?wait=10&cursor=c1', {'id': message_id, 'message': {'author': {'type': 'human'}, 'text': text}})
            return changes['page']
        async def read_events(self, *, wait, allow_cursor_replay):
            assert wait == 10 and allow_cursor_replay is False
            self.check('GET', self.endpoint + '/child/events?wait=10&cursor=c1', None)
            return changes['page']
        async def close(self, *, request_id):
            assert receipt.data['direct']['status'] == 'closing'
            self.check('POST', self.endpoint + '/child/close', {'id': request_id})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return checkpoint
        def export_read_checkpoint(self): return dict(checkpoint, version=2)
    class Flow:
        def __init__(self, *a, **kw): pass
        async def refresh(self, t, **kwargs):
            assert changes['credential']['refresh_status'] == 'unknown'
            return t
        async def aclose(self): pass
    @contextmanager
    def claim(*a): yield receipt
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(console.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(console.sys.stdout, 'isatty', lambda: True)
    monkeypatch.setattr(console.fcntl, 'flock', lambda *a: None)
    monkeypatch.setattr(console, 'claim', claim)
    monkeypatch.setattr(console, '_identity', lambda *a, **k: ('client', None, None, None))
    monkeypatch.setattr(console, '_read', lambda p: copy.deepcopy(changes['credential']))
    monkeypatch.setattr(console, '_write', lambda root, path, value: changes.update(credential=copy.deepcopy(value)))
    monkeypatch.setattr(console, '_unpack', lambda value: token)
    monkeypatch.setattr('poppy_hermes.auth._write', lambda root, path, value: changes.update(credential=copy.deepcopy(value)))
    monkeypatch.setattr('poppy_hermes.auth._pack', lambda t, d, **kw: dict(stored, refresh_status=t.refresh_status))
    monkeypatch.setattr(console, 'SignedOutConversation', Child)
    monkeypatch.setattr(console, 'DeviceSignIn', Flow)
    monkeypatch.setattr(console, '_words', lambda: 'my exact words\n')
    monkeypatch.setattr(console.secrets, 'token_urlsafe', lambda _: 'request-id')
    monkeypatch.setattr('builtins.input', lambda prompt: changes['input'](prompt) if changes['input'] else prompt.split('Type ')[1].split(':')[0])
    def invoke(op): return asyncio.run(console.run_account_direct('example.com', op, receipt, tmp_path, tmp_path / 'credential', 5))
    def open_state(intent=None, status='open'):
        receipt.data['direct'] = {'status': status, 'ready': intent is None, 'intent': intent,
                                  'child_id': 'child', 'child_checkpoint': checkpoint}
    return SimpleNamespace(receipt=receipt, changes=changes, invoke=invoke, open_state=open_state)


def test_open_and_exact_request(env):
    env.invoke('open')
    assert env.receipt.data['direct']['status'] == 'open'
    assert env.receipt.data['direct']['child_id'] == 'child'
    assert env.changes['calls'][0][2]['message']['text'] == 'my exact words\n'


@pytest.mark.parametrize('operation', ['send', 'close', 'read'])
def test_each_existing_child_operation(env, operation):
    env.open_state()
    env.invoke(operation)
    assert len(env.changes['calls']) == 1
    assert env.receipt.data['direct']['status'] == ('closing' if operation == 'close' else 'open')


def test_uncertain_open_is_not_replayed(env):
    env.changes['fail'] = True
    with pytest.raises(TimeoutError): env.invoke('open')
    assert env.receipt.data['direct']['intent']['id'] == 'request-id'
    env.changes['fail'] = False
    env.invoke('open')
    assert len(env.changes['calls']) == 2
    assert env.changes['calls'][0] == env.changes['calls'][1]
    assert env.receipt.data['direct']['status'] == 'open'


@pytest.mark.parametrize('closed,matched', [(False, False), (False, True), (True, False), (True, True)])
def test_unknown_send_requires_proof(env, closed, matched):
    env.open_state(intent={'operation': 'send', 'id': 'pending'})
    events = [{'type': 'message', 'message': {'id': 'pending', 'role': 'user', 'author': {'type': 'human'}}}] if matched else []
    env.changes['page'].events = events
    env.changes['page'].closed = closed
    env.invoke('read')
    assert (env.receipt.data['direct']['intent'] is None) == matched


@pytest.mark.parametrize('change', ['receipt', 'credential'])
def test_changes_during_approval_refuse_request(env, change):
    env.open_state()
    def approve(prompt):
        if change == 'receipt': env.receipt.data['unrelated'] = True
        else: env.changes['credential']['grant_instance'] = 'different'
        return 'READ'
    env.changes['input'] = approve
    with pytest.raises(ValueError, match='changed during review'): env.invoke('read')
    assert not env.changes['calls']


def test_declined_approval_sends_nothing(env):
    env.open_state()
    env.changes['input'] = lambda _: ''
    env.invoke('close')
    assert not env.changes['calls']
    assert env.receipt.data['direct']['status'] == 'open'


def test_retry_requires_original_words(env, monkeypatch):
    env.changes['fail'] = True
    with pytest.raises(TimeoutError): env.invoke('open')
    monkeypatch.setattr(console, '_words', lambda: 'different')
    env.changes['fail'] = False
    with pytest.raises(console.DirectConsoleError, match='does not match'): env.invoke('open')
    assert len(env.changes['calls']) == 1


def test_legacy_open_without_digest_cannot_retry(env):
    env.receipt.data['direct'] = {'status': 'opening', 'intent': {'operation': 'open', 'id': 'old'}}
    with pytest.raises(console.DirectConsoleError, match='cannot be reconstructed'): env.invoke('open')
    assert not env.changes['calls']


@pytest.mark.parametrize('condition', ['closed', 'expired'])
def test_retry_open_after_parent_closed_or_expired(env, condition):
    env.changes['fail'] = True
    with pytest.raises(TimeoutError): env.invoke('open')
    original = env.changes['calls'][0]
    if condition == 'closed': env.receipt.data['closed_observed'] = True
    else: env.receipt.expired = True
    env.changes['fail'] = False
    env.invoke('open')
    assert env.changes['calls'][-1] == original
    assert env.receipt.data['direct']['status'] == 'open'


@pytest.mark.parametrize('condition', ['closed', 'expired'])
def test_fresh_open_after_parent_closed_or_expired_is_blocked(env, condition):
    if condition == 'closed': env.receipt.data['closed_observed'] = True
    else: env.receipt.expired = True
    with pytest.raises(console.DirectConsoleError): env.invoke('open')
    assert env.changes['calls'] == []


@pytest.mark.parametrize('operation', ['read', 'close'])
def test_child_recovery_after_parent_closed(env, operation):
    env.open_state()
    env.receipt.data['closed_observed'] = True
    env.invoke(operation)
    assert len(env.changes['calls']) == 1


@pytest.mark.parametrize('operation', ['open', 'send'])
def test_parent_closed_blocks_child_writes(env, operation):
    env.open_state()
    env.receipt.data['closed_observed'] = True
    with pytest.raises(console.DirectConsoleError, match='parent conversation is closed'):
        env.invoke(operation)
    assert not env.changes['calls']


@pytest.mark.parametrize('operation', ['read', 'close'])
def test_child_challenge_allows_recovery_with_original_grant(env, operation):
    env.open_state()
    env.receipt.data['direct']['authorization_pending'] = True
    env.invoke(operation)
    assert env.receipt.data['direct']['authorization_pending'] is True
    assert len(env.changes['calls']) == 1


def test_child_challenge_blocks_send_and_preserves_new_challenge(env):
    env.open_state()
    env.changes['page'].events = [{'type': 'authorization'}]
    env.invoke('read')
    assert env.receipt.data['direct']['authorization_pending'] is True
    with pytest.raises(console.DirectConsoleError, match='new scope consent is not supported'):
        env.invoke('send')
    assert len(env.changes['calls']) == 1


@pytest.mark.parametrize('operation,method', [('open', 'start_direct'), ('send', 'send_user'), ('close', 'close')])
def test_definite_rejection_restores_previous_child_state(env, monkeypatch, operation, method):
    from poppy_agent.conversation import ProtocolError
    if operation != 'open':
        env.open_state()
    before = copy.deepcopy(env.receipt.data)
    async def reject(*args, **kwargs):
        raise ProtocolError('rejected', status_code=400, code='invalid_request')
    monkeypatch.setattr(console.SignedOutConversation, method, reject)
    with pytest.raises(ProtocolError):
        env.invoke(operation)
    assert env.receipt.data == before


def test_definite_retry_rejection_preserves_original_open_uncertainty(env, monkeypatch):
    from poppy_agent.conversation import ProtocolError
    env.changes['fail'] = True
    with pytest.raises(TimeoutError):
        env.invoke('open')
    before = copy.deepcopy(env.receipt.data)
    async def reject(*args, **kwargs):
        raise ProtocolError('rejected', status_code=400, code='invalid_request')
    monkeypatch.setattr(console.SignedOutConversation, 'start_direct', reject)
    with pytest.raises(ProtocolError):
        env.invoke('open')
    assert env.receipt.data == before


def test_rate_limit_restores_state_and_defers_requests(env, monkeypatch):
    from poppy_agent.conversation import RetryLater
    env.open_state()
    before = copy.deepcopy(env.receipt.data['direct'])
    async def reject(*args, **kwargs):
        raise RetryLater(60)
    monkeypatch.setattr(console.SignedOutConversation, 'send_user', reject)
    with pytest.raises(RetryLater):
        env.invoke('send')
    assert env.receipt.data['direct'] == before
    assert env.receipt.data['retry_at'] > console.time.time()
    with pytest.raises(console.DirectConsoleError, match='wait'):
        env.invoke('read')
