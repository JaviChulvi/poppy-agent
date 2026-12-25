import asyncio
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from poppy_hermes import account_direct, auth, continuation
from poppy_hermes import account_direct as console


@pytest.fixture
def env(monkeypatch, tmp_path):
    parent = {'version': 1, 'domain': 'example.com', 'client_id': 'client', 'issuer': 'issuer',
              'endpoint': 'https://example.com/conversations', 'user_id': 'user', 'account_key': 'grant',
              'conversation_id': 'parent', 'cursor': 'p1', 'protocol_version': '1.0'}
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


def test_bare_response_on_open_and_send_persists_checkpoint_and_requires_read(monkeypatch, tmp_path, capsys):
    """Account-bound direct open (201) and send (202) returning bare Response persist state cleanly and require --direct read."""
    import httpx
    from cryptography.hazmat.primitives.asymmetric import ec
    from poppy_hermes import auth as auth_module
    from poppy_hermes import continuation as cont_module

    import poppy_agent
    import poppy_agent.oauth as oauth_module
    import poppy_agent.session as session_module
    from poppy_agent import DiscoveryResult
    from poppy_agent.conversation import Response, Signer
    from poppy_agent.oauth import Tokens

    key = ec.generate_private_key(ec.SECP256R1())
    dpop_key = ec.generate_private_key(ec.SECP256R1())
    signer = Signer(key, 'k-acct-direct')
    company = DiscoveryResult(
        input_domain='shop.example',
        source_url='https://shop.example/.well-known/poppy.json',
        document_source_url='https://shop.example/.well-known/poppy.json',
        protocol_version='1.0',
        organization={'name': 'Shop', 'domain': 'shop.example'},
        interfaces={'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://shop.example/conversations'}]}},
        document={
            'protocol_version': '1.0',
            'organization': {'name': 'Shop', 'domain': 'shop.example'},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://shop.example/conversations'}]},
            'auth': {'issuer': 'https://shop.example'},
        },
        identifier='https://shop.example',
        protected_resource_metadata={'resource': 'https://shop.example', 'authorization_servers': ['https://shop.example']},
        issuer_metadata={
            'issuer': 'https://shop.example',
            'protected_resources': ['https://shop.example'],
            'grant_types_supported': ['authorization_code', 'refresh_token'],
            'authorization_endpoint': 'https://shop.example/authorize',
            'token_endpoint': 'https://shop.example/token',
            'revocation_endpoint': 'https://shop.example/revoke',
            'scopes_supported': ['orders:read'],
        },
    )

    counts = {'opens': 0, 'sends': 0, 'reads': 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/.well-known/poppy.json':
            return httpx.Response(200, json=company.document)
        if request.url.path == '/.well-known/oauth-protected-resource':
            return httpx.Response(200, json=company.protected_resource_metadata)
        if request.url.path == '/.well-known/oauth-authorization-server':
            return httpx.Response(200, json=company.issuer_metadata)
        if request.url.path.startswith('/.well-known/oauth-protected-resource/'):
            return httpx.Response(404)
        if request.url.path == '/conversations' and request.method == 'POST':
            counts['opens'] += 1
            return httpx.Response(201, json={'conversation_id': 'cnv_acct_child'})
        if request.url.path == '/conversations/cnv_acct_child/messages' and request.method == 'POST':
            counts['sends'] += 1
            return httpx.Response(202, json={'conversation_id': 'cnv_acct_child'})
        if request.url.path == '/conversations/cnv_acct_child/events' and request.method == 'GET':
            counts['reads'] += 1
            return httpx.Response(200, json={
                'conversation_id': 'cnv_acct_child',
                'cursor': f'cur_{counts["reads"]}',
                'has_more': False,
                'working': False,
                'closed': False,
                'handoff': 'none',
                'responder': 'human',
                'events': [{'id': f'e_{counts["reads"]}', 'type': 'message', 'created_at': '2026-10-08T19:03:00Z',
                            'message': {'id': f'm_{counts["reads"]}', 'role': 'company', 'author': {'type': 'human'}, 'text': 'Hello'}}],
            })
        return httpx.Response(404)

    async def resolve(_host):
        return ['93.184.216.34']

    state_dir = tmp_path / 'state'
    state_dir.mkdir(mode=0o700)
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://agent.example/client.json')
    monkeypatch.setenv('POPPY_USER_ID', 'user-1')
    monkeypatch.setenv('POPPY_STATE_DIR', str(state_dir))
    monkeypatch.setattr(console.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(console.sys.stdout, 'isatty', lambda: True)
    monkeypatch.setattr(console.fcntl, 'flock', lambda *a: None)
    monkeypatch.setattr(poppy_agent, '_rate_limits', {})
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(oauth_module, '_safe_client', lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(session_module, '_safe_client', lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(console, '_identity', lambda *a, **k: ('https://agent.example/client.json', signer, 'user-1', None))

    tok = Tokens(
        'tok-1', 'DPoP', 'ref-1', frozenset({'orders:read'}), dpop_key,
        issuer='https://shop.example', client_id='https://agent.example/client.json',
        resource=None, user_id='user-1',
    )
    stored = {
        'domain': 'shop.example', 'issuer': 'https://shop.example',
        'client_id': 'https://agent.example/client.json', 'user_id': 'user-1',
        'grant_instance': 'grant-1', 'refresh_status': 'ready',
    }
    monkeypatch.setattr(console, '_read', lambda _p: copy.deepcopy(stored))
    monkeypatch.setattr(console, '_unpack', lambda _v: tok)
    async def fake_refresh(_flow, token, _stored, _root, _path, _domain, *, scopes, resource):
        return token
    monkeypatch.setattr(console, '_refresh_and_save', fake_refresh)
    monkeypatch.setattr(console, '_words', lambda: 'Operator private message')

    parent_cp = {
        'version': 1, 'domain': 'shop.example', 'client_id': 'https://agent.example/client.json',
        'issuer': 'https://shop.example', 'endpoint': 'https://shop.example/conversations',
        'user_id': 'user-1', 'account_key': 'grant-1', 'conversation_id': 'cnv_parent',
        'cursor': 'cur_p1', 'protocol_version': '1.0',
    }
    ref = cont_module.save('shop.example', parent_cp, {'scope': 'orders:read'})
    with cont_module.claim('shop.example', ref) as r:
        d = copy.deepcopy(r.data)
        d['follow_up_ready'] = True
        r.update(d)

    def run_op(op: str):
        monkeypatch.setattr('builtins.input', lambda _p='': op.upper())
        with cont_module.claim('shop.example', ref) as rec:
            asyncio.run(console.run_account_direct('shop.example', op, rec, tmp_path, tmp_path / 'cred.json', 0))

    # 1. Bare 201 Response on open persists child_id + initial account-bound checkpoint with ready=False, intent=None
    run_op('open')
    with cont_module.claim('shop.example', ref) as rec:
        direct_state = rec.data['direct']
        assert counts['opens'] == 1
        assert direct_state['status'] == 'open'
        assert direct_state['ready'] is False
        assert direct_state['intent'] is None
        assert direct_state['child_id'] == 'cnv_acct_child'
        assert direct_state['child_checkpoint']['account_key'] == 'grant-1'
        assert direct_state['child_checkpoint']['cursor'] is None
    assert '--direct read' in capsys.readouterr().out

    # Cannot send before reading
    with pytest.raises(console.DirectConsoleError, match='strict read is required'):
        run_op('send')

    # 2. --direct read resumes from initial cursor=None checkpoint, fetches EventPage, unlocks ready=True
    run_op('read')
    with cont_module.claim('shop.example', ref) as rec:
        direct_state = rec.data['direct']
        assert counts['reads'] == 1
        assert direct_state['ready'] is True
        assert direct_state['child_checkpoint']['cursor'] == 'cur_1'

    # 3. Bare 202 Response on send persists ready=False, intent=None, retains cur_1, and requires --direct read
    run_op('send')
    with cont_module.claim('shop.example', ref) as rec:
        direct_state = rec.data['direct']
        assert counts['sends'] == 1
        assert direct_state['status'] == 'open'
        assert direct_state['ready'] is False
        assert direct_state['intent'] is None
        assert direct_state['child_checkpoint']['cursor'] == 'cur_1'
    with pytest.raises(console.DirectConsoleError, match='strict read is required'):
        run_op('send')
    run_op('read')
    with cont_module.claim('shop.example', ref) as rec:
        assert rec.data['direct']['ready'] is True
        assert rec.data['direct']['child_checkpoint']['cursor'] == 'cur_2'

    # 4. Also verify auth._finalize_continuation_page keeps follow_up_ready=False & does NOT settle parent on bare Response
    class _BareConv:
        def acknowledge_events(self): pass
        def export_checkpoint(self): return parent_cp
    class _Rec:
        def __init__(self, data):
            self.data = data
            self.consumed = False
        def update(self, data): self.data = copy.deepcopy(data)
        def consume(self): self.consumed = True

    bare_rec = _Rec({
        'checkpoint': parent_cp,
        'authorization': {'scope': 'orders:read'},
        'follow_up_pending': {'id': 'msg-1'},
        'closed_observed': True,
        'direct': {'status': 'closed_confirmed', 'intent': None},
    })
    auth_module._finalize_continuation_page(
        Response({'conversation_id': 'cnv_parent'}),
        _BareConv(),
        bare_rec,
        copy.deepcopy(bare_rec.data),
        {'scope': 'orders:read'},
        send_follow_up=True,
    )
    out = capsys.readouterr().out
    assert bare_rec.consumed is False
    assert 'follow_up_pending' not in bare_rec.data
    assert bare_rec.data['follow_up_ready'] is False
    assert bare_rec.data['closed_observed'] is True
    assert bare_rec.data['direct'].get('parent_settled') is not True
    assert 'continue reading' in out and '--send-follow-up' not in out


@pytest.mark.parametrize('condition', ['closed', 'expired'])
@pytest.mark.parametrize('retry', [True, False])
def test_route_only_allows_existing_opening_after_parent_closed_or_expired(monkeypatch, tmp_path, condition, retry):
    data = {'checkpoint': {'account_key': 'grant'}, 'follow_up_ready': condition != 'closed'}
    if condition == 'closed':
        data['closed_observed'] = True
    if retry:
        data['direct'] = {'status': 'opening', 'intent': {'operation': 'open', 'id': 'original'}}
    receipt = SimpleNamespace(data=data, expired=condition == 'expired')
    @contextmanager
    def claim(*args):
        yield receipt
    calls = []
    async def run(domain, operation, claimed, root, path, lock_fd):
        # A fresh expired opening reaches the console, which performs the TTL guard.
        if claimed.expired and not retry:
            raise continuation.DirectConsoleError('expired')
        calls.append((operation, claimed))
    monkeypatch.setattr(continuation, 'claim', claim)
    monkeypatch.setattr(account_direct, 'run_account_direct', run)
    async def invoke():
        await auth._continue_locked(tmp_path, tmp_path / 'grant', 'example.com', 'ref', False, 1, direct='open')
    if retry:
        asyncio.run(invoke())
        assert calls == [('open', receipt)]
    else:
        with pytest.raises(continuation.DirectConsoleError):
            asyncio.run(invoke())
        assert not calls


@pytest.mark.parametrize('direct_state', [
    {'status': 'closed_confirmed', 'parent_settled': 'truthy', 'intent': None},
    {'status': 'closed_confirmed', 'parent_settled': True, 'intent': {'operation': 'send', 'id': 'x'}},
])
def test_account_direct_open_rejects_unsettled_or_nonbool_parent_settled(monkeypatch, tmp_path, direct_state):
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(account_direct.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(account_direct.sys.stdout, 'isatty', lambda: True)
    receipt = SimpleNamespace(
        expired=False,
        data={'checkpoint': {'account_key': 'grant'}, 'direct': direct_state},
    )
    with pytest.raises(continuation.DirectConsoleError, match='already exists'):
        asyncio.run(account_direct.run_account_direct('example.com', 'open', receipt, tmp_path, tmp_path / 'oauth.json', 1))
