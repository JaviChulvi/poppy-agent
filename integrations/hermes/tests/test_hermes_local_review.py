import json

import pytest


@pytest.fixture
def local_coverage_host(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes.host as module

    from poppy_agent.conversation import ProtocolError
    monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setattr(module, '_identity', lambda domain: ('client', 'signer', 'user', None))
    class Conversation:
        def __init__(self, *args, **kwargs):
            self.sid = 'sid'
            self.cursor = self.conversation_id = self.uncertain_message_id = self.uncertain_handoff = None
            self.endpoint = 'https://example.com/conversation'
            self.company = SimpleNamespace(organization={'name':'Example', 'domain':'example.com'})
            self.coverage = {'excluded_tasks':[{'task':'Account closure', 'alternative':{'instructions':'Phone support'}}]}
            self.approved = None
            self.sent = []
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        def approve_task_coverage(self, callback, *, task):
            assert callback(self.coverage) is True
            self.approved = task
        async def send(self, text, wait):
            if self.approved != text:
                raise ProtocolError('review', code='coverage_required')
            self.sent.append(text)
            class Reply:
                def model_dump(self, **kwargs): return {}
            return Reply()
        async def read_events(self, **kwargs):
            self.cursor = 'new_cursor'
            class Page:
                events = []
                working = has_more = False
                def model_dump(self, **kwargs): return {'events': []}
            return Page()
    monkeypatch.setattr(module, 'SignedOutConversation', Conversation)
    host = module.Host()
    yield host
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_local_review_confirms_one_original_request_and_not_model_visible(local_coverage_host):
    host = local_coverage_host
    origin = ('local:session', 'session-id')
    pending = host.call('start', domain='example.com', text='Check order', origin=origin)
    assert pending['error'] == 'coverage_review_required'
    assert 'confirmation_code' not in pending and not host.sessions[pending['session']].conversation.sent
    handle = pending['session']
    review = host.review(handle, None, origin=origin)
    assert review['review']['task'] == 'Check order'
    assert review['review']['coverage'] == pending['task_coverage']
    code = review['confirmation_code']
    assert host.review(handle, code, origin=origin)['success']
    assert not host.sessions[handle].conversation.sent
    assert host.call('execute', session=handle, origin=origin)['success']
    assert host.sessions[handle].conversation.sent == ['Check order']
    assert not host.review(handle, code, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    again = host.call('send', session=handle, text='Check order', origin=origin)
    assert not again['success'] and host.sessions[handle].conversation.sent == ['Check order']


@pytest.mark.parametrize('wrong', [None, ('local:other', 'session-id'), ('local:session', 'other-id')])
def test_local_review_rejects_wrong_origin_and_unconfirmed_execution(local_coverage_host, wrong):
    host, origin = local_coverage_host, ('local:session', 'session-id')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    assert not host.review(handle, None, origin=wrong)['success']
    assert not host.call('execute', session=handle, origin=wrong)['success']
    assert host.sessions[handle].conversation.sent == []


@pytest.mark.parametrize('change', ['sid', 'coverage', 'pending', 'same_pending', 'cursor', 'conversation_id'])
def test_local_review_does_not_execute_stale_snapshot(local_coverage_host, change):
    host, origin = local_coverage_host, ('local:session', 'session-id')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    state = host.sessions[handle]
    conversation = state.conversation
    if change == 'cursor':
        conversation.conversation_id = 'existing'
        assert host.call('send', session=handle, text='Check order', origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    if change == 'sid': conversation.sid = 'changed'
    if change == 'cursor':
        assert host.call('read', session=handle, origin=origin)['success']
    if change == 'conversation_id': conversation.conversation_id = 'new_conversation'
    if change == 'coverage': conversation.coverage['excluded_tasks'][0]['task'] = 'Changed'
    if change == 'pending': state.pending_coverage = ('send', 'Different', *state.pending_coverage[2:])
    if change == 'same_pending': state.pending_coverage = tuple(item for item in state.pending_coverage)
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert conversation.sent == []


def test_local_review_invalid_expired_and_replayed_codes(local_coverage_host, monkeypatch):
    import poppy_hermes.host as module
    host, origin = local_coverage_host, ('local:session', 'session-id')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    code = host.review(handle, None, origin=origin)['confirmation_code']
    assert not host.review(handle, 'wrong', origin=origin)['success']
    assert not host.review(handle, code, origin=origin)['success']
    code = host.review(handle, None, origin=origin)['confirmation_code']
    expiry = host.sessions[handle].local_coverage_review['expires']
    monkeypatch.setattr(module.time, 'monotonic', lambda: expiry + 1)
    assert not host.review(handle, code, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert host.sessions[handle].conversation.sent == []


def test_local_review_command_rejects_environment_only_and_other_surfaces(local_coverage_host, monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as module
    host = local_coverage_host
    ident = {'platform': 'local', 'key': 'local:session', 'origin': None}
    delegated = {'child': False, 'fork': ''}
    class Context:
        profile_name = 'default'
        def __init__(self):
            self.tools, self.commands = {}, {}
            self.sessions = SimpleNamespace(identity=lambda: dict(ident))
        def session_surface(self): return 'gateway'
        def in_delegated_child(self): return delegated['child']
        def fork_origin(self): return delegated['fork']
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
        def register_command(self, name, handler, **kwargs): self.commands[name] = handler
    monkeypatch.setattr(module, 'Host', lambda **kw: host)
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    monkeypatch.setenv('HERMES_SESSION_ID', 'session-id')
    ctx = Context()
    module.register(ctx)
    command = ctx.commands['poppy-review']
    handle = json.loads(ctx.tools['poppy_conversation']['handler'](
        {'action': 'start', 'domain': 'example.com', 'text': 'Check order'}, session_id='session-id'
    ))['session']
    source = SimpleNamespace(platform=SimpleNamespace(value='local'), profile='default')
    kwargs = {'source': source, 'session_id': 'session-id', 'session_key': 'local:session', 'platform': 'local'}
    remote_err = json.loads(command(handle, **{**kwargs, 'platform': 'telegram'}))
    assert not remote_err['success'] and 'messaging chats' in remote_err['message']
    assert not json.loads(command(handle, **{**kwargs, 'session_id': ''}))['success']
    assert not json.loads(command(handle, **{**kwargs, 'session_key': 'wrong'}))['success']
    remote_source = SimpleNamespace(platform=SimpleNamespace(value='telegram'), profile='')
    assert not json.loads(command(handle, **{**kwargs, 'source': remote_source}))['success']
    delegated['child'] = True
    assert not json.loads(command(handle, **kwargs))['success']
    delegated['child'] = False
    ident['platform'] = ''
    assert not json.loads(command(handle, **kwargs))['success']
    ident['platform'] = 'local'
    review = json.loads(command(handle, **kwargs))
    assert review['success'] and review['confirmation_code']
    assert host.sessions[handle].conversation.sent == []


def test_local_review_cannot_be_adopted_by_foreign_origin(local_coverage_host):
    host = local_coverage_host
    owner, foreign = ('local:owner', 'one', ''), ('local:foreign', 'two', '')
    handle = host.call('start', domain='example.com', text='Original', origin=owner)['session']
    result = host.call('send', session=handle, text='Original', origin=foreign)
    assert not result['success']
    assert not host.review(handle, None, origin=foreign)['success']
    assert host.review(handle, None, origin=owner)['success']
    assert host.sessions[handle].conversation.sent == []


def test_local_review_disabled_and_bounded_full_display(local_coverage_host, monkeypatch):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    monkeypatch.delenv('POPPY_LOCAL_COVERAGE_REVIEW')
    handle = host.call('start', domain='example.com', text='Check', origin=origin)['session']
    assert not host.review(handle, None, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    handle = host.call('start', domain='example.com', text='Fresh', origin=origin)['session']
    conversation = host.sessions[handle].conversation
    conversation.coverage = {'excluded_tasks':[{'task':'Unsafe\x1b[31m\nline'}]}
    assert host.call('send', session=handle, text='Next', origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    rendered = json.dumps(review, ensure_ascii=True)
    assert '\\u001b' in rendered and '\\n' in rendered
    assert review['review']['coverage'] == conversation.coverage
    conversation.company.organization['name'] = 'x' * 16000
    assert host.call('send', session=handle, text='Oversized', origin=origin)['error'] == 'coverage_review_required'
    assert host.review(handle, None, origin=origin)['error'] == 'coverage_review_too_large'
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert conversation.sent == []


def test_local_review_model_execute_without_confirmation_is_refused(local_coverage_host):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    pending = host.call('start', domain='example.com', text='Check order', origin=origin)
    assert 'confirmation_code' not in pending
    assert not host.call('execute', session=pending['session'], origin=origin)['success']
    assert host.sessions[pending['session']].conversation.sent == []


def _prepare_uncertain_retry(host, origin, *, followup=False):
    from poppy_agent.conversation import OutcomeUnknown
    handle = host.call('start', domain='example.com', text='Original request', origin=origin)['session']
    conversation = host.sessions[handle].conversation
    if followup:
        conversation.conversation_id = 'cnv'
        assert host.call('send', session=handle, text='Original request', origin=origin)['error'] == 'coverage_review_required'
    async def lose_response(text, wait):
        conversation.uncertain_message_id = 'original-id'
        conversation.uncertain_text = text
        conversation.uncertain_send_kind = ('agent', None, None)
        conversation.uncertain_endpoint = conversation.endpoint
        conversation.uncertain_cursor = 'cursor1' if followup else None
        conversation.uncertain_wait = wait
        raise OutcomeUnknown('original-id')
    conversation.send = lose_response
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert host.call('execute', session=handle, origin=origin)['error'] == 'outcome_unknown'
    conversation._account_tokens = None
    conversation.retried = []
    def retryable_message():
        if (not conversation.uncertain_message_id or conversation.uncertain_send_kind != ('agent', None, None)
                or conversation._account_tokens is not None or conversation.uncertain_endpoint != conversation.endpoint):
            return None
        return {'id': conversation.uncertain_message_id, 'text': conversation.uncertain_text,
                'destination': conversation.uncertain_endpoint + ('/' + conversation.conversation_id + '/messages' if conversation.conversation_id else ''),
                'cursor': conversation.uncertain_cursor, 'wait': conversation.uncertain_wait}
    conversation.retryable_message = retryable_message
    async def retry_message():
        conversation.retried.append((conversation.uncertain_message_id, conversation.uncertain_text,
                                     conversation.uncertain_endpoint, conversation.uncertain_cursor))
        conversation.uncertain_message_id = None
        class Page:
            events = []
            working = has_more = False
            def model_dump(self, **kwargs): return {'events': []}
        return Page()
    conversation.retry_message = retry_message
    return handle, conversation


@pytest.mark.parametrize('followup', [False, True])
def test_local_review_explicit_uncertain_retry_reuses_original(local_coverage_host, followup):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin, followup=followup)
    held = host.call('retry_message', session=handle, origin=origin)
    assert held['error'] == 'coverage_review_required' and not conversation.retried
    review = host.review(handle, None, origin=origin)
    assert review['success']
    details = review['review']
    assert details['operation'] == 'retry_message' and details['task'] == 'Original request'
    assert details['message_id'] == 'original-id' and details['request_cursor'] == ('cursor1' if followup else None)
    assert details['wait'] == 10
    assert details['destination'] == 'https://example.com/conversation' + ('/cnv/messages' if followup else '')
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert not conversation.retried
    assert host.call('execute', session=handle, origin=origin)['success']
    assert conversation.retried == [('original-id', 'Original request', 'https://example.com/conversation', 'cursor1' if followup else None)]
    assert not host.call('execute', session=handle, origin=origin)['success']


@pytest.mark.parametrize('drift', ['id', 'text', 'endpoint', 'cursor', 'wait'])
def test_local_review_uncertain_retry_snapshot_drift_is_refused(local_coverage_host, drift):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin, followup=True)
    assert host.call('retry_message', session=handle, origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    field = {'id':'uncertain_message_id', 'text':'uncertain_text', 'endpoint':'uncertain_endpoint',
             'cursor':'uncertain_cursor', 'wait':'uncertain_wait'}[drift]
    setattr(conversation, field, 9 if drift == 'wait' else 'changed')
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert not conversation.retried


@pytest.mark.parametrize('kind', ['missing', 'human', 'account'])
def test_local_review_uncertain_retry_cannot_authorize_other_sends(local_coverage_host, kind):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin)
    if kind == 'missing': conversation.uncertain_message_id = None
    if kind == 'human': conversation.uncertain_send_kind = ('human', None, None)
    if kind == 'account': conversation._account_tokens = object()
    host.call('retry_message', session=handle, origin=origin)
    assert not host.review(handle, None, origin=origin)['success']
    assert not host.call('execute', session=handle, origin=origin)['success']
    assert not conversation.retried


def test_local_review_uncertain_retry_wrong_origin_cannot_confirm(local_coverage_host):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle, conversation = _prepare_uncertain_retry(host, origin)
    assert host.call('retry_message', session=handle, origin=origin)['error'] == 'coverage_review_required'
    review = host.review(handle, None, origin=origin)
    assert not host.review(handle, review['confirmation_code'], origin=('other', 'other', ''))['success']
    assert not conversation.retried
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert host.call('execute', session=handle, origin=origin)['success']
    assert len(conversation.retried) == 1


def test_local_review_consumed_does_not_block_no_exclusion_handoff(local_coverage_host, monkeypatch):
    host, origin = local_coverage_host, ('local:session', 'session-id', '')
    handle = host.call('start', domain='example.com', text='Check order', origin=origin)['session']
    review = host.review(handle, None, origin=origin)
    assert host.review(handle, review['confirmation_code'], origin=origin)['success']
    assert host.call('execute', session=handle, origin=origin)['success']
    conversation = host.sessions[handle].conversation
    conversation.coverage = {'excluded_tasks': []}
    conversation.company_host = 'example.com'
    calls = []
    async def handoff(*, request_id=None): calls.append(request_id)
    conversation.request_handoff = handoff
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'example.com')
    assert host.call('handoff', session=handle, origin=origin)['success']
    assert calls == [None]


@pytest.fixture
def local_operation_host(monkeypatch, wrap_state):
    import copy

    import poppy_hermes.host as module
    monkeypatch.setattr(module, 'identity_configured', lambda: True)
    class Conversation:
        sid = 'sid'
        cursor = 'cursor'
        conversation_id = 'conversation'
        company_host = 'example.com'
        parent_closed = parent_has_more = parent_working = needs_read = False
        operation_origin = ('local:key', 'session', 'profile')
        local_origin = None
        def __init__(self):
            self.proposal = {'company': 'Example', 'operation_id': 'op', 'revision': 'rev',
                             'terms': {'amount': 42}, 'expires_at': '2030-01-01T00:00:00Z'}
            self.sent = []
        def pending_operation(self): return copy.deepcopy(self.proposal)
        async def approve_operation(self, operation_id, revision, *, authorize, input_type):
            assert authorize(self.pending_operation()) is True
            assert (operation_id, revision, input_type) == ('op', 'rev', 'typed')
            self.sent.append((operation_id, revision))
        def discard_pending_events(self): pass
    host = module.Host()
    host.sessions['handle'] = wrap_state(Conversation())
    yield host
    host.loop.call_soon_threadsafe(host.loop.stop)
    host.thread.join()


def test_operation_human_review_sends_once_and_is_not_model_callable(local_operation_host):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    preview = host.call('operation_preview', session='handle', origin=origin)
    assert preview['success'] and 'confirmation_code' not in preview
    review = host.operation_review('handle', None, origin=origin)
    assert review['review'] == {'company_domain': 'example.com', 'proposal': host.sessions['handle'].conversation.proposal}
    assert not host.sessions['handle'].conversation.sent
    assert host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert host.sessions['handle'].conversation.sent == [('op', 'rev')]
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert not host.call('approve_operation', session='handle', origin=origin)['success']


@pytest.mark.parametrize('decision', ['deny', 'allow', 'local', 'unconfigured'])
def test_operation_confirmation_checks_coverage_of_actual_terms(local_operation_host, monkeypatch, decision):
    host = local_operation_host
    state = host.sessions['handle']
    conversation = state.conversation
    origin = state.operation_origin
    coverage = {'excluded_tasks': [{'task': 'Cancel appointments'}]}
    conversation.proposal.update(task='Check my appointment', coverage=coverage)
    conversation.proposal['terms'] = {'action': 'reschedule', 'time': '16:30'}
    calls = []
    if decision in ('allow', 'deny'):
        def policy(task, exclusions):
            calls.append((json.loads(task), exclusions))
            return decision == 'allow'
        host.authorize_coverage = policy
    elif decision == 'local':
        state.local_origin = origin
        monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    review = host.operation_review('handle', None, origin=origin)
    assert review['review']['proposal']['coverage'] == coverage
    result = host.operation_review('handle', review['confirmation_code'], origin=origin)
    assert result['success'] == (decision in ('allow', 'local'))
    assert bool(conversation.sent) == result['success']
    if calls:
        [(actual, exclusions)] = calls
        assert actual['terms'] == conversation.proposal['terms'] and exclusions == coverage


@pytest.mark.parametrize('change', ['proposal', 'sid', 'cursor', 'conversation_id', 'company_host', 'origin'])
def test_operation_review_rejects_changed_proposal_and_context(local_operation_host, change):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    review = host.operation_review('handle', None, origin=origin)
    state = host.sessions['handle']
    conversation = state.conversation
    if change == 'proposal': conversation.proposal['terms']['amount'] = 43
    elif change == 'origin': state.operation_origin = ('other', 'session', 'profile')
    else: setattr(conversation, change, 'changed')
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert not conversation.sent


def test_operation_review_decline_invalid_code_and_wrong_origin(local_operation_host):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    other = ('local:key', 'other', 'profile')
    assert not host.call('operation_preview', session='handle', origin=other)['success']
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    assert not host.operation_review('handle', None, origin=other)['success']
    review = host.operation_review('handle', None, origin=origin)
    assert not host.operation_review('handle', review['confirmation_code'], origin=other)['success']
    assert not host.operation_review('handle', 'bad-code', origin=origin)['success']
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    assert not host.sessions['handle'].conversation.sent


def test_operation_command_requires_trusted_local_human(local_operation_host, monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as module
    origin = ('local:key', 'session', 'profile')
    ident = {'platform': 'local', 'key': origin[0], 'origin': None}
    delegated = {'child': False}
    class Context:
        profile_name = origin[2]
        def __init__(self):
            self.commands = {}; self.tools = {}
            self.sessions = SimpleNamespace(identity=lambda: dict(ident))
        def session_surface(self): return 'gateway'
        def in_delegated_child(self): return delegated['child']
        def fork_origin(self): return ''
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
        def register_command(self, name, handler, **kwargs): self.commands[name] = handler
    monkeypatch.setattr(module, 'Host', lambda **kw: local_operation_host)
    ctx = Context(); module.register(ctx)
    assert json.loads(ctx.tools['poppy_conversation']['handler'](
        {'action': 'operation_preview', 'session': 'handle'}, session_id='session'
    ))['success']
    source = SimpleNamespace(platform=SimpleNamespace(value='local'), profile='profile')
    kwargs = {'source': source, 'session_id': 'session', 'session_key': 'local:key', 'platform': 'local'}
    command = ctx.commands['poppy-operation']
    for wrong in ({'platform': 'telegram'}, {'session_id': ''}, {'session_key': 'other'},
                  {'source': SimpleNamespace(platform=SimpleNamespace(value='telegram'), profile='profile')},
                  {'source': SimpleNamespace(platform=SimpleNamespace(value='local'), profile='other')}):
        assert not json.loads(command('handle', **{**kwargs, **wrong}))['success']
    delegated['child'] = True
    assert not json.loads(command('handle', **kwargs))['success']
    delegated['child'] = False
    display = 'Cambiar la cita al miércoles a las 16:30, 25 € · 予約変更 [click](https://evil.test) www.evil.test \x1b[31m\u202e'
    local_operation_host.sessions['handle'].operation_review['snapshot']['terms']['display'] = display
    local_operation_host.sessions['handle'].conversation.proposal['terms']['display'] = display
    raw = command('handle', **kwargs)
    assert 'miércoles a las 16:30, 25 € · 予約変更' in raw and '"company_domain"' in raw
    assert '\x1b' not in raw and r'\u001b' in raw and '\u202e' not in raw
    assert 'https://' not in raw and '[click]' not in raw and 'www.evil.test' not in raw
    assert json.loads(raw)['review']['proposal']['terms']['display'] == display
    review = json.loads(raw)
    assert review['review']['proposal']['terms']['amount'] == 42
    assert json.loads(command('handle ' + review['confirmation_code'], **kwargs))['success']
    assert local_operation_host.sessions['handle'].conversation.sent == [('op', 'rev')]


def test_operation_uncertain_submission_cannot_replay_review(local_operation_host):
    from poppy_agent.conversation import OutcomeUnknown
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    conversation = host.sessions['handle'].conversation
    async def uncertain(*args, **kwargs): raise OutcomeUnknown('message')
    conversation.approve_operation = uncertain
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    code = host.operation_review('handle', None, origin=origin)['confirmation_code']
    assert host.operation_review('handle', code, origin=origin)['error'] == 'operation_outcome_unknown'
    assert not host.operation_review('handle', code, origin=origin)['success']


def test_operation_expired_and_oversized_reviews_are_refused(local_operation_host, monkeypatch):
    import poppy_hermes.host as module
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    review = host.operation_review('handle', None, origin=origin)
    deadline = host.sessions['handle'].operation_review['expires']
    monkeypatch.setattr(module.time, 'monotonic', lambda: deadline + 1)
    assert not host.operation_review('handle', review['confirmation_code'], origin=origin)['success']
    host.sessions['handle'].conversation.proposal['terms']['large'] = 'x' * 16000
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    assert host.operation_review('handle', None, origin=origin)['error'] == 'operation_review_too_large'
    assert not host.sessions['handle'].conversation.sent


@pytest.mark.parametrize('field,value', [('needs_read', True), ('parent_has_more', True),
    ('parent_working', True), ('parent_closed', True), ('pending_authorization', {'scope': 'read'}),
    ('observed_direct_child', 'child'), ('direct_reference', 'child')])
def test_operation_waits_for_all_events_and_blocks_changed_state(local_operation_host, field, value):
    host = local_operation_host
    origin = ('local:key', 'session', 'profile')
    state = host.sessions['handle']
    setattr(state, field, value)
    assert host.call('operation_preview', session='handle', origin=origin)['error'] == 'operation_not_ready'
    setattr(state, field, False if field.startswith('parent_') or field == 'needs_read' else None)
    assert host.call('operation_preview', session='handle', origin=origin)['success']
    code = host.operation_review('handle', None, origin=origin)['confirmation_code']
    setattr(state, field, value)
    assert not host.operation_review('handle', code, origin=origin)['success']
    assert not state.conversation.sent


def test_hermes_local_origin_prefers_public_bound_session_env(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as module

    ident = {'platform': 'local', 'key': 'local:session-1', 'origin': None}
    surface = {'value': 'gateway'}
    ctx = SimpleNamespace(
        profile_name='work',
        sessions=SimpleNamespace(identity=lambda: dict(ident)),
        session_surface=lambda: surface['value'],
        in_delegated_child=lambda: False,
        fork_origin=lambda: '',
    )
    assert module._local_origin('session-1', ctx=ctx) == ('local:session-1', 'session-1', 'work')
    assert module._local_origin('', ctx=ctx) is None
    ident['platform'] = 'telegram'
    assert module._local_origin('session-1', ctx=ctx) is None
    # Standalone CLI surface works when gateway identity is empty
    ident.update(platform='', key='', origin=None)
    surface['value'] = 'cli'
    assert module._local_origin('cli-1', ctx=ctx) == ('cli-1', 'cli-1', 'work')
    # Non-CLI unbound context fails closed
    surface['value'] = 'api'
    assert module._local_origin('cli-1', ctx=ctx) is None


def test_hermes_review_and_operation_commands_expose_explicit_dispatch_signatures():
    import inspect

    import poppy_hermes as module

    class Context:
        def __init__(self):
            self.commands = {}

        def register_tool(self, **kwargs):
            pass

        def register_command(self, name, handler, **kwargs):
            self.commands[name] = handler

    ctx = Context()
    module.register(ctx)
    expected = {'raw_args', 'source', 'session_id', 'session_key', 'platform'}
    for name in ('poppy-review', 'poppy-operation'):
        params = inspect.signature(ctx.commands[name]).parameters
        assert set(params) == expected
        assert all(p.kind is not inspect.Parameter.VAR_KEYWORD for p in params.values())

