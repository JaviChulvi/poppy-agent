import json

import pytest
from cryptography.hazmat.primitives.asymmetric import ec


def test_private_continuation_requires_delivered_event_and_parks_handle(monkeypatch, tmp_path, write_private_key):
    from types import SimpleNamespace

    import poppy_hermes.host as host_module
    from cryptography.hazmat.primitives import serialization
    from poppy_hermes.continuation import claim
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client',
                        'POPPY_KEY_PATH': str(key_path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'user',
                        'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(name, value)
    class Page:
        working = False
        has_more = False
        events = [{'id': 'ev1', 'type': 'authorization', 'scope': 'orders:read', 'error': 'insufficient_scope'}]
        def model_dump(self, **kwargs): return {'events': self.events, 'working': False, 'has_more': False}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain = domain
            self.cursor = 'cur1'
            self.conversation_id = 'cnv'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name': 'Example'}, document={'auth': {'scopes': {'orders:read': 'Read orders'}}})
            self.acked = False
        async def __aenter__(self): return self
        async def __aexit__(self, *_): self.closed = True
        async def send(self, text, **kwargs): return Page()
        def acknowledge_events(self): self.acked = True
        def export_checkpoint(self):
            assert self.acked
            return {'conversation_id': 'private-cid', 'cursor': self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        start = host.call('start', domain='example.com', text='Where is my order?')
        assert start['success'] and 'do not resend' in start['message'].lower()
        session = start['session']
        assert host.call('send', session=session, text='Where is my order?')['error'] == 'message_already_accepted'
        result = host.call('continue_privately', session=session)
        assert result['success'] and result['command'] == f"poppy-hermes-auth continue-conversation example.com --reference {result['reference']}"
        assert 'private-cid' not in json.dumps(result)
        assert host.call('read', session=session)['error'] == 'unknown_session'
        with claim('example.com', result['reference']) as item:
            assert item.data['checkpoint']['conversation_id'] == 'private-cid'
            assert item.data['authorization']['task'] == 'Where is my order?'
            assert item.data['authorization']['scope_descriptions'] == {'orders:read': 'Read orders'}
            item.update({**item.data, 'account_key': 'test-account'})
        with claim('example.com', result['reference']) as item:
            assert item.data['account_key'] == 'test-account'
            item.consume()
        with pytest.raises(ValueError):
            with claim('example.com', result['reference']): pass
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_receipts_bind_identity_expire_and_updates_survive_exception(monkeypatch, tmp_path):
    import sqlite3

    from poppy_hermes.continuation import claim, save
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client',
                        'POPPY_USER_ID': 'one', 'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(name, value)
    ref = save('example.com', {'cursor': 'private'}, {'scope': 'orders:read'})
    with pytest.raises(RuntimeError):
        with claim('example.com', ref) as item:
            item.update({**item.data, 'account_key': 'bound'})
            raise RuntimeError('process interrupted')
    with claim('example.com', ref) as item:
        assert item.data['account_key'] == 'bound'
    monkeypatch.setenv('POPPY_USER_ID', 'two')
    with pytest.raises(ValueError):
        with claim('example.com', ref): pass
    monkeypatch.setenv('POPPY_USER_ID', 'one')
    with sqlite3.connect(tmp_path / 'state' / 'continuations.sqlite3') as db:
        db.execute('UPDATE receipts SET expires = 0')
    with pytest.raises(ValueError):
        with claim('example.com', ref): pass


@pytest.mark.parametrize('error,working,has_more', [('new_error', True, True), ('insufficient_scope', False, False)])
def test_private_handoff_unknown_error_and_incomplete_page(monkeypatch, tmp_path, error, working, has_more, write_private_key):
    from types import SimpleNamespace

    import poppy_hermes.host as host_module
    from cryptography.hazmat.primitives import serialization
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(key_path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        events = [{'id':'event', 'type':'authorization', 'error':error, 'scope':'orders:read'}]
        def __init__(self): self.working, self.has_more = working, has_more
        def model_dump(self, **kwargs): return {'events':self.events, 'working':working, 'has_more':has_more}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.cursor = domain, 'cursor'
            self.conversation_id = 'cnv'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs): return Page()
        def acknowledge_events(self): self.acked = True
        def export_checkpoint(self):
            assert self.acked
            return {'cursor':self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        response = host.call('start', domain='example.com', text='Track order')
        assert response['success'] and 'do not resend' in response['message'].lower()
        if error == 'new_error': assert 'unrecognized' in response['message']
        assert host.call('continue_privately', session=response['session'])['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_rejected_auth_challenge_never_creates_receipt_or_retries(monkeypatch, tmp_path, write_private_key):
    import poppy_hermes.host as host_module
    from cryptography.hazmat.primitives import serialization

    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(key_path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    calls = []
    class Conversation:
        def __init__(self, domain, **kwargs): self.domain = domain
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs):
            calls.append(text)
            raise ProtocolError('Rejected', status_code=401, code='invalid_token')
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        response = host.call('start', domain='example.com', text='Track order')
        assert response['error'] == 'invalid_token' and 'not a delivered authorization event' in response['message']
        assert host.call('continue_privately', session=response['session'])['error'] == 'no_delivered_authorization'
        assert calls == ['Track order']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('advance,closed', [(True, False), (False, True)])
def test_private_handoff_invalidated_after_conversation_progress(monkeypatch, tmp_path, advance, closed, write_private_key):
    from types import SimpleNamespace

    import poppy_hermes.host as host_module
    from cryptography.hazmat.primitives import serialization
    key = ec.generate_private_key(ec.SECP256R1())
    path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        working = has_more = False
        def __init__(self, events, closed=False): self.events, self.closed = events, closed
        def model_dump(self, **kwargs): return {'events':self.events, 'closed':self.closed}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.conversation_id, self.cursor = domain, 'cnv', 'cur1'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs):
            return Page([{'id':'event','type':'authorization','error':'insufficient_scope','scope':'orders:read'}])
        async def read_events(self, **kwargs):
            if advance: self.cursor = 'cur2'
            return Page([], closed)
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor':self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        start = host.call('start', domain='example.com', text='Track order')
        assert host.call('read', session=start['session'])['success']
        assert host.call('continue_privately', session=start['session'])['error'] == 'no_delivered_authorization'
        assert not (tmp_path / 'state' / 'continuations.sqlite3').exists()
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_rejected_followup_preserves_delivered_authorization(monkeypatch, tmp_path, write_private_key):
    from types import SimpleNamespace

    import poppy_hermes.host as host_module
    from cryptography.hazmat.primitives import serialization

    from poppy_agent.conversation import ProtocolError
    key = ec.generate_private_key(ec.SECP256R1())
    path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        events = [{'id':'event','type':'authorization','error':'insufficient_scope','scope':'orders:read'}]
        working = has_more = False
        def model_dump(self, **kwargs): return {'events':self.events}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.conversation_id, self.cursor = domain, 'cnv', 'cur1'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs):
            if text == 'Other question': raise ProtocolError('rejected', code='invalid_token')
            return Page()
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor':self.cursor}
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        start = host.call('start', domain='example.com', text='Track order')
        assert host.call('send', session=start['session'], text='Other question')['error'] == 'invalid_token'
        assert host.call('continue_privately', session=start['session'])['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_closed_page_authorization_cannot_create_continuation(monkeypatch, tmp_path, write_private_key):
    from types import SimpleNamespace

    import poppy_hermes.host as host_module
    from cryptography.hazmat.primitives import serialization
    key = ec.generate_private_key(ec.SECP256R1())
    path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER':'1', 'POPPY_CLIENT_ID':'https://agent.example/client',
                        'POPPY_KEY_PATH':str(path), 'POPPY_KEY_ID':'key', 'POPPY_USER_ID':'user',
                        'POPPY_STATE_DIR':str(tmp_path / 'state')}.items(): monkeypatch.setenv(name, value)
    class Page:
        working = has_more = False
        events = [{'id':'event','type':'authorization','error':'insufficient_scope','scope':'orders:read'}]
        def model_dump(self, **kwargs): return {'events':self.events, 'closed':True}
    class Conversation:
        def __init__(self, domain, **kwargs):
            self.domain, self.conversation_id, self.cursor = domain, 'cnv', 'cur1'
            self.uncertain_message_id = self.uncertain_handoff = None
            self.company = SimpleNamespace(organization={'name':'Example'}, document={'auth':{}})
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def send(self, text, **kwargs): return Page()
        def acknowledge_events(self): pass
        def export_checkpoint(self): pytest.fail('closed conversation must not export')
    monkeypatch.setattr(host_module, 'SignedOutConversation', Conversation)
    host = host_module.Host()
    try:
        result = host.call('start', domain='example.com', text='Track order')
        assert result['success'] and result['reply']['closed'] is True
        assert host.call('continue_privately', session=result['session'])['error'] == 'no_delivered_authorization'
        assert not (tmp_path / 'state' / 'continuations.sqlite3').exists()
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize('invited', [False, True])
def test_direct_receipt_protects_parent_until_terminal_and_refresh(monkeypatch, invited, wrap_state):
    import poppy_hermes.continuation as store
    import poppy_hermes.host as hermes
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    checkpoint = {'account_key': None, 'conversation_id': 'parent', 'client_id': 'client'}
    calls = []
    data = {'kind': 'direct', 'status': 'pending', 'parent_checkpoint': checkpoint, 'child_id': None}
    def save(domain, parent, invitation):
        calls.append((domain, parent, invitation))
        return 'reference'
    monkeypatch.setattr(store, 'save_direct', save)
    monkeypatch.setattr(store, 'get_direct', lambda *args: data)
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = 'cursor'
        parent_closed = False
        parent_has_more = False
        parent_working = False
        pending_coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None
        output_pending = False
        direct_invitation = {'id': 'event', 'reason': 'Please join'} if invited else None
        def export_checkpoint(self): return dict(checkpoint)
        async def read_events(self, **kwargs):
            return SimpleNamespace(events=[], working=False, has_more=False, closed=False,
                                   model_dump=lambda **kwargs: {'events': [], 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
    from types import SimpleNamespace
    host = hermes.Host()
    host.sessions['handle'] = wrap_state(Parent())
    try:
        result = host.call('talk_directly', session='handle')
        assert result['success'] and result['reference'] == 'reference'
        assert calls[0][2] == ({'id': 'event', 'reason': 'Please join'} if invited else None)
        assert host.call('talk_directly', session='handle')['reference'] == 'reference' and len(calls) == 1
        for action in ('send', 'close', 'discard', 'handoff', 'execute', 'continue_privately'):
            assert host.call(action, session='handle', text='hello')['error'] == 'direct_conversation_pending'
        assert host.call('read', session='handle')['success']
        data.update(status='closed_confirmed', child_id='child')
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_parent_refresh_required'
        assert host.call('read', session='handle')['success']
        assert host.sessions['handle'].direct_reference is None
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_direct_terminal_is_explicit_opt_in(monkeypatch, wrap_state):
    import poppy_hermes.host as hermes
    monkeypatch.delenv('POPPY_TRUSTED_OPERATOR_TERMINAL', raising=False)
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    host = hermes.Host()
    host.sessions['handle'] = wrap_state(object())
    try:
        assert host.call('talk_directly', session='handle')['error'] == 'direct_terminal_not_configured'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_direct_model_action_never_accepts_human_text_or_event(monkeypatch):
    import json

    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    context = Context()
    module.register(context)
    class FailHost:
        def call(self, *a, **kw):
            pytest.fail('invalid direct input reached host')
    monkeypatch.setattr(module, 'Host', lambda **kw: FailHost())
    handler = context.tools['poppy_conversation']['handler']
    for extra in ({'text': 'hello'}, {'event_id': 'made-up'}, {'domain': 'other.example'}, {'retry': True}):
        result = json.loads(handler({'action': 'talk_directly', 'session': 'handle', **extra}))
        assert result['error'] == 'invalid_input'


def test_direct_missing_receipt_allows_only_safe_read_or_local_abandon(monkeypatch, wrap_state):
    from types import SimpleNamespace

    import poppy_hermes.continuation as store
    import poppy_hermes.host as hermes
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(store, 'get_direct', lambda *args: (_ for _ in ()).throw(ValueError('missing')))
    closed = []
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        direct_reference = 'reference'
        direct_parent_checkpoint = {'conversation_id': 'parent'}
        output_pending = False
        uncertain_message_id = None
        uncertain_handoff = None
        async def read_events(self, **kwargs):
            return SimpleNamespace(events=[], working=False, has_more=False, closed=False,
                model_dump=lambda **kwargs: {'events': [], 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
        async def __aexit__(self, *args): closed.append('local only')
    host = hermes.Host()
    host.sessions['handle'] = wrap_state(Parent())
    try:
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_status_unavailable'
        assert host.call('read', session='handle')['success']
        result = host.call('discard', session='handle')
        assert result['success'] and 'outcome remains unknown' in result['message']
        assert closed == ['local only'] and 'handle' not in host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


@pytest.mark.parametrize('oversized', [False, True])
def test_direct_invitation_must_be_delivered_before_receipt(monkeypatch, oversized, wrap_state):
    from types import SimpleNamespace

    import poppy_hermes.continuation as store
    import poppy_hermes.host as hermes
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    saved = []
    monkeypatch.setattr(store, 'save_direct', lambda domain, checkpoint, invitation: saved.append(invitation) or 'ref')
    event = {'type': 'user_requested', 'id': 'event', 'reason': 'Please join'}
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        pending_coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None
        output_pending = False
        async def read_events(self, **kwargs):
            reply = {'events': [event], 'working': False, 'has_more': False, 'closed': False}
            if oversized: reply['padding'] = 'x' * 17000
            return SimpleNamespace(events=[event], working=False, has_more=False, closed=False,
                                   model_dump=lambda **kwargs: reply)
        def acknowledge_events(self): pass
        def discard_pending_events(self): pass
        def export_checkpoint(self): return {'account_key': None, 'conversation_id': 'parent'}
    host = hermes.Host()
    host.sessions['handle'] = wrap_state(Parent())
    try:
        result = host.call('read', session='handle')
        if oversized:
            assert result['error'] == 'response_too_large'
            assert host.call('talk_directly', session='handle')['error'] == 'direct_parent_not_ready'
            assert not saved
        else:
            assert result['success'] and host.call('talk_directly', session='handle')['success']
            assert saved == [{'id': 'event', 'reason': 'Please join'}]
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_direct_parent_reads_confirm_only_matching_child(monkeypatch, wrap_state):
    from types import SimpleNamespace

    import poppy_hermes.continuation as store
    import poppy_hermes.host as hermes
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    data = {'kind': 'direct', 'status': 'open', 'parent_checkpoint': {'id': 'parent'}, 'child_id': 'child'}
    monkeypatch.setattr(store, 'get_direct', lambda *args: data)
    confirmations = []
    def confirm(domain, reference, child):
        if child != data['child_id']: raise ValueError('wrong child')
        confirmations.append(child)
        data['status'] = 'draining'
    monkeypatch.setattr(store, 'confirm_direct_closed', confirm)
    acknowledgements = []
    monkeypatch.setattr(store, 'retire_direct', lambda *args: acknowledgements.append(args))
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        direct_reference = 'reference'
        direct_parent_checkpoint = {'id': 'parent'}
        output_pending = False
        uncertain_message_id = None
        uncertain_handoff = None
        event = 'other'
        async def read_events(self, **kwargs):
            events = [{'type': 'direct_closed', 'conversation_id': self.event}]
            return SimpleNamespace(events=events, working=False, has_more=False, closed=False,
                model_dump=lambda **kwargs: {'events': events, 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
    host = hermes.Host()
    parent = Parent()
    host.sessions['handle'] = wrap_state(parent)
    try:
        assert host.call('read', session='handle')['success'] and not confirmations
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_conversation_pending'
        parent.event = 'child'
        assert host.call('read', session='handle')['success'] and confirmations == ['child']
        assert host.call('send', session='handle', text='hello')['error'] == 'direct_parent_refresh_required'
        assert acknowledgements == [('example.com', 'reference', {'id': 'parent'})] and data['status'] == 'draining'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


@pytest.mark.parametrize('condition', ['closed', 'working', 'more', 'uncertain', 'coverage', 'account'])
def test_direct_parent_preflight_fails_closed(monkeypatch, condition, wrap_state):
    import poppy_hermes.continuation as store
    import poppy_hermes.host as hermes
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(store, 'save_direct', lambda *args: pytest.fail('invalid parent must not create receipt'))
    class Parent:
        parent_closed = False
        parent_working = False
        parent_has_more = False
        output_pending = False
        pending_coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None
        def export_checkpoint(self): return {'account_key': 'bound' if condition == 'account' else None}
    parent = Parent()
    if condition == 'closed': parent.parent_closed = True
    if condition == 'working': parent.parent_working = True
    if condition == 'more': parent.parent_has_more = True
    if condition == 'uncertain': parent.uncertain_message_id = 'unknown'
    if condition == 'coverage': parent.pending_coverage = ('send',)
    host = hermes.Host()
    host.sessions['handle'] = wrap_state(parent)
    try:
        result = host.call('talk_directly', session='handle')
        assert result['error'] in ('direct_parent_not_ready', 'direct_parent_not_signed_out')
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)


def test_expired_unstarted_direct_reference_preserves_invitation(monkeypatch, wrap_state):
    from types import SimpleNamespace

    import poppy_hermes.continuation as store
    import poppy_hermes.host as hermes
    monkeypatch.setattr(hermes, 'identity_configured', lambda: True)
    monkeypatch.setattr(store, 'get_direct', lambda *args: (_ for _ in ()).throw(ValueError('expired')))
    data = {'kind': 'direct', 'status': 'not_created', 'parent_checkpoint': {'id': 'parent'},
            'child_id': None, 'parent_notification': 'none'}
    monkeypatch.setattr(store, 'cancel_expired_direct', lambda *args: data)
    monkeypatch.setattr(store, 'retire_direct', lambda *args: None)
    invitation = {'id': 'event', 'reason': 'Please join'}
    class Parent:
        domain = 'example.com'
        conversation_id = 'parent'
        cursor = None
        direct_reference = 'reference'
        direct_parent_checkpoint = {'id': 'parent'}
        direct_invitation = invitation
        output_pending = False
        uncertain_message_id = None
        uncertain_handoff = None
        async def read_events(self, **kwargs):
            return SimpleNamespace(events=[], working=False, has_more=False, closed=False,
                model_dump=lambda **kwargs: {'events': [], 'working': False, 'has_more': False, 'closed': False})
        def acknowledge_events(self): pass
    host = hermes.Host()
    parent = Parent()
    host.sessions['handle'] = wrap_state(parent)
    try:
        reply = host.call('read', session='handle')
        assert reply['success'] and reply['direct_settlement']['status'] == 'not_created'
        assert 'Ask the user' in reply['direct_settlement']['message']
        assert host.sessions['handle'].direct_reference is None and host.sessions['handle'].direct_invitation == invitation
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join(timeout=2)

