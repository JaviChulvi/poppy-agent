import asyncio
import copy
import io
from types import SimpleNamespace

import pytest
from poppy_hermes import direct


def test_exact_terminal_text(monkeypatch):
    monkeypatch.setattr(direct.sys, 'stdin', io.StringIO('  café\n第二行\n\n'))
    assert direct._words() == '  café\n第二行\n\n'


def test_receipt_updates_copy_before_mutating():
    class Receipt:
        data = {'status': 'pending'}
        def update(self, value):
            assert self.data == {'status': 'pending'}
            self.data = value
    receipt = Receipt()
    direct._save(receipt, status='opening', intent={'operation': 'open', 'id': 'fixed'})
    assert receipt.data['intent']['id'] == 'fixed'


def test_review_requires_explicit_decision_and_binds_actual_coverage(monkeypatch):
    class Conversation:
        async def task_coverage(self):
            return {'excluded_tasks': [{'task': 'payment'}]}
        def approve_task_coverage(self, authorize, *, task):
            assert task == 'question'
            assert authorize({'excluded_tasks': [{'task': 'payment'}]})
            assert not authorize({'excluded_tasks': []})
            self.approved = True
    conversation = Conversation()
    monkeypatch.setattr('builtins.input', lambda _: 'ALLOW')
    assert asyncio.run(direct._review(conversation, 'question'))
    assert conversation.approved
    monkeypatch.setattr('builtins.input', lambda _: 'NO')
    assert not asyncio.run(direct._review(conversation, 'question'))


def test_company_output_must_be_delivered_before_acknowledgement(capsys):
    class Conversation:
        def acknowledge_events(self):
            assert 'Company response' in capsys.readouterr().out
            self.acknowledged = True
    conversation = Conversation()
    page = SimpleNamespace(model_dump=lambda **kwargs: {'text': '\x1b[31mprivate'})
    direct._delivered(conversation, page)
    assert conversation.acknowledged


def test_large_response_is_delivered_before_acknowledgement(capsys):
    class Conversation:
        def acknowledge_events(self):
            assert 'x' * 30001 in capsys.readouterr().out
            self.acknowledged = True
    conversation = Conversation()
    page = SimpleNamespace(model_dump=lambda **kwargs: {'text': 'x' * 30001})
    direct._delivered(conversation, page)
    assert conversation.acknowledged


def test_failed_output_never_acknowledges(monkeypatch):
    class Broken(io.StringIO):
        def write(self, value): raise OSError('terminal closed')
    monkeypatch.setattr(direct.sys, 'stdout', Broken())
    class Conversation:
        def acknowledge_events(self): pytest.fail('unseen data was acknowledged')
    page = SimpleNamespace(model_dump=lambda **kwargs: {'text': 'hello'})
    with pytest.raises(OSError):
        direct._delivered(Conversation(), page)


def test_oversized_response_never_acknowledged():
    class Conversation:
        def acknowledge_events(self):
            pytest.fail('unseen data was acknowledged')
    page = SimpleNamespace(model_dump=lambda **kwargs: {'text': 'x' * (7 * 1024 * 1024)})
    with pytest.raises(ValueError, match='too large'):
        direct._delivered(Conversation(), page)


@pytest.mark.parametrize('working', [False, True])
@pytest.mark.parametrize('retry,rejected', [(False, False), (True, False), (False, True), (True, True)])
def test_invitation_opens_company_first_and_persists_before_send(monkeypatch, retry, rejected, working):
    import contextlib

    from poppy_hermes import continuation

    class TTY(io.StringIO):
        def isatty(self): return True
    monkeypatch.setattr(direct.sys, 'stdin', TTY())
    monkeypatch.setattr(direct.sys, 'stdout', TTY())
    monkeypatch.setenv('POPPY_TRUSTED_OPERATOR_TERMINAL', '1')
    replies = iter(['RETRY' if retry else 'JOIN', 'LEAVE'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    parent = {'account_key': None, 'endpoint': 'https://example.test/conversations'}
    class Receipt:
        data = {'kind': 'direct', 'status': 'pending', 'parent_checkpoint': parent,
                'invitation': {'id': 'event1', 'reason': 'Please join'}, 'parent_notification': 'none'}
        if retry:
            data['status'] = 'opening'
            data['intent'] = {'operation': 'open', 'id': 'original-id'}
        def update(self, value): self.data = copy.deepcopy(value)
    receipt = Receipt()
    @contextlib.contextmanager
    def claim(*args): yield receipt
    monkeypatch.setattr(continuation, 'claim_direct', claim)
    monkeypatch.setattr(continuation, 'direct_terminal_lock', claim)
    monkeypatch.setattr(direct, '_identity', lambda _: ('client', 'signer', 'user', None))
    calls = []
    class Conversation:
        def __init__(self, *args, **kwargs): pass
        endpoint = parent['endpoint']
        issuer = 'issuer'
        user_id = 'user'
        client_id = 'client'
        domain = 'example.test'
        company = SimpleNamespace(organization='Company')
        conversation_id = None
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def resume_checkpoint(self, value): self.conversation_id = 'parent'
        def bind_direct_parent(self, value): return 'parent'
        async def task_coverage(self): return None
        def approve_task_coverage(self, callback, *, task): assert callback(None)
        async def start_direct(self, parent_id, **kwargs):
            assert receipt.data['status'] == 'opening'
            assert receipt.data['intent']['id'] == kwargs['request_id']
            assert parent_id == 'parent' and kwargs['text'] is None
            assert kwargs['user_requested_event_id'] == 'event1'
            if retry: assert kwargs['request_id'] == 'original-id'
            calls.append(kwargs)
            if rejected:
                raise direct.ProtocolError('rejected', status_code=400, code='invalid_request')
            self.conversation_id = 'child'
            return SimpleNamespace(closed=working, has_more=False, working=working,
                                   model_dump=lambda **kw: {'events': []})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'conversation_id': 'child'}
    monkeypatch.setattr(direct, 'SignedOutConversation', Conversation)
    if retry and rejected:
        with pytest.raises(direct.ProtocolError):
            asyncio.run(direct.run_direct('example.test', 'ref'))
        assert receipt.data['status'] == 'opening' and receipt.data['intent']['id'] == 'original-id'
    else:
        asyncio.run(direct.run_direct('example.test', 'ref'))
        if rejected:
            assert receipt.data['status'] == 'not_created' and receipt.data['rejection'] == 'invalid_request'
        else:
            assert receipt.data['status'] == ('draining' if working else 'open') and receipt.data['intent'] is None
    assert len(calls) == 1


def test_direct_requires_operator_terminal(monkeypatch):
    monkeypatch.delenv('POPPY_TRUSTED_OPERATOR_TERMINAL', raising=False)
    with pytest.raises(ValueError, match='trusted private operator terminal'):
        asyncio.run(direct.run_direct('example.test', 'ref'))


def test_closing_read_persists_delivered_cursor_without_reopening():
    class Receipt:
        data = {'status': 'closing', 'intent': {'operation': 'close', 'id': 'fixed'}}
        def update(self, value): self.data = value
    class Conversation:
        _close_accepted = True
        async def read_events(self, *, wait, allow_cursor_replay):
            assert not allow_cursor_replay
            return SimpleNamespace(closed=False, has_more=True, working=True,
                                   model_dump=lambda **kw: {'events': []})
        def acknowledge_events(self): self.delivered = True
        def export_read_checkpoint(self):
            assert self.delivered
            return {'cursor': 'next'}
    receipt = Receipt()
    assert not asyncio.run(direct._read(Conversation(), receipt))
    assert receipt.data['status'] == 'closing'
    assert receipt.data['intent']['id'] == 'fixed'
    assert receipt.data['child_checkpoint']['cursor'] == 'next'


def test_unknown_send_read_keeps_intent_and_advances_only_delivered_cursor():
    class Receipt:
        data = {'status': 'open', 'intent': {'operation': 'send', 'id': 'fixed'}}
        def update(self, value): self.data = value
    class Conversation:
        async def read_events(self, *, wait, allow_cursor_replay):
            assert not allow_cursor_replay
            return SimpleNamespace(closed=False, has_more=False, working=False,
                                   model_dump=lambda **kw: {'events': []})
        def acknowledge_events(self): self.delivered = True
        def export_checkpoint(self):
            assert self.delivered
            return {'cursor': 'next'}
    receipt = Receipt()
    assert asyncio.run(direct._read(Conversation(), receipt))
    assert receipt.data['intent'] == {'operation': 'send', 'id': 'fixed'}
    assert receipt.data['child_checkpoint']['cursor'] == 'next'


def test_closed_pages_are_drained_before_receipt_completes(capsys):
    class Receipt:
        data = {'status': 'open', 'intent': None}
        def update(self, value):
            if value['status'] == 'closed_confirmed':
                assert 'last private reply' in capsys.readouterr().out
            self.data = value
    pages = iter([
        SimpleNamespace(closed=True, has_more=True, working=False,
                        model_dump=lambda **kw: {'events': [{'text': 'first reply'}]}),
        SimpleNamespace(closed=True, has_more=False, working=False,
                        model_dump=lambda **kw: {'events': [{'text': 'last private reply'}]}),
    ])
    class Conversation:
        async def read_events(self, *, wait, allow_cursor_replay):
            assert not allow_cursor_replay
            return next(pages)
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor': 'first'}
        def export_read_checkpoint(self): raise ValueError('not locally closed')
    receipt, conversation = Receipt(), Conversation()
    assert not asyncio.run(direct._read(conversation, receipt))
    assert receipt.data['status'] == 'draining'
    assert receipt.data['child_checkpoint']['cursor'] == 'first'
    assert not asyncio.run(direct._read(conversation, receipt))
    assert receipt.data['status'] == 'closed_confirmed'


def test_empty_coverage_does_not_prompt_for_extra_approval(monkeypatch):
    class Conversation:
        async def task_coverage(self): return {'excluded_tasks': []}
        def approve_task_coverage(self, authorize, *, task): assert authorize({'excluded_tasks': []})
    monkeypatch.setattr('builtins.input', lambda _: pytest.fail('unexpected extra approval'))
    assert asyncio.run(direct._review(Conversation(), 'hello'))


def test_closed_but_working_send_keeps_cursor_for_followup(monkeypatch):
    class Receipt:
        data = {'status': 'open', 'intent': None}
        def update(self, value): self.data = value
    class Conversation:
        async def task_coverage(self): return None
        def approve_task_coverage(self, callback, *, task): assert callback(None)
        async def send_user(self, text, *, message_id):
            return SimpleNamespace(closed=True, has_more=False, working=True,
                                   model_dump=lambda **kw: {'events': []})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor': 'next'}
    answers = iter(['SEND', 'LEAVE'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    monkeypatch.setattr(direct, '_words', lambda: 'hello')
    receipt = Receipt()
    asyncio.run(direct._loop(Conversation(), receipt, ready=True))
    assert receipt.data['status'] == 'draining'
    assert receipt.data['child_checkpoint']['cursor'] == 'next'


def test_closed_but_working_read_does_not_finish():
    class Receipt:
        data = {'status': 'open', 'intent': None}
        def update(self, value): self.data = value
    class Conversation:
        async def read_events(self, *, wait, allow_cursor_replay):
            return SimpleNamespace(closed=True, has_more=False, working=True,
                                   model_dump=lambda **kw: {'events': []})
        def acknowledge_events(self): pass
        def export_checkpoint(self): return {'cursor': 'next'}
    receipt = Receipt()
    assert not asyncio.run(direct._read(Conversation(), receipt))
    assert receipt.data['status'] == 'draining'
    assert receipt.data['child_checkpoint']['cursor'] == 'next'
