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


def test_direct_bare_response_polls_event_page_and_recovers_across_invocations(monkeypatch, tmp_path):
    """direct.py persists accepted bare Responses through real SQLite continuation receipts and recovers across invocations."""
    import httpx
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from poppy_hermes import continuation as cont_module
    from poppy_hermes import direct as direct_module

    import poppy_agent
    import poppy_agent.session as session_module
    from poppy_agent import DiscoveryResult
    from poppy_agent.conversation import ProtocolError, Signer

    key = ec.generate_private_key(ec.SECP256R1())
    key_dir = tmp_path / "keys"
    key_dir.mkdir(mode=0o700)
    key_path = key_dir / "key.pem"
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    key_path.chmod(0o600)
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)

    monkeypatch.setenv("POPPY_SINGLE_USER", "1")
    monkeypatch.setenv("POPPY_TRUSTED_OPERATOR_TERMINAL", "1")
    monkeypatch.setenv("POPPY_CLIENT_ID", "https://agent.example/client.json")
    monkeypatch.setenv("POPPY_KEY_PATH", str(key_path))
    monkeypatch.setenv("POPPY_KEY_ID", "k-direct")
    monkeypatch.setenv("POPPY_USER_ID", "user-1")
    monkeypatch.setenv("POPPY_STATE_DIR", str(state_dir))

    signer = Signer(key, "k-direct")
    company = DiscoveryResult(
        input_domain="shop.example",
        source_url="https://shop.example/.well-known/poppy.json",
        document_source_url="https://shop.example/.well-known/poppy.json",
        protocol_version="1.0",
        organization={"name": "Shop", "domain": "shop.example"},
        interfaces={"agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conversations"}]}},
        document={
            "protocol_version": "1.0",
            "organization": {"name": "Shop", "domain": "shop.example"},
            "agent": {"protocols": [{"type": "poppy", "endpoint": "https://shop.example/conversations"}]},
        },
        identifier="https://shop.example",
    )

    state = {"fail_read": False, "reads": 0, "opens": 0, "sends": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/poppy.json":
            return httpx.Response(200, json=company.document)
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(404)
        if request.url.path == "/conversations" and request.method == "POST":
            state["opens"] += 1
            return httpx.Response(201, json={"conversation_id": "cnv_child_1"})
        if request.url.path == "/conversations/cnv_child_1/messages" and request.method == "POST":
            state["sends"] += 1
            return httpx.Response(202, json={"conversation_id": "cnv_child_1"})
        if request.url.path == "/conversations/cnv_child_1/events" and request.method == "GET":
            state["reads"] += 1
            if state["fail_read"]:
                return httpx.Response(500, json={"error": "server_error"})
            cur = f"cur_{state['reads']}"
            return httpx.Response(200, json={
                "conversation_id": "cnv_child_1",
                "cursor": cur,
                "has_more": False,
                "working": False,
                "closed": False,
                "handoff": "none",
                "responder": "human",
                "events": [{"id": f"e_{state['reads']}", "type": "message", "created_at": "2026-10-08T19:03:00Z",
                            "message": {"id": f"m_{state['reads']}", "role": "company", "author": {"type": "human"}, "text": "Hello"}}],
            })
        return httpx.Response(404)

    async def resolve(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(direct_module.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(direct_module.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(poppy_agent, "_rate_limits", {})
    monkeypatch.setattr(poppy_agent, "_resolve_addresses", resolve)
    monkeypatch.setattr(poppy_agent, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(session_module, "_safe_client", lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(direct_module, "_identity", lambda _d: ("https://agent.example/client.json", signer, "user-1", None))

    parent_cp = {
        "version": 1,
        "domain": "shop.example",
        "client_id": "https://agent.example/client.json",
        "issuer": "https://shop.example",
        "endpoint": "https://shop.example/conversations",
        "user_id": "user-1",
        "account_key": None,
        "conversation_id": "cnv_parent_1",
        "cursor": "cur_p1",
        "protocol_version": "1.0",
    }

    # Save real receipt in isolated SQLite DB via production save_direct()
    ref = cont_module.save_direct("shop.example", parent_cp, None)

    # 1. Opening WITHOUT invitation -> bare Response accepted, follow-up GET fails -> real _DirectClaim.update() persists read intent
    state["fail_read"] = True
    monkeypatch.setattr("builtins.input", lambda _p="": "JOIN")
    monkeypatch.setattr(direct_module, "_words", lambda: "Uninvited opening text")
    with pytest.raises(ProtocolError):
        asyncio.run(direct_module.run_direct("shop.example", ref))
    rec1 = cont_module.get_direct("shop.example", ref)
    assert state["opens"] == 1
    assert rec1["status"] == "open"
    assert rec1["child_id"] == "cnv_child_1"
    assert rec1["child_checkpoint"]["conversation_id"] == "cnv_child_1"
    assert rec1["child_checkpoint"]["cursor"] is None
    assert rec1["intent"]["operation"] == "read"

    # 2. Next invocation on the SAME real receipt recovers via strict read (no second open!), clears intent, then sends a message whose bare-Response GET ALSO fails
    def _next_fail_on_send(prompt=""):
        val = next(run2_inputs)
        if val == "SEND":
            state["fail_read"] = True
        return val

    state["fail_read"] = False
    run2_inputs = iter(["SEND"])
    monkeypatch.setattr("builtins.input", _next_fail_on_send)
    monkeypatch.setattr(direct_module, "_words", lambda: "First follow-up after open recovery")
    with pytest.raises(ProtocolError):
        asyncio.run(direct_module.run_direct("shop.example", ref))
    rec2 = cont_module.get_direct("shop.example", ref)
    assert state["opens"] == 1
    assert state["sends"] == 1
    assert rec2["status"] == "open"
    assert rec2["intent"]["operation"] == "read"
    assert rec2["child_checkpoint"]["cursor"] == "cur_2"

    # 3. Third invocation on the SAME real receipt recovers the accepted send via strict read, clears intent, and allows a further SEND + LEAVE
    state["fail_read"] = False
    run3_inputs = iter(["SEND", "LEAVE"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(run3_inputs))
    monkeypatch.setattr(direct_module, "_words", lambda: "Second follow-up proving send is unlocked")
    asyncio.run(direct_module.run_direct("shop.example", ref))
    rec3 = cont_module.get_direct("shop.example", ref)
    assert state["opens"] == 1
    assert state["sends"] == 2
    assert rec3["status"] == "open"
    assert rec3["intent"] is None
    assert rec3["child_checkpoint"]["cursor"] == "cur_5"

    # 4. Also verify confirm_direct_closed transitions an awaiting-delivery 'open' receipt cleanly to 'draining'
    ref_close = cont_module.save_direct("shop.example", parent_cp, None)
    state["fail_read"] = True
    monkeypatch.setattr("builtins.input", lambda _p="": "JOIN")
    monkeypatch.setattr(direct_module, "_words", lambda: "Opening before parent direct_closed")
    with pytest.raises(ProtocolError):
        asyncio.run(direct_module.run_direct("shop.example", ref_close))
    drained = cont_module.confirm_direct_closed("shop.example", ref_close, "cnv_child_1")
    assert drained["status"] == "draining"
    assert drained["intent"]["operation"] == "read"


def test_direct_send_closed_prints_confirmation(monkeypatch, capsys):
    from types import SimpleNamespace

    from poppy_hermes import direct as direct_module

    class _Child:
        async def task_coverage(self): return None
        def approve_task_coverage(self, _fn, **_kw): pass
        def acknowledge_events(self): pass
        async def send_user(self, _text, **_kw):
            return SimpleNamespace(
                closed=True, has_more=False, working=False,
                model_dump=lambda **_k: {'conversation_id': 'c', 'closed': True, 'has_more': False, 'working': False, 'events': []},
            )

    class _Receipt:
        data = {'status': 'open'}
        def update(self, d): self.data = d

    rec = _Receipt()
    monkeypatch.setattr('builtins.input', lambda _p='': 'SEND')
    monkeypatch.setattr(direct_module, '_words', lambda: 'bye')
    asyncio.run(direct_module._loop(_Child(), rec, ready=True))
    assert rec.data['status'] == 'closed_confirmed'
    assert 'The company confirmed the direct conversation is closed.' in capsys.readouterr().out
