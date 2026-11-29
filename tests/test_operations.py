import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent.conversation import OutcomeUnknown, Signer, SignedOutConversation
import poppy_agent


def test_conversation_operation_user_consent_and_retry(monkeypatch):
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    operation = {'operation_id': 'op_1', 'revision': 'rev_1', 'terms': {'amount': '70'}, 'summary': 'Pay 70', 'expires_at': expiry}
    requests = []
    async def discover(domain):
        return SimpleNamespace(identifier='https://example.com', protocol_version='1.0', document={
            'organization': {'name': 'Example', 'domain': 'example.com'},
            'extensions': {'operations': [{'version': '3'}]},
            'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
    async def safe(url):
        pass
    async def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.headers['poppy-extensions'] == '"operations";v="3"'
        if len(requests) == 2:
            raise httpx.ReadTimeout('unknown')
        events = []
        if len(requests) == 1:
            events = [{'id': 'evt_1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z',
                       'message': {'id': 'msg_1', 'role': 'company', 'author': {'type': 'agent'},
                                   'extensions': {'operations': {'operation': operation}}}}]
        return httpx.Response(201 if len(requests) == 1 else 202, json={
            'conversation_id': 'conv', 'cursor': 'evt_1', 'events': events, 'has_more': False,
            'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(poppy_agent, '_assert_safe_url', safe)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def run():
        signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
        async with SignedOutConversation('example.com', client_id='https://agent.example/id', pairwise_user_id='user', signer=signer) as conv:
            await conv.send('Exchange', wait=0)
            preview = conv.pending_operation()
            assert preview['company'] == 'Example' and preview['terms'] == {'amount': '70'}
            preview['terms']['amount'] = '0'
            assert conv.pending_operation()['terms']['amount'] == '70'
            with pytest.raises(ValueError):
                await conv.approve_operation('op_1', 'wrong', authorize=lambda _: True)
            with pytest.raises(ValueError):
                await conv.approve_operation('op_1', 'rev_1', authorize=lambda _: False)
            with pytest.raises(OutcomeUnknown):
                await conv.approve_operation('op_1', 'rev_1', authorize=lambda p: p['terms']['amount'] == '70', wait=0)
            assert conv.pending_operation() is None
            await conv.retry_operation()
            assert requests[1] == requests[2]
            assert requests[1]['message']['extensions']['operations']['approval']['approver'] == 'user'
    asyncio.run(run())
