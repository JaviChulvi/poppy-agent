import asyncio
import json

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent import DiscoveryError


def test_catalog_uses_operator_identity_and_separate_destination_policy(monkeypatch, tmp_path, write_private_key):
    import poppy_hermes.host as hermes
    from cryptography.hazmat.primitives import serialization

    key = ec.generate_private_key(ec.SECP256R1())
    path = write_private_key(tmp_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'https://agent.example/client.json',
                        'POPPY_KEY_PATH': str(path), 'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'user',
                        'POPPY_STATE_DIR': str(tmp_path / 'state'), 'POPPY_UCP_PROFILE_URL': 'https://agent.example/.well-known/ucp',
                        'POPPY_CONVERSATION_DESTINATIONS': 'shop.example=conversation.example',
                        'POPPY_CATALOG_DESTINATIONS': 'shop.example=catalog.example'}.items():
        monkeypatch.setenv(name, value)
    calls = []
    async def search(domain, query, **kwargs):
        calls.append((domain, query, kwargs, await kwargs['pairwise_user_id']('issuer')))
        return {'products': [{'name': 'shoe'}]}
    monkeypatch.setattr(hermes, 'search_catalog', search)
    host = hermes.Host()
    try:
        assert host.catalog('shop.example', 'shoe')['success']
        assert host.catalog('shop.example', 'shoe')['success']
        _, _, kwargs, first_id = calls[0]
        assert calls[1][3] == first_id
        assert kwargs['client_id'] == 'https://agent.example/client.json'
        assert kwargs['platform_profile_url'] == 'https://agent.example/.well-known/ucp'
        assert kwargs['authorize_destination']('https://catalog.example/mcp')
        assert not kwargs['authorize_destination']('https://conversation.example/mcp')
        assert not kwargs['authorize_destination']('https://catalog.example.evil/mcp')
        monkeypatch.delenv('POPPY_CATALOG_DESTINATIONS')
        assert host.catalog('shop.example', 'shoe')['success']
        assert calls[-1][2]['authorize_destination'] is None
        monkeypatch.delenv('POPPY_SINGLE_USER')
        assert host.catalog('shop.example', 'shoe')['error'] == 'identity_not_configured'
        assert len(calls) == 3
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_catalog_tool_bounds_output_and_model_inputs(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.host as hermes
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs['handler']
    ctx = Context()
    module.register(ctx)
    calls = []
    class FakeCatalogHost:
        def catalog(self, *args):
            calls.append(args)
            return {'success': True}
    monkeypatch.setattr(module, 'Host', lambda **kw: FakeCatalogHost())
    handler = ctx.tools['poppy_catalog']
    assert json.loads(handler({'domain': 'shop.example', 'query': 'shoes', 'client_id': 'attacker'}))['success']
    assert calls == [('shop.example', 'shoes')]
    assert json.loads(handler({'domain': 'shop.example', 'query': ''}))['error'] == 'invalid_input'

    async def search(*args, **kwargs): return {'products': ['x' * 16000]}
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        assert host.catalog('shop.example', 'shoes')['error'] == 'response_too_large'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize("delay,expected", [(2.2, 3), (float("inf"), None)])
def test_catalog_preserves_rate_limit(monkeypatch, delay, expected):
    import poppy_hermes.host as hermes
    async def search(*args, **kwargs):
        raise hermes.RetryLater(delay)
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        assert host.catalog('shop.example', 'shoes') == {'success': False, 'error': 'retry_later', 'retry_after': expected}
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_catalog_truncates_complete_products_preserving_messages_and_actions(monkeypatch):
    import poppy_hermes.host as hermes
    result = {'ucp': {'version': '2026-08-25'}, 'messages': [{'content': 'Check availability'}],
              'actions': [{'type': 'review'}], 'next_cursor': 'upstream-next', 'products': [{'id': str(i), 'description': 'x' * 8500} for i in range(10)]}
    async def search(*args, **kwargs): return result
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        output = host.catalog('shop.example', 'socks')
        assert output['success'] and output['products_truncated']
        assert output['result']['products'] == result['products'][:1]
        assert output['result']['messages'] == result['messages']
        assert output['result']['actions'] == result['actions']
        assert 'cannot be retrieved' in output['message']
        assert output['result']['next_cursor'] == 'upstream-next'
        assert len(json.dumps(output, ensure_ascii=True)) <= 16000
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


@pytest.mark.parametrize("status,delay,expected", [(429, 12, 'retry_later'), (429, None, 'retry_later'), (503, 12, 'catalog_failed')])
def test_catalog_maps_discovery_rate_limit_without_exposing_errors(monkeypatch, status, delay, expected):
    import poppy_hermes.host as hermes
    async def search(*args, **kwargs):
        raise DiscoveryError('remote_error', 'secret business detail', status_code=status, retry_after=delay)
    monkeypatch.setattr(hermes, 'search_catalog', search)
    monkeypatch.setattr(hermes, '_identity', lambda *args, **kwargs: ('client', None, None, None))
    for name in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_UCP_PROFILE_URL'):
        monkeypatch.setenv(name, 'configured')
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    host = hermes.Host()
    try:
        output = host.catalog('shop.example', 'shoes')
        assert output['error'] == expected
        assert 'secret' not in json.dumps(output)
        if status == 429:
            assert output['retry_after'] == delay
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)
        host.thread.join()


def test_ask_tool_uses_trusted_origin_and_rejects_continuation_ids(monkeypatch):
    import poppy_hermes as module
    calls = []
    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setattr(module, '_local_origin', lambda session_id, **kw: ('trusted', session_id, 'profile'))
    class FakeAskHost:
        def ask(self, domain, question, **kwargs):
            calls.append((domain, question, kwargs))
            return {'success': True}
    monkeypatch.setattr(module, 'Host', lambda **kw: FakeAskHost())
    handler = ctx.tools['poppy_ask']['handler']
    assert json.loads(handler({'domain': 'example.com', 'question': 'hello', 'followup': True}, session_id='chat'))['success']
    assert calls == [('example.com', 'hello', {'followup': True, 'origin': ('trusted', 'chat', 'profile')})]
    assert json.loads(handler({'domain': 'example.com', 'question': 'hello', 'conversation': 'merchant-id'}))['error'] == 'invalid_input'
    assert len(calls) == 1


def test_ask_host_continuation_is_scoped_and_private(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    import poppy_hermes.host as host_module
    calls = []
    continuation = object()
    module = ModuleType('poppy_agent.ask')
    async def ask_business(domain, question, **kwargs):
        calls.append((domain, question, kwargs))
        return SimpleNamespace(answer='May be available.', links=[{'url': 'https://example.com/info', 'id': 'private-id', 'unknown': 'secret'}],
                               messages=[{'type': 'notice', 'unknown': 'secret'}], continuation=continuation)
    module.ask_business = ask_business
    monkeypatch.setitem(sys.modules, 'poppy_agent.ask', module)
    key = tmp_path / 'key'
    key.write_text('key')
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'client', 'POPPY_KEY_PATH': str(key),
                        'POPPY_KEY_ID': 'kid', 'POPPY_USER_ID': 'user', 'POPPY_UCP_ASK_PROFILE_URL': 'https://agent.example/ask',
                        'POPPY_ASK_DESTINATIONS': 'example.com=shop.example'}.items():
        monkeypatch.setenv(name, value)
    signer = SimpleNamespace(key=ec.generate_private_key(ec.SECP256R1()))
    monkeypatch.setattr(host_module, '_identity', lambda domain, **kwargs: ('client', signer, 'pairwise', kwargs['destinations_env']))
    host = host_module.Host()
    origin = ('local:chat', 'chat', 'profile')
    first = host.ask('example.com', 'Question?', followup=False, origin=origin)
    assert first['success'] and first['answer'] == 'May be available.' and first['followup_available']
    assert first['links'] == [{'url': 'https://example.com/info'}] and first['messages'] == [{'type': 'notice'}]
    assert 'continuation' not in first and 'private-id' not in json.dumps(first)
    assert calls[0][2]['platform_profile_url'] == 'https://agent.example/ask'
    assert calls[0][2]['authorize_destination'] == 'POPPY_ASK_DESTINATIONS'
    for other_origin, domain in [(('local:other', 'other', 'profile'), 'example.com'), (origin, 'other.com'), (None, 'example.com')]:
        assert host.ask(domain, 'Follow up?', followup=True, origin=other_origin)['error'] == 'followup_unavailable'
    assert len(calls) == 1
    assert host.ask('EXAMPLE.COM', 'Follow up?', followup=True, origin=origin)['success']
    assert calls[-1][2]['continuation'] is continuation
    monkeypatch.setenv('POPPY_ASK_DESTINATIONS', 'example.com=other.example')
    assert host.ask('example.com', 'Follow up?', followup=True, origin=origin)['error'] == 'followup_unavailable'
    assert len(calls) == 2
    assert host.ask('example.com', 'Single turn', followup=False, origin=None)['followup_available'] is False
    host.loop.call_soon_threadsafe(host.loop.stop)


def test_ask_host_requires_profile_and_forgets_failed_continuation(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    import poppy_hermes.host as host_module
    key = tmp_path / 'key'
    key.write_text('key')
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'client', 'POPPY_KEY_PATH': str(key),
                        'POPPY_KEY_ID': 'kid', 'POPPY_USER_ID': 'user'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('POPPY_UCP_ASK_PROFILE_URL', raising=False)
    monkeypatch.delenv('POPPY_UCP_PROFILE_URL', raising=False)
    signer_key = ec.generate_private_key(ec.SECP256R1())
    monkeypatch.setattr(host_module, '_identity', lambda *args, **kwargs: ('client', SimpleNamespace(key=signer_key), 'pairwise', None))
    host = host_module.Host()
    origin = ('local:chat', 'chat', '')
    result = host.ask('example.com', 'Question?', followup=False, origin=origin)
    assert 'POPPY_UCP_ASK_PROFILE_URL or POPPY_UCP_PROFILE_URL' in result['missing_configuration']
    monkeypatch.setenv('POPPY_UCP_PROFILE_URL', 'https://agent.example/ucp')
    module = ModuleType('poppy_agent.ask')
    async def ask_business(domain, question, **kwargs):
        if kwargs['continuation'] is not None:
            raise RuntimeError('uncertain result')
        return SimpleNamespace(answer='Answer', links=[], messages=[], continuation=object())
    module.ask_business = ask_business
    monkeypatch.setitem(sys.modules, 'poppy_agent.ask', module)
    assert host.ask('example.com', 'Question?', followup=False, origin=origin)['success']
    assert host.ask('example.com', 'Follow up?', followup=True, origin=origin)['error'] == 'ask_failed'
    assert host.ask('example.com', 'Retry?', followup=True, origin=origin)['error'] == 'followup_unavailable'
    host.loop.call_soon_threadsafe(host.loop.stop)


def test_ask_admission_and_output_bounds(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    import poppy_hermes.host as host_module
    for name, value in {'POPPY_SINGLE_USER': '1', 'POPPY_CLIENT_ID': 'client', 'POPPY_KEY_PATH': 'key',
                        'POPPY_KEY_ID': 'kid', 'POPPY_USER_ID': 'user', 'POPPY_UCP_PROFILE_URL': 'https://agent.example/profile'}.items():
        monkeypatch.setenv(name, value)
    signer = SimpleNamespace(key=ec.generate_private_key(ec.SECP256R1()))
    monkeypatch.setattr(host_module, '_identity', lambda *args, **kwargs: ('client', signer, 'pairwise', None))
    module = ModuleType('poppy_agent.ask')
    host = host_module.Host()
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        async def pending(domain, question, **kwargs):
            entered.set()
            await release.wait()
            return SimpleNamespace(answer='x' * 17000, links=[], messages=[], continuation=object())
        module.ask_business = pending
        monkeypatch.setitem(sys.modules, 'poppy_agent.ask', module)
        origin = ('local:key', 'chat', '')
        first = asyncio.create_task(host._ask('example.com', 'Question?', followup=False, origin=origin))
        await entered.wait()
        assert (await host._ask('example.com', 'Again?', followup=False, origin=origin))['error'] == 'ask_busy'
        others = [asyncio.create_task(host._ask('example.com', 'Question?', followup=False,
                            origin=('local:' + str(i), str(i), ''))) for i in range(3)]
        await asyncio.sleep(0)
        assert (await host._ask('example.com', 'Extra?', followup=False, origin=None))['error'] == 'ask_busy'
        release.set()
        results = await asyncio.gather(first, *others)
        assert all(result['error'] == 'response_too_large' for result in results)
        assert not host.ask_sessions
    asyncio.run(exercise())
    host.loop.call_soon_threadsafe(host.loop.stop)

