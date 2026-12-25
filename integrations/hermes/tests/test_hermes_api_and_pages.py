import asyncio
import json

import pytest
from cryptography.hazmat.primitives.asymmetric import ec


def test_api_reads_skill_only_from_prepared_session_and_redacts_failures(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.api as api

    from poppy_agent.conversation import ProtocolError, RetryLater
    host = api.APIHost()
    calls = []
    class Session:
        async def read_skill(self, name):
            calls.append(name)
            if name == 'bad':
                raise ProtocolError('https://secret.example/token')
            if name == 'limited':
                raise RetryLater(30)
            return '🦊' * (3000 if name == 'large' else 2000)
        async def __aexit__(self, *args): pass
    from poppy_hermes.host import _current_scope_key, _remote_policy_key
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    host.sessions['prepared'] = (Session(), object(), None, _current_scope_key(), _remote_policy_key('POPPY_API_DESTINATIONS'))
    monkeypatch.setattr(api, 'APIHost', lambda **kw: host)
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    tool = ctx.tools['poppy_api']
    try:
        assert 'read_skill' in tool['schema']['parameters']['properties']['action']['enum']
        assert calls == []
        handler = tool['handler']
        assert json.loads(handler({'action': 'read_skill', 'session': 'missing', 'skill_name': 'guide'}))['error'] == 'unknown_session'
        assert json.loads(handler({'action': 'read_skill', 'session': 'prepared'}))['error'] == 'invalid_input'
        encoded = handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'guide'})
        result = json.loads(encoded)
        assert result['success'] and result['company_guidance'] == '🦊' * 2000
        assert len(encoded) < 30000 and 'does not authorize' in result['message']
        oversized = json.loads(handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'large'}))
        assert oversized['error'] == 'skill_response_too_large' and 'company_guidance' not in oversized
        failed = handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'bad'})
        assert json.loads(failed)['error'] == 'skill_read_failed' and 'secret' not in failed
        limited = json.loads(handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'limited'}))
        assert limited['error'] == 'retry_later' and limited['retry_after'] == 30
        assert calls == ['guide', 'large', 'bad', 'limited']
        assert json.loads(handler({'action': 'discard', 'session': 'prepared'}))['success']
        assert json.loads(handler({'action': 'read_skill', 'session': 'prepared', 'skill_name': 'guide'}))['error'] == 'unknown_session'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_skills_does_not_load_openapi(monkeypatch):
    import poppy_hermes.api as api
    calls = []
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('client', 'signer', 'pairwise', None))
    class Session:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'skill_index': {'skills': [{'name': 'guide'}]}}
        async def read_skill(self, name):
            calls.append(name)
            return 'Company guidance'
    monkeypatch.setattr(api, 'SignedOutSession', Session)
    async def no_openapi(*args, **kwargs):
        raise AssertionError('OpenAPI must not be fetched')
    monkeypatch.setattr(api.ReadOnlyAPI, 'load', no_openapi)
    host = api.APIHost()
    try:
        prepared = host.call('prepare_skills', domain='example.com')
        assert prepared['success'] and calls == [] and 'operations' not in prepared
        session = prepared['session']
        assert host.call('get', session=session, operation_id='read')['error'] == 'api_not_prepared'
        assert host.call('read_skill', session=session, skill_name='guide')['company_guidance'] == 'Company guidance'
        assert calls == ['guide']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_page_tool_enforces_operator_urls_and_bounds_output(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.api as api

    from poppy_agent import DiscoveryError
    from poppy_agent.conversation import ProtocolError, RetryLater
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('client', 'signer', 'pairwise', None))
    calls = []
    class Session:
        company_host = 'example.com'
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): return {'excluded_tasks': []}
        async def read_page(self, url, *, authorize_page):
            calls.append(url)
            if not authorize_page(url): raise DiscoveryError('url_not_authorized', 'secret')
            if url.endswith('/redirect') and not authorize_page('https://cdn.example/page'):
                raise DiscoveryError('url_not_authorized', 'secret')
            if url.endswith('/limited'): raise RetryLater(30)
            if url.endswith('/coverage'): raise ProtocolError('secret', code='coverage_required')
            if url.endswith('/large'):
                error = ProtocolError('secret', code='coverage_required')
                error.task_coverage = {'excluded_tasks': [{'task': 'x' * 30000}]}
                raise error
            text = '' if url.endswith('/empty') else '🌎' * 10000
            return {'url': url, 'title': 'Help', 'text': text, 'truncated': False}
    monkeypatch.setattr(api, 'SignedOutSession', Session)
    async def no_openapi(*args, **kwargs): raise AssertionError('unexpected OpenAPI fetch')
    monkeypatch.setattr(api.ReadOnlyAPI, 'load', no_openapi)
    host = api.APIHost()
    monkeypatch.setattr(api, 'APIHost', lambda **kw: host)
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools['poppy_api']['handler']
    def call(**kwargs): return json.loads(handler(kwargs))
    try:
        assert call(action='prepare_page', domain='example.com', extra=True)['error'] == 'invalid_input'
        prepared = call(action='prepare_page', domain='example.com')
        assert prepared['success'] and calls == []
        session = prepared['session']
        assert call(action='read_page', session=session, url='https://example.com/help', extra=True)['error'] == 'invalid_input'
        assert calls == []
        assert call(action='read_page', session=session, url='https://example.com/help')['error'] == 'page_not_authorized'
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', '{invalid')
        assert call(action='read_page', session=session, url='https://example.com/help')['error'] == 'page_not_authorized'
        urls = ['https://example.com/help', 'https://example.com/redirect', 'https://example.com/empty', 'https://example.com/limited', 'https://example.com/coverage', 'https://example.com/large']
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': urls}))
        result = call(action='read_page', session=session, url=urls[0])
        assert result['success'] and result['page']['text'] and result['page']['truncated']
        assert len(json.dumps(result, ensure_ascii=True).encode()) <= 30000
        assert result['content_state'] == 'available' and 'Untrusted' in result['message']
        assert call(action='read_page', session=session, url=urls[1])['error'] == 'page_not_authorized'
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': urls + ['https://cdn.example/page']}))
        assert call(action='read_page', session=session, url=urls[1])['success']
        assert call(action='read_page', session=session, url=urls[2])['content_state'] == 'no_static_content'
        limited = call(action='read_page', session=session, url=urls[3])
        assert limited['error'] == 'retry_later' and limited['retry_after'] == 30
        held = call(action='read_page', session=session, url=urls[4])
        assert held['error'] == 'coverage_required'
        assert held['next_action'] == {'tool': 'poppy_api', 'action': 'prepare_page', 'domain': 'example.com'}
        assert 'review' in held['message']
        large = call(action='read_page', session=session, url=urls[5])
        assert large['error'] == 'coverage_required' and 'task_coverage' not in large
        assert 'exceeds the response limit' in large['message']
        assert call(action='discard', session=session)['success']
        assert call(action='read_page', session=session, url=urls[0])['error'] == 'unknown_session'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_page_common_argument_shapes_are_actionable(monkeypatch):
    import poppy_hermes as module
    import poppy_hermes.api as api
    calls = []
    host = api.APIHost()
    class FakeAPI:
        def call(self, action, **kwargs):
            calls.append((action, kwargs))
            return {'success': True, 'session': 's'}
    monkeypatch.setattr(api, 'APIHost', lambda **kw: FakeAPI())
    host.close()
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools['poppy_api']['handler']
    article = 'https://company.example/help/returns'
    for params in ({'action': 'prepare_page', 'domain': 'company.example', 'url': article},
                   {'action': 'prepare_page', 'url': article},
                   {'action': 'prepare_page', 'domain': 'company.example'}):
        assert json.loads(handler(params))['success']
        assert calls[-1][1]['domain'] == 'company.example' and 'url' not in calls[-1][1]
    for params in ({'action': 'prepare_page', 'domain': 'other.example', 'url': article},
                   {'action': 'prepare_page', 'url': 'http://company.example/help'},
                   {'action': 'prepare_page', 'url': 'https://company.example/help?secret=1'},
                   {'action': 'prepare_page', 'url': article, 'extra': True}):
        result = json.loads(handler(params))
        assert result['error'] == 'invalid_input' and result['example']['action'] == 'prepare_page'
    assert len(calls) == 3
    invalid = json.loads(handler({'action': 'read_page', 'url': article}))
    assert invalid['example']['action'] == 'read_page'


@pytest.mark.parametrize('identity', [False, True])
def test_prepare_page_unsupported_protocol_before_identity_guidance(monkeypatch, identity):
    from types import SimpleNamespace

    import poppy_hermes.api as api

    import poppy_agent
    company = SimpleNamespace(protocol_version='0.4')
    monkeypatch.setattr(api, 'identity_configured', lambda: identity)
    async def discover(domain): return company
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('client', 'signer', 'pairwise', None))
    class Session:
        def __init__(self, *args, **kwargs): self.company = company
        async def __aenter__(self): raise ValueError('unsupported')
    monkeypatch.setattr(api, 'SignedOutSession', Session)
    host = api.APIHost()
    try:
        assert host.call('prepare_page', domain='example.com')['error'] == 'unsupported_protocol'
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_page_tool_uses_signed_session_for_nonbrowser_page(monkeypatch):
    from types import SimpleNamespace

    import httpx
    import poppy_hermes.api as api

    import poppy_agent.session as sdk
    from poppy_agent.conversation import Signer
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    key = ec.generate_private_key(ec.SECP256R1())
    async def pairwise(issuer): return 'user'
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('https://agent.example/client', Signer(key, 'key'), pairwise, None))
    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
                              source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
                              document={'web': {'disabled': True}, 'tasks': {'endpoint': 'https://example.com/tasks'}}, issuer_metadata=None)
    async def discover(domain): return company
    async def safe(url): pass
    monkeypatch.setattr(sdk, 'discover_async', discover)
    monkeypatch.setattr(sdk, '_assert_safe_url', safe)
    monkeypatch.setattr(sdk, '_rate_limited', lambda *args: 0)
    seen = []
    def handler(request):
        seen.append(request)
        if request.url.path == '/tasks': return httpx.Response(200, json={'excluded_tasks': []})
        return httpx.Response(200, headers={'content-type': 'text/html'}, content=b'<title>Help</title><p>Public instructions</p>')
    monkeypatch.setattr(sdk, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': ['https://example.com/help']}))
    host = api.APIHost()
    try:
        prepared = host.call('prepare_page', domain='example.com')
        assert prepared['success'] and [r.url.path for r in seen] == ['/tasks']
        page = host.call('read_page', session=prepared['session'], url='https://example.com/help')
        assert page['page']['text'] == 'Public instructions'
        assert 'poppy-session' in seen[-1].headers and 'authorization' not in seen[-1].headers
        assert host.call('discard', session=prepared['session'])['success']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_api_host_surfaces_coverage_before_dispatch_and_bounds_response(monkeypatch):
    from types import SimpleNamespace

    from poppy_hermes import api as module

    seen = []
    class Session:
        def __init__(self, *args, **kwargs):
            assert kwargs['allow_legacy_openapi'] is True
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            seen.append('discard')
        async def task_coverage(self):
            seen.append('coverage')
            return {'excluded_tasks': [{'task': 'Purchase'}]}
    class API:
        @classmethod
        async def load(cls, session, **kwargs):
            seen.append('load')
            return cls()
        def operations(self):
            return [{'operation_id': 'browse'}]
        async def get(self, operation_id, parameters, **kwargs):
            seen.append((operation_id, parameters))
            return SimpleNamespace(status_code=200, data={'results': [{'name': 'x' * 1000} for _ in range(100)]})
    for key in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(module, '_identity', lambda domain, **kwargs: ('id', None, 'user', None))
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'ReadOnlyAPI', API)
    host = module.APIHost()
    prepared = host.call('prepare', domain='example.com')
    assert prepared['task_coverage']['excluded_tasks'][0]['task'] == 'Purchase'
    assert seen == ['coverage', 'load']
    result = host.call('get', session=prepared['session'], operation_id='browse', parameters={})
    assert result['success'] and result['truncated'] and len(result['data']['results']) == 4
    assert host.call('discard', session=prepared['session'])['success']
    assert seen[-1] == 'discard'


def test_api_host_explicitly_proceeds_after_unavailable_coverage(monkeypatch):
    from poppy_hermes import api as module

    from poppy_agent.conversation import ProtocolError
    class Session:
        def __init__(self, *args, **kwargs): self.allowed = False
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def task_coverage(self): raise ProtocolError('unavailable', code='coverage_unavailable')
        def continue_without_task_coverage(self): self.allowed = True
    class API:
        @classmethod
        async def load(cls, session, **kwargs):
            result = cls()
            result.session = session
            return result
        def operations(self): return [{'operation_id': 'browse'}]
        async def get(self, *args, **kwargs):
            if not self.session.allowed: raise ProtocolError('coverage required', code='coverage_required')
            from types import SimpleNamespace
            return SimpleNamespace(status_code=200, data={'ok': True})
    for key in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(module, '_identity', lambda domain, **kwargs: ('id', None, 'user', None))
    monkeypatch.setattr(module, 'SignedOutSession', Session)
    monkeypatch.setattr(module, 'ReadOnlyAPI', API)
    host = module.APIHost()
    prepared = host.call('prepare', domain='example.com')
    assert prepared['coverage_state'] == 'unavailable'
    handle = prepared['session']
    assert host.call('get', session=handle, operation_id='browse')['error'] == 'coverage_required'
    assert host.call('proceed_without_coverage', session=handle)['coverage_state'] == 'unavailable'
    assert host.call('get', session=handle, operation_id='browse')['success']


def test_api_inspection_tool_returns_published_scopes_without_identity(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as plugin
    import poppy_hermes.api as module

    import poppy_agent

    company = SimpleNamespace(
        organization={'domain': 'stacktr.ee'}, source_url='https://stacktr.ee/.well-known/poppy.json',
        identifier='https://api.stacktr.ee', protocol_version='1.0',
        document={'auth': {}}, issuer_metadata={'issuer': 'https://api.stacktr.ee',
                                              'grant_types_supported': ['authorization_code']})
    async def discover(domain):
        assert domain == 'stacktr.ee'
        return company
    async def inspect(selected, *, api_index, operation_id, authorize_destination=None):
        assert selected is company and api_index == 0 and operation_id == 'getSitesByIdOrSlugActivity'
        assert authorize_destination is None
        return {'anonymous_operations': [], 'account_operations': [{'operation_id': operation_id,
                 'scope_options': [['sites:read']], 'other_auth_options_present': True}], 'truncated': False}
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(module.ReadOnlyAPI, 'inspect', inspect)
    monkeypatch.setattr(module, '_identity', lambda *args, **kwargs: pytest.fail('identity must not load'))
    monkeypatch.setattr(module, 'SignedOutSession', lambda *args, **kwargs: pytest.fail('session must not start'))
    monkeypatch.delenv('POPPY_API_DESTINATIONS', raising=False)
    for key in ('POPPY_CLIENT_ID', 'POPPY_KEY_PATH', 'POPPY_KEY_ID', 'POPPY_USER_ID', 'POPPY_SINGLE_USER'):
        monkeypatch.delenv(key, raising=False)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions, host.profile_name = asyncio.Lock(), {}, None
    host.call = lambda action, **kw: asyncio.run(host._call(action, **kw))
    monkeypatch.setattr(module, 'APIHost', lambda **kw: host)
    class Context:
        tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    context = Context()
    plugin.register(context)
    raw = context.tools['poppy_api']['handler']({'action': 'inspect', 'domain': 'stacktr.ee',
                                                  'operation_id': 'getSitesByIdOrSlugActivity'})
    result = json.loads(raw)
    assert result['success'] and result['sign_in']['account_authorization'] == 'not_checked'
    assert result['lookup_status'] == 'matched'
    assert 'inconclusive' in context.tools['poppy_api']['schema']['description']
    assert result['inspection']['account_operations'][0]['scope_options'] == [['sites:read']]
    assert result['inspection']['account_operations'][0]['other_auth_options_present']
    assert not result['inspection']['truncated'] and not host.sessions
    assert 'does not authorize' in result['message']


def test_api_inspection_preserves_truncation_and_invalid_input(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes.api as module

    import poppy_agent
    company = SimpleNamespace(organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
                              identifier='https://example.com', protocol_version='1.0', document={}, issuer_metadata=None)
    async def discover(domain): return company
    async def inspect(*args, **kwargs):
        return {'anonymous_operations': [], 'account_operations': [], 'truncated': True}
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(module.ReadOnlyAPI, 'inspect', inspect)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions = asyncio.Lock(), {}
    async def run():
        result = await host._call('inspect', domain='example.com', operation_id='unknown')
        assert result['success'] and result['inspection']['truncated'] is True
        assert result['lookup_status'] == 'inconclusive' and 'unsupported or omitted' in result['message']
        for args in ({'domain': ''}, {'domain': 'example.com', 'api_index': True},
                     {'domain': 'example.com', 'operation_id': ''}):
            assert (await host._call('inspect', **args))['error'] == 'invalid_input'
    asyncio.run(run())


def test_api_inspection_accepts_verified_discovery_redirect_without_operator_policy(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes.api as module

    import poppy_agent
    company = SimpleNamespace(organization={'domain': 'new.example'}, source_url='https://new.example/.well-known/poppy.json',
                              identifier='https://new.example', protocol_version='1.0', document={}, issuer_metadata=None)
    async def discover(domain): return company
    async def inspect(*args, **kwargs):
        assert kwargs.get('authorize_destination') is None
        return {'anonymous_operations': [], 'account_operations': [], 'truncated': False}
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(module.ReadOnlyAPI, 'inspect', inspect)
    monkeypatch.delenv('POPPY_API_DESTINATIONS', raising=False)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions = asyncio.Lock(), {}
    async def run():
        result = await host._call('inspect', domain='old.example')
        assert result['success'] and result['domain'] == 'new.example'
    asyncio.run(run())


@pytest.mark.parametrize("version", ["0.4", "1.0"])
@pytest.mark.parametrize('method,security', [
    ('post', None),
    ('get', [{'apiKey': []}]),
])
def test_exact_inspection_missing_supported_operation_is_inconclusive(monkeypatch, method, security, version):
    from types import SimpleNamespace

    import poppy_hermes.api as module

    import poppy_agent
    import poppy_agent.openapi as sdk
    company = SimpleNamespace(organization={'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
                              identifier='https://example.com', protocol_version=version, issuer_metadata=None,
                              document={'apis': [{'type': 'openapi', 'url': 'https://example.com/schema'}]})
    descriptor = {'openapi': '3.1.0', 'paths': {'/action': {method: {'operationId': 'doAction', 'security': security}}}}
    async def discover(_): return company
    async def fetch(*args, **kwargs): return descriptor, 'https://example.com/schema'
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(sdk, '_fetch', fetch)
    host = object.__new__(module.APIHost)
    host.lock, host.sessions = asyncio.Lock(), {}
    async def run():
        result = await host._call('inspect', domain='example.com', operation_id='doAction')
        assert result['success'] and result['lookup_status'] == 'inconclusive'
        assert result['inspection']['anonymous_operations'] == []
        assert result['inspection']['account_operations'] == []
        assert 'unsupported or omitted' in result['message']
    asyncio.run(run())


@pytest.mark.parametrize(('version', 'document', 'expected'), [
    ('0.4', {}, 'unsupported_protocol'),
    ('1.0', {}, 'coverage_not_advertised'),
    ('1.0', {'tasks': {'endpoint': 'https://user:secret@example.com/tasks'}}, 'invalid_tasks_endpoint'),
    ('1.0', {'tasks': {'endpoint': 'https://example.com/tasks'}}, 'identity_not_configured'),
])
def test_prepare_skills_without_identity_checks_public_route(monkeypatch, version, document, expected):
    from types import SimpleNamespace

    import poppy_hermes.api as api

    import poppy_agent
    calls = []
    async def discover(domain):
        calls.append(domain)
        return SimpleNamespace(protocol_version=version, document=document)
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(api, 'identity_configured', lambda: False)
    monkeypatch.setattr(api, 'identity_error', lambda: {'success': False, 'error': 'identity_not_configured'})
    monkeypatch.setattr(api, 'SignedOutSession', lambda *a, **kw: pytest.fail('must not create session'))
    host = api.APIHost()
    try:
        result = host.call('prepare_skills', domain='example.com')
        assert result['error'] == expected and calls == ['example.com']
        assert 'secret' not in json.dumps(result) and not host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_skills_without_identity_discovery_failure_is_inconclusive(monkeypatch):
    import poppy_hermes.api as api

    import poppy_agent
    async def discover(domain): raise ValueError('secret')
    monkeypatch.setattr(poppy_agent, 'discover_async', discover)
    monkeypatch.setattr(api, 'identity_configured', lambda: False)
    host = api.APIHost()
    try:
        result = host.call('prepare_skills', domain='example.com')
        assert result['error'] == 'discovery_failed' and 'unknown' in result['message']
        assert 'secret' not in json.dumps(result) and not host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_prepare_skills_configured_unsupported_version_uses_session_discovery(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes.api as api

    import poppy_agent.session as session_module
    seen = []
    async def discover(domain):
        seen.append(domain)
        return SimpleNamespace(protocol_version='0.4')
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    monkeypatch.setattr(api, '_identity', lambda *a, **kw: ('https://agent.example/client', None, 'user', None))
    host = api.APIHost()
    try:
        result = host.call('prepare_skills', domain='example.com')
        assert result['error'] == 'unsupported_protocol'
        assert seen == ['example.com'] and not host.sessions
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


@pytest.mark.parametrize('renewed_coverage', ['excluded', 'unavailable'])
def test_page_renewal_holds_without_replaying(monkeypatch, renewed_coverage):
    from types import SimpleNamespace

    import httpx
    import poppy_hermes.api as api
    from cryptography.hazmat.primitives.asymmetric import ec

    import poppy_agent.session as session_module
    from poppy_agent.conversation import Signer

    company = SimpleNamespace(protocol_version='1.0', organization={'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', identifier='https://example.com',
        document={'tasks': {'endpoint': 'https://example.com/tasks'}}, issuer_metadata={})
    async def discover(_): return company
    async def safe(_): pass
    monkeypatch.setattr(session_module, 'discover_async', discover)
    monkeypatch.setattr(session_module, '_assert_safe_url', safe)
    monkeypatch.setattr(session_module, '_rate_limited', lambda *args: args[1] if len(args) > 1 else 0)
    monkeypatch.setattr(api, 'identity_configured', lambda: True)
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')
    monkeypatch.setattr(api, '_identity', lambda *args, **kwargs: ('https://agent.example/client', signer, 'person', None))
    monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'example.com': ['https://example.com/help']}))
    calls = []
    def handle(request):
        calls.append(request.url.path)
        if request.url.path == '/tasks':
            if calls.count('/tasks') == 1:
                return httpx.Response(200, json={'excluded_tasks': []})
            if renewed_coverage == 'unavailable':
                raise httpx.ConnectError('task service unavailable')
            return httpx.Response(200, json={'excluded_tasks': [{'task': 'Read help'}]})
        return httpx.Response(400, json={'error': 'session_ended'})
    monkeypatch.setattr(session_module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    host = api.APIHost()
    try:
        prepared = host.call('prepare_page', domain='example.com')
        assert prepared['task_coverage']['excluded_tasks'] == []
        held = host.call('read_page', session=prepared['session'], url='https://example.com/help')
        if renewed_coverage == 'excluded':
            assert held['error'] == 'coverage_required'
            assert held['task_coverage']['excluded_tasks'] == [{'task': 'Read help'}]
            assert 'do not perform excluded tasks' in held['message']
        else:
            assert held['error'] == 'coverage_unavailable'
            assert 'exclusions are unknown' in held['message']
            assert 'decide explicitly' in held['message']
            assert held['next_action'] == {'tool': 'poppy_api', 'action': 'prepare_page', 'domain': 'example.com'}
        assert calls == ['/tasks', '/help', '/tasks']
    finally:
        host.loop.call_soon_threadsafe(host.loop.stop)


def test_read_only_pages_normalizes_domain_keys_and_fails_closed_on_duplicates(monkeypatch):
    import poppy_hermes.api as api_module

    from poppy_agent import DiscoveryError
    host = api_module.APIHost()
    class FakeSession:
        company_host = 'example.com'
        async def read_page(self, url, *, authorize_page):
            if not authorize_page(url):
                raise DiscoveryError('url_not_authorized', 'denied')
            return {'url': url, 'title': 'Help', 'text': 'Allowed page'}
    from poppy_hermes.host import _current_scope_key, _remote_policy_key
    monkeypatch.setattr(api_module, 'identity_configured', lambda: True)
    host.sessions['s'] = (FakeSession(), None, None, _current_scope_key(), _remote_policy_key('POPPY_API_DESTINATIONS'))
    monkeypatch.setenv('POPPY_READ_ONLY_PAGES', json.dumps({'Example.COM.': ['https://example.com/help']}))
    assert host.call('read_page', session='s', url='https://example.com/help')['success'] is True
    for raw_policy in (
        json.dumps({'example.com': ['https://example.com/help'], 'EXAMPLE.COM': ['https://example.com/other']}),
        '{"example.com": [], "example.com": ["https://example.com/help"]}',
    ):
        monkeypatch.setenv('POPPY_READ_ONLY_PAGES', raw_policy)
        assert host.call('read_page', session='s', url='https://example.com/help')['error'] == 'page_not_authorized'

