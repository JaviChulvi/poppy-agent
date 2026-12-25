import json

import pytest

from poppy_agent import DiscoveryError


def test_installed_entry_point_registers_all_tools():
    from importlib.metadata import entry_points

    entry = next(ep for ep in entry_points(group="hermes_agent.plugins") if ep.name == "poppy")
    tools = {}

    class Context:
        def register_tool(self, **kwargs):
            tools[kwargs["name"]] = kwargs

    entry.load()(Context())
    assert set(tools) == {"poppy_discover", "poppy_search", "poppy_conversation", "poppy_catalog", "poppy_api", "poppy_mcp", "poppy_ask"}
    for tool_name, tool in tools.items():
        assert tool["schema"]["parameters"].get("additionalProperties") is False, f"{tool_name} missing additionalProperties: False"
    assert "anyOf" not in tools["poppy_search"]["schema"]["parameters"]
    description = tools["poppy_discover"]["schema"]["description"]
    for text in ("do NOT call tools",
                 "poppy-hermes-auth disconnect DOMAIN",
                 "poppy-hermes-auth status DOMAIN",
                 "retry disconnect if cleanup pending",
                 "poppy-hermes-auth forget DOMAIN",
                 "cite source_url"):
        assert text in description
    # Enforce runtime context-window budget on Hermes tool descriptions.
    total_desc_bytes = sum(
        len(t["schema"]["description"].encode())
        + sum(len(v.get("description", "").encode()) for v in t["schema"]["parameters"]["properties"].values())
        for t in tools.values()
    )
    assert total_desc_bytes <= 3200, f"Hermes tool descriptions grew to {total_desc_bytes}B (budget 3200B)"


def test_installed_hermes_requires_current_sdk():
    from importlib.metadata import requires, version

    from packaging.requirements import Requirement

    dependency = next(Requirement(item) for item in requires("poppy-hermes")
                      if Requirement(item).name == "poppy-agent")
    assert "0.0.9" not in dependency.specifier
    assert "0.2.0" not in dependency.specifier
    assert version("poppy-agent") in dependency.specifier


def test_hermes_registers_and_returns_json():
    import json

    import poppy_hermes as module
    class Context:
        def register_tool(self, **kwargs):
            if kwargs["name"] == "poppy_discover":
                self.tool = kwargs
    ctx = Context()
    module.register(ctx)
    data = json.loads(ctx.tool["handler"]({"domain": None}))
    assert data["error"] == "invalid_domain"


def test_hermes_search_uses_only_configured_index(monkeypatch):
    import json

    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    handler = ctx.tools["poppy_search"]["handler"]
    monkeypatch.delenv("POPPY_SEARCH_URL", raising=False)
    assert json.loads(handler({"query": "shoes"}))["error"] == "search_not_configured"
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://index.example")
    calls = []
    monkeypatch.setattr(module, "search", lambda query, **kwargs: calls.append((query, kwargs)) or {"results": []})
    assert json.loads(handler({"query": "shoes", "base_url": "https://attacker.example"}))["success"]
    assert calls[0][1]["base_url"] == "https://index.example"


def test_hermes_search_uses_profile_scoped_configuration(monkeypatch):
    import sys
    import types

    import poppy_hermes as module

    scope = types.ModuleType("agent.secret_scope")
    scope.get_secret = lambda name: "https://profile.example" if name == "POPPY_SEARCH_URL" else None
    monkeypatch.setitem(sys.modules, "agent", types.ModuleType("agent"))
    monkeypatch.setitem(sys.modules, "agent.secret_scope", scope)
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://other-profile.example")
    assert module._search_url() == "https://profile.example"
    scope.get_secret = lambda name: None
    assert module._search_url() is None


def test_hermes_empty_search_guides_retry_and_unverified_sites(monkeypatch):
    import poppy_hermes as module
    class Context:
        def register_tool(self, **kwargs):
            if kwargs["name"] == "poppy_search":
                self.search = kwargs["handler"]
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv("POPPY_SEARCH_URL", "http://localhost")
    monkeypatch.setattr(module, "search", lambda *args, **kwargs: {"results": []})
    result = json.loads(ctx.search({"query": "lodging"}))
    assert result["success"] and not result["results"]
    assert "Retry once" in result["guidance"]
    assert "only" in result["guidance"].lower() and "unverified" in result["guidance"]
    later_page = json.loads(ctx.search({"query": "lodging", "offset": 5}))
    assert later_page["success"] and not later_page["results"]
    assert "guidance" not in later_page


def test_hermes_discovery_reports_protocol_and_api_types(monkeypatch):
    import json
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setattr(module, "discover", lambda domain: SimpleNamespace(
        organization={"name": "Example", "domain": "example.com"}, source_url="https://example.com/.well-known/poppy.json", protocol_version="0.4",
        interfaces={"agent": {"protocols": [{"type": "ucp", "description": "Product questions"}]}, "apis": [{"type": "mcp", "description": "Catalog"}], "web": {"disabled": True}},
        document={"extensions": {"ucp": [{"version": "1"}]}}))
    data = json.loads(ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"}))
    assert data["interfaces"] == {"conversation_protocols": ["ucp"], "api_types": ["mcp"], "openapi": [], "web_advertised": True, "web_disabled": True, "web_unscoped": False, "browser_mode": "disabled", "hermes_browser_join_implemented": False}
    assert data["agent_protocols"][0]["description"] == "Product questions"
    assert data["apis"][0] == {"type": "mcp", "description": "Catalog"}
    assert data["extensions"] == [{"name": "ucp", "versions": ["1"]}]
    assert data["poppy_conversation_supported"] is False
    assert data["interface_access"] == "not_checked"


@pytest.mark.parametrize(('version', 'tasks', 'expected'), [
    ('1.0', {'endpoint': 'https://example.com/tasks'}, True),
    ('0.4', {'endpoint': 'https://example.com/tasks'}, False),
    ('1.0', None, False), ('1.0', {}, False), ('1.0', {'endpoint': '/tasks'}, False),
    ('1.0', {'endpoint': 'https://user:pass@example.com/tasks'}, False),
    ('1.0', {'endpoint': 'https://example.com:99999/tasks'}, False),
])
def test_discovery_routes_only_advertised_valid_task_endpoint(monkeypatch, version, tasks, expected):
    import poppy_hermes as module

    from poppy_agent import DiscoveryResult
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    document = {'organization': {'domain': 'example.com'}, 'tasks': tasks}
    result = DiscoveryResult('example.com', 'https://example.com/.well-known/poppy.json', version,
                             {'name': 'Example', 'domain': 'example.com'}, {'apis': []}, document)
    seen = []
    monkeypatch.setattr(module, 'discover', lambda domain: seen.append(domain) or result)
    payload = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))
    assert seen == ['example.com']
    assert ('task_coverage' in payload) is expected
    if expected:
        assert payload['task_coverage']['next_action'] == {'tool': 'poppy_api', 'action': 'prepare_skills', 'domain': 'example.com'}
        assert 'unknown' in payload['task_coverage']['message']
        assert 'https://example.com/tasks' not in json.dumps(payload)


@pytest.mark.parametrize('version', ['0.4', '1.0'])
@pytest.mark.parametrize(('web', 'advertised', 'mode'), [
    (None, False, 'ordinary_signed_out'),
    ({}, True, 'ordinary_signed_out'),
    ({'disabled': True}, True, 'disabled'),
    ({'browser_session_endpoint': 'https://example.com/join'}, True, 'join_required'),
])
def test_hermes_discovery_browser_mode(monkeypatch, version, web, advertised, mode):
    import json
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    interfaces = {} if web is None else {'web': web}
    monkeypatch.setattr(module, 'discover', lambda _: SimpleNamespace(
        organization={'name': 'Example', 'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
        protocol_version=version, interfaces=interfaces, document={}))
    result = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))['interfaces']
    assert result['web_advertised'] is advertised
    assert result['browser_mode'] == mode
    assert result['hermes_browser_join_implemented'] is False


def test_hermes_discovery_redacts_untrusted_error(monkeypatch):
    import json

    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    def fail(domain):
        raise DiscoveryError("secret-content" * 100, "secret-message" * 1000)
    monkeypatch.setattr(module, "discover", fail)
    result = ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"})
    assert json.loads(result) == {"success": False, "error": "discovery_failed", "message": "Discovery failed."}
    assert "secret" not in result


def test_hermes_search_returns_bounded_complete_results(monkeypatch):
    import poppy_hermes as module
    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs["handler"]
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv("POPPY_SEARCH_URL", "http://localhost")
    monkeypatch.setattr(module, "search", lambda *args, **kwargs: {"results": [
        {"domain": "first.example", "description": "x" * 9000},
        {"domain": "second.example", "description": "x" * 9000},
        {"domain": "third.example"},
    ]})
    encoded = ctx.tools["poppy_search"]({"query": "coffee"})
    result = json.loads(encoded)
    assert len(encoded) <= 16000
    assert result["success"] and result["truncated"]
    assert [item["domain"] for item in result["results"]] == ["first.example"]
    assert result["next_offset"] == 1


@pytest.mark.parametrize('limit', [1, 2])
def test_hermes_search_rejects_oversized_first_result(monkeypatch, limit):
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs['handler']
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    monkeypatch.setattr(module, 'search', lambda *a, **kw: {'results': [
        {'domain': 'large.example', 'description': 'x' * 17000}, {'domain': 'small.example'}][:limit]})
    result = json.loads(ctx.tools['poppy_search']({'query': 'coffee', 'limit': limit}))
    assert result['error'] == 'search_result_too_large' and not result['success']
    assert 'next_offset' not in result


def test_hermes_search_forwards_and_reports_agent_protocol(monkeypatch):
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    calls = []
    monkeypatch.setattr(module, 'search', lambda query, **kwargs: calls.append(kwargs) or {
        'results': [], 'applied_filters': {'agent_protocol': 'ucp'}})
    tool = ctx.tools['poppy_search']
    assert 'agent_protocol' in tool['schema']['parameters']['properties']
    result = json.loads(tool['handler']({'query': 'coffee', 'agent_protocol': 'ucp'}))
    assert calls[0]['agent_protocol'] == 'ucp'
    assert result['applied_filters'] == {'agent_protocol': 'ucp'}


def test_hermes_search_uses_sdk_validation(monkeypatch):
    import httpx
    import poppy_hermes as module

    from poppy_agent.search import search
    class Context:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'results': [], 'applied_filters': {'agent_protocol': 'ucp'}})
    monkeypatch.setattr(module, 'search', lambda *args, **kwargs: search(*args, **kwargs, transport=httpx.MockTransport(handler)))
    tool = ctx.tools['poppy_search']
    assert 'anyOf' not in tool['schema']['parameters']
    assert tool['schema']['parameters']['additionalProperties'] is False
    assert 'Provide query, agent_protocol, or both.' in tool['schema']['description']
    result = json.loads(tool['handler']({'agent_protocol': 'ucp', 'offset': 2}))
    assert result['success'] and result['applied_filters'] == {'agent_protocol': 'ucp'}
    assert 'q' not in requests[0].url.params and requests[0].url.params['offset'] == '2'
    assert json.loads(tool['handler']({}))['error'] == 'search_failed'
    for query, message in (('x' * 201, '200 characters'), (' '.join(['word'] * 33), '32 words')):
        result = json.loads(tool['handler']({'query': query}))
        assert result['error'] == 'search_failed' and message in result['message']
    assert len(requests) == 1


def test_discovery_limits_untrusted_descriptions(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    protocols = [{"type": "ucp", "description": "x" * 5000}] * 100
    monkeypatch.setattr(module, "discover", lambda domain: SimpleNamespace(
        organization={"name": "Example", "domain": "example.com"}, source_url="https://example.com/.well-known/poppy.json",
        protocol_version="1.0", interfaces={"agent": {"protocols": protocols}}, document={"extensions": {}}))
    data = json.loads(ctx.tools["poppy_discover"]["handler"]({"domain": "example.com"}))
    assert len(data["agent_protocols"]) == 20
    assert len(data["agent_protocols"][0]["description"]) == 500


def test_tool_routing_hides_unconfigured_directory(monkeypatch):
    import poppy_hermes as module
    class Context:
        tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs["name"]] = kwargs
    ctx = Context()
    module.register(ctx)
    search_tool = ctx.tools["poppy_search"]
    monkeypatch.delenv("POPPY_SEARCH_URL", raising=False)
    assert search_tool["check_fn"]() is False
    monkeypatch.setenv("POPPY_SEARCH_URL", "https://index.example")
    assert search_tool["check_fn"]() is True
    assert "not products" in search_tool["schema"]["description"]
    assert "do not claim Poppy support" in search_tool["schema"]["description"]
    assert "retry once with a few distinctive terms" in search_tool["schema"]["parameters"]["properties"]["query"]["description"]
    assert "poppy_catalog" in ctx.tools["poppy_discover"]["schema"]["description"]
    assert "poppy_catalog" in ctx.tools
    assert "not UCP Ask or MCP" in ctx.tools["poppy_conversation"]["schema"]["description"]


@pytest.mark.parametrize(('name', 'version', 'auth', 'grants', 'expected'), [
    ('Holla', '1.0', {'disabled': True}, None, (None, None, True)),
    ('Stacktree', '1.0', {}, ['refresh_token', 'authorization_code', 'urn:ietf:params:oauth:grant-type:device_code'], (True, True, True)),
    ('Himalayas', '1.0', {}, ['refresh_token', 'authorization_code'], (True, False, True)),
    ('Unknown', '1.0', {}, None, (None, None, True)),
    ('Legacy', '0.4', {}, ['refresh_token', 'authorization_code'], (True, False, False)),
])
def test_discovery_reports_sign_in_capabilities_without_urls(monkeypatch, name, version, auth, grants, expected):
    import json
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    metadata = None if grants is None else {'issuer': 'https://issuer.example', 'grant_types_supported': grants,
                                             'authorization_endpoint': 'https://issuer.example/secret-url'}
    result = SimpleNamespace(organization={'name': name, 'domain': 'example.com'}, source_url='https://example.com/.well-known/poppy.json',
        protocol_version=version, interfaces={'web': {}}, document={'auth': auth},
        identifier='https://issuer.example', issuer_metadata=metadata)
    monkeypatch.setattr(module, 'discover', lambda domain: result)
    raw = ctx.tools['poppy_discover']['handler']({'domain': 'example.com'})
    data = json.loads(raw)['sign_in']
    assert (data['direct']['advertised'], data['device']['advertised'], data['poppy_1x']) == expected
    assert data['sign_in_disabled'] is (name == 'Holla')
    if name == 'Holla':
        assert data['direct']['enabled'] is False and data['device']['enabled'] is False
    else:
        assert data['direct']['enabled'] == data['direct']['advertised']
        assert data['device']['enabled'] == data['device']['advertised']
    assert data['direct']['sdk_flow_implemented'] and data['device']['sdk_flow_implemented']
    assert data['direct']['hermes_operator_flow_implemented'] and data['device']['hermes_operator_flow_implemented']
    assert data['account_authorization'] == 'not_checked'
    assert 'issuer.example' not in raw and 'secret-url' not in raw


def test_discovery_scope_metadata_is_bounded_and_not_authorization(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    company = SimpleNamespace(organization={'name': 'Cliffside', 'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json', protocol_version='1.0', interfaces={},
        document={'auth': {'scopes': {'orders:read': 'Read orders', 'x' * 201: 'invalid',
                                       'profile': 'a' * 501, **{f'scope{i}': 'description' for i in range(20)}}}},
        identifier='https://issuer.example', issuer_metadata={'issuer': 'https://issuer.example',
            'scopes_supported': ['orders:read', 'bad scope', 'y' * 201] + ['other'] * 20})
    monkeypatch.setattr(module, 'discover', lambda _: company)
    data = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))['sign_in']
    assert data['scope_descriptions'][0] == {'name': 'orders:read', 'description': 'Read orders', 'description_truncated': False}
    assert data['scope_descriptions'][1]['description_truncated'] and len(data['scope_descriptions'][1]['description']) == 500
    assert data['scope_descriptions_incomplete'] and data['issuer_scopes_incomplete']
    assert data['issuer_scopes_supported'][0] == 'orders:read' and 'bad scope' not in data['issuer_scopes_supported']
    assert all(len(item['name']) <= 200 for item in data['scope_descriptions'])
    assert data['account_authorization'] == 'not_checked'
    company.issuer_metadata['issuer'] = 'https://other.example'
    data = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))['sign_in']
    assert data['issuer_scopes_supported'] is None
    company.document['auth']['scopes'] = {}
    assert module._sign_in_capabilities(company)['scope_descriptions'] == []
    company.document['auth']['scopes'] = 'invalid'
    assert module._sign_in_capabilities(company)['scope_descriptions'] is None


def test_discover_surfaces_session_access_resource_scopes_scope_hints_and_web_unscoped(monkeypatch):
    from types import SimpleNamespace

    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs
    ctx = Context()
    module.register(ctx)
    company = SimpleNamespace(
        organization={'name': 'Shop', 'domain': 'example.com'},
        source_url='https://example.com/.well-known/poppy.json',
        protocol_version='1.0',
        interfaces={
            'agent': {'protocols': [
                {'type': 'poppy', 'description': 'Support', 'access': 'session'},
                {'type': 'poppy', 'description': 'Private', 'access': 'signed_in'},
                {'type': 'poppy', 'description': 'Legacy', 'access': 'signed_out'},
            ]},
            'web': {'unscoped': True, 'browser_session_endpoint': 'https://example.com/join'},
        },
        document={'auth': {'scope_hints': {
            'orders:read': {'changes': 'none', 'personal_data': True, 'extra': 'ignored'},
            'orders:future': {'changes': 'custom_level', 'personal_data': False},
            'bad scope': {'changes': 'none', 'personal_data': False},
            'bad': {'changes': 'none', 'personal_data': 'yes'},
        }}},
        identifier='https://issuer.example',
        issuer_metadata={'issuer': 'https://issuer.example', 'grant_types_supported': ['refresh_token']},
        protected_resource_metadata={'resource': 'https://example.com', 'scopes_supported': ['orders:read', 'bad scope']},
    )
    monkeypatch.setattr(module, 'discover', lambda _: company)
    data = json.loads(ctx.tools['poppy_discover']['handler']({'domain': 'example.com'}))
    assert data['agent_protocols'][0]['access'] == 'session'
    assert data['agent_protocols'][1]['access'] == 'signed_in'
    assert data['agent_protocols'][2]['access'] is None
    assert data['interfaces']['web_unscoped'] is True
    assert data['sign_in']['resource_scopes_supported'] == ['orders:read']
    assert data['sign_in']['resource_scopes_incomplete'] is True
    assert data['sign_in']['scope_hints'] == {
        'orders:read': {'changes': 'none', 'personal_data': True},
        'orders:future': {'changes': 'irreversible', 'personal_data': False},
    }
    assert data['sign_in']['scope_hints_incomplete'] is True
    many = {f's{i}': {'changes': 'none', 'personal_data': False} for i in range(25)}
    hints, incomplete = module._normalize_scope_hints(many)
    assert len(hints) == 20 and incomplete is True
    company.protected_resource_metadata = {'resource': 'https://other.example', 'scopes_supported': ['orders:read']}
    assert module._sign_in_capabilities(company)['resource_scopes_supported'] is None


def test_sign_in_capabilities_ignore_unverified_issuer_and_preserve_disabled():
    from types import SimpleNamespace

    from poppy_hermes import _sign_in_capabilities
    company = SimpleNamespace(protocol_version='1.0', document={'auth': {}}, identifier='https://company.example',
                              issuer_metadata={'issuer': 'https://other.example', 'grant_types_supported': ['authorization_code']})
    value = _sign_in_capabilities(company)
    assert value['issuer_metadata_verified'] is False and value['direct']['advertised'] is None
    company.document['auth']['disabled'] = True
    company.issuer_metadata['issuer'] = company.identifier
    value = _sign_in_capabilities(company)
    assert value['direct']['advertised'] is True and value['direct']['enabled'] is False
    assert value['device']['advertised'] is False and value['device']['enabled'] is False


def test_bundled_known_company_skill_only_when_supported(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import poppy_hermes

    class OldContext:
        def __init__(self):
            self.tools = {}
        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs

    class SkillContext(OldContext):
        def register_skill(self, name, path):
            self.skill = (name, path)

    old = OldContext()
    poppy_hermes.register(old)
    assert 'poppy:known-company' not in old.tools['poppy_discover']['schema']['description']
    monkeypatch.setattr(poppy_hermes, '_local_origin', lambda *a, **kw: ('key', 'session', 'profile'))
    monkeypatch.setattr(poppy_hermes, '_session_owner', lambda *a, **kw: ('local', 'key', 'session', 'profile', False, ''))
    monkeypatch.setattr(poppy_hermes, 'identity_configured', lambda: True)
    class CaptureHost:
        def call(self, action, **kwargs):
            return kwargs
    monkeypatch.setattr(poppy_hermes, 'Host', lambda **kw: CaptureHost())
    start_args = json.loads(old.tools['poppy_conversation']['handler']({'action': 'start', 'domain': 'example.com', 'text': 'Help'}, session_id='session'))
    assert start_args['origin'] and not start_args.get('enable_operations')
    current = SkillContext()
    poppy_hermes.register(current)
    name, path = current.skill
    assert name == 'known-company' and Path(path).is_file()
    for context in (old, current):
        assert 'cite source_url' in context.tools['poppy_discover']['schema']['description']
    assert 'skill_view on poppy:known-company' in current.tools['poppy_discover']['schema']['description']
    assert "do NOT call tools" in current.tools['poppy_discover']['schema']['description']
    # The skill is registered but skill_view is absent from this session's tools.
    assert 'skill_view' not in current.tools
    monkeypatch.setattr(poppy_hermes, 'discover', lambda domain: SimpleNamespace(
        organization={'name': 'Example', 'domain': domain}, source_url='https://example.com/.well-known/poppy.json',
        protocol_version='0.4', interfaces={}, document={}))
    for context in (old, current):
        result = json.loads(context.tools['poppy_discover']['handler']({'domain': 'example.com'}))
        assert result['success'] and result['domain'] == 'example.com'


def test_hermes_search_projects_legacy_results_and_keeps_next_page(monkeypatch):
    import poppy_hermes as module
    class Context:
        def __init__(self): self.tools = {}
        def register_tool(self, **kwargs): self.tools[kwargs['name']] = kwargs['handler']
    ctx = Context()
    module.register(ctx)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'http://localhost')
    def search(*args, **kwargs):
        assert kwargs['view'] == 'simple'
        return {'results': [{'domain': 'example.com', 'organization': {'name': 'Example'},
                             'homepage': {'description': 'Coffee', 'source_url': 'https://example.com/'},
                             'discovery_source_url': 'https://example.com/.well-known/poppy.json',
                             'match_evidence': ['internal']}], 'next_offset': 5}
    monkeypatch.setattr(module, 'search', search)
    result = json.loads(ctx.tools['poppy_search']({'query': 'coffee'}))
    assert result == {'success': True, 'results': [{'name': 'Example', 'domain': 'example.com',
        'url': 'https://example.com/', 'description': 'Coffee',
        'poppy_url': 'https://example.com/.well-known/poppy.json'}], 'truncated': True, 'next_offset': 5}


def test_hermes_search_url_fails_closed_on_unscoped_multiplex_secret(monkeypatch):
    import sys
    import types

    import poppy_hermes as module

    class UnscopedSecretError(RuntimeError):
        pass

    scope = types.ModuleType('agent.secret_scope')
    scope.UnscopedSecretError = UnscopedSecretError

    def raise_unscoped(_name):
        raise UnscopedSecretError('no secret scope')

    scope.get_secret = raise_unscoped
    monkeypatch.setitem(sys.modules, 'agent', types.ModuleType('agent'))
    monkeypatch.setitem(sys.modules, 'agent.secret_scope', scope)
    monkeypatch.setenv('POPPY_SEARCH_URL', 'https://must-not-leak.example')
    assert module._search_url() is None

