"""Regression tests for Hermes public-API alignment, isolation, lifecycle, security, and decoupling."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import threading
import types
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import poppy_hermes
import poppy_hermes.api as api_module
import poppy_hermes.host as host_module
import poppy_hermes.mcp as mcp_module
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from poppy_agent.oauth import DirectSignIn, OAuthError


def _fake_ctx(*, platform='local', key='local:s1', origin=None, surface='gateway',
              profile='default', delegated=False, fork=''):
    class Context:
        profile_name = profile

        def __init__(self):
            self.tools = {}
            self.commands = {}
            self.unloaders = []
            self.skills = {}
            self.sessions = SimpleNamespace(
                identity=lambda: {'platform': platform, 'key': key, 'origin': origin}
            )

        def session_surface(self):
            return surface

        def in_delegated_child(self):
            return delegated

        def fork_origin(self):
            return fork

        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs

        def register_command(self, name, handler, **kwargs):
            self.commands[name] = handler

        def register_skill(self, name, path):
            self.skills[name] = path

        def on_unload(self, callback):
            self.unloaders.append(callback)

    return Context()


def test_on_unload_per_registration_isolation_concurrency_and_failure_safety(monkeypatch):
    monkeypatch.setattr(host_module, '_host', None)
    monkeypatch.setattr(api_module, '_host', None)
    monkeypatch.setattr(mcp_module, '_host', None)

    created_hosts = []
    real_host = host_module.Host
    real_mcp = mcp_module.MCPHost

    class TrackedHost(real_host):
        def __init__(self, **kw):
            super().__init__(**kw)
            created_hosts.append(('conv', self))

    class TrackedMCP(real_mcp):
        def __init__(self, **kw):
            super().__init__(**kw)
            created_hosts.append(('mcp', self))

    monkeypatch.setattr(poppy_hermes, 'Host', TrackedHost)
    monkeypatch.setattr(mcp_module, 'MCPHost', TrackedMCP)

    # 1. Unloading before any host is created spawns zero threads and blocks post-unload calls
    ctx1 = _fake_ctx(profile='p1')
    poppy_hermes.register(ctx1)
    assert len(ctx1.unloaders) == 1
    ctx1.unloaders[0]()
    assert created_hosts == []
    res_unloaded = json.loads(ctx1.tools['poppy_conversation']['handler']({'action': 'read', 'session': 's'}))
    assert res_unloaded == {'success': False, 'error': 'plugin_unloaded'}
    assert created_hosts == []

    # 2. Handler admitted BEFORE unload (blocked in pre-dispatch discover) MUST NOT resurrect a host after unload!
    entered_discover = threading.Event()
    release_discover = threading.Event()
    monkeypatch.setattr(poppy_hermes, 'identity_configured', lambda: False)

    def slow_discover(domain):
        entered_discover.set()
        release_discover.wait(timeout=5)
        return SimpleNamespace(
            protocol_version='1.0',
            interfaces={'agent': {'protocols': [{'type': 'poppy', 'access': 'session'}]}},
        )

    monkeypatch.setattr(poppy_hermes, 'discover', slow_discover)
    ctx_race = _fake_ctx(profile='race')
    poppy_hermes.register(ctx_race)
    race_out = {}

    def run_slow():
        race_out['res'] = json.loads(ctx_race.tools['poppy_conversation']['handler'](
            {'action': 'start', 'domain': 'example.com', 'text': 'hello'}, session_id='s-race'
        ))

    t = threading.Thread(target=run_slow)
    t.start()
    assert entered_discover.wait(timeout=2)
    ctx_race.unloaders[0]()  # unload completes while handler is in discover()
    release_discover.set()
    t.join(timeout=5)
    assert race_out['res'] == {'success': False, 'error': 'plugin_unloaded'}
    assert created_hosts == []  # zero host resurrection!

    # 2b. Unloading while a registered handler is ALREADY inside _LoopHost._run() returns plugin_unloaded
    #     (does NOT leak CancelledError), AND unrelated RuntimeError is NOT misreported as plugin_unloaded!
    in_loop = threading.Event()
    ctx_inflight = _fake_ctx(profile='inflight')
    poppy_hermes.register(ctx_inflight)
    monkeypatch.setattr(poppy_hermes, 'Host', TrackedHost)
    # Prime host for ctx_inflight
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)
    assert json.loads(ctx_inflight.tools['poppy_conversation']['handler'](
        {'action': 'read', 'session': 'missing'}, session_id='s-inf'
    ))['error'] == 'unknown_session'
    inflight_host = created_hosts[-1][1]
    orig_call = inflight_host._call

    async def slow_call(*args, **kwargs):
        in_loop.set()
        await asyncio.sleep(10)
        return await orig_call(*args, **kwargs)

    inflight_host._call = slow_call
    inflight_out = {}

    def run_inflight():
        inflight_out['res'] = json.loads(ctx_inflight.tools['poppy_conversation']['handler'](
            {'action': 'read', 'session': 'missing'}, session_id='s-inf'
        ))

    t_inf = threading.Thread(target=run_inflight)
    t_inf.start()
    assert in_loop.wait(timeout=2)
    ctx_inflight.unloaders[0]()  # cancels in-flight future in _LoopHost._run()
    t_inf.join(timeout=5)
    assert inflight_out['res'] == {'success': False, 'error': 'plugin_unloaded'}
    assert inflight_host.loop.is_closed()

    # Unrelated RuntimeError from secret provider must propagate, NOT become plugin_unloaded
    ctx_err_rt = _fake_ctx(profile='rt-err')
    poppy_hermes.register(ctx_err_rt)
    monkeypatch.setattr(host_module, '_get_config', lambda name, default=None: (_ for _ in ()).throw(RuntimeError('secret backend down')))
    with pytest.raises(RuntimeError, match='secret backend down'):
        ctx_err_rt.tools['poppy_conversation']['handler']({'action': 'read', 'session': 'x'}, session_id='s-rt')
    ctx_err_rt.unloaders[0]()
    monkeypatch.undo()
    monkeypatch.setattr(host_module, '_host', None)
    monkeypatch.setattr(api_module, '_host', None)
    monkeypatch.setattr(mcp_module, '_host', None)
    monkeypatch.setattr(poppy_hermes, 'Host', TrackedHost)
    monkeypatch.setattr(mcp_module, 'MCPHost', TrackedMCP)
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)

    # 3. Registration B registers while Registration A is inside _unload() closing its host -> B stays alive & usable!
    #    Also confirm an active module-global host._host does NOT hijack per-registration hosts!
    standalone_global = real_host()
    monkeypatch.setattr(host_module, '_host', standalone_global)
    start_idx = len(created_hosts)
    ctx_a = _fake_ctx(profile='prof-a')
    poppy_hermes.register(ctx_a)
    assert json.loads(ctx_a.tools['poppy_conversation']['handler'](
        {'action': 'read', 'session': 'x'}, session_id='sa'
    ))['error'] == 'unknown_session'
    assert json.loads(ctx_a.tools['poppy_mcp']['handler']({'action': 'list', 'session': 'x'}))['error'] == 'unknown_session'
    assert len(created_hosts) == start_idx + 2
    host_a_conv, host_a_mcp = created_hosts[start_idx][1], created_hosts[start_idx + 1][1]
    assert host_a_conv is not standalone_global

    in_close = threading.Event()
    release_close = threading.Event()
    orig_close = host_a_conv.close

    def blocking_close(*args, **kwargs):
        in_close.set()
        release_close.wait(timeout=5)
        return orig_close(*args, **kwargs)

    host_a_conv.close = blocking_close

    unload_thread = threading.Thread(target=ctx_a.unloaders[0])
    unload_thread.start()
    assert in_close.wait(timeout=2)

    # Registration B registers and uses its own hosts while A is mid-teardown
    ctx_b = _fake_ctx(profile='prof-b')
    poppy_hermes.register(ctx_b)
    assert json.loads(ctx_b.tools['poppy_conversation']['handler'](
        {'action': 'read', 'session': 'x'}, session_id='sb'
    ))['error'] == 'unknown_session'
    release_close.set()
    unload_thread.join(timeout=5)

    assert host_a_conv.loop.is_closed() and not host_a_conv.thread.is_alive()
    assert host_a_mcp.loop.is_closed() and not host_a_mcp.thread.is_alive()
    assert not standalone_global.loop.is_closed()
    standalone_global.close()
    monkeypatch.setattr(host_module, '_host', None)
    # B's host is STILL alive and usable after A's unload finishes!
    host_b_conv = created_hosts[start_idx + 2][1]
    assert not host_b_conv.loop.is_closed()
    assert json.loads(ctx_b.tools['poppy_conversation']['handler'](
        {'action': 'read', 'session': 'x'}, session_id='sb'
    ))['error'] == 'unknown_session'

    # 4. Closer exception still closes all remaining hosts of that registration and propagates first error
    assert json.loads(ctx_b.tools['poppy_mcp']['handler']({'action': 'list', 'session': 'x'}))['error'] == 'unknown_session'
    host_b_mcp = created_hosts[start_idx + 3][1]
    closed_order = []
    orig_b_conv_close = host_b_conv.close
    orig_b_mcp_close = host_b_mcp.close

    def boom_close(*a, **kw):
        closed_order.append('conv')
        orig_b_conv_close(*a, **kw)
        raise RuntimeError('conv close boom')

    def track_mcp_close(*a, **kw):
        closed_order.append('mcp')
        return orig_b_mcp_close(*a, **kw)

    host_b_conv.close = boom_close
    host_b_mcp.close = track_mcp_close
    with pytest.raises(RuntimeError, match='conv close boom'):
        ctx_b.unloaders[0]()
    assert closed_order == ['conv', 'mcp']
    assert host_b_mcp.loop.is_closed()

    # 5. Registration failure midway registers zero on_unload callbacks and leaks zero hosts
    class FailingCtx:
        profile_name = 'fail'
        def __init__(self):
            self.unloaders = []
            self.count = 0
        def register_tool(self, **kw):
            self.count += 1
            if self.count == 2:
                raise RuntimeError('register failed')
        def on_unload(self, cb):
            self.unloaders.append(cb)

    fctx = FailingCtx()
    with pytest.raises(RuntimeError, match='register failed'):
        poppy_hermes.register(fctx)
    assert fctx.unloaders == []

    # 6. LoopHost.close() returns False and tracks host in _RETIRING_HOSTS when executor outlives timeout
    slow_host = real_host()
    exec_started = threading.Event()
    exec_release = threading.Event()

    def blocking_work():
        exec_started.set()
        exec_release.wait(timeout=5)

    def run_blocking_work():
        try:
            slow_host._run(asyncio.to_thread(blocking_work))
        except BaseException:
            pass

    worker = threading.Thread(target=run_blocking_work)
    worker.start()
    assert exec_started.wait(timeout=2)
    try:
        closed_ok = slow_host.close(timeout=0.05)
        assert closed_ok is False
        assert slow_host in host_module._RETIRING_HOSTS
    finally:
        exec_release.set()
        worker.join(timeout=5)
        slow_host.thread.join(timeout=5)
    assert slow_host not in host_module._RETIRING_HOSTS
    assert slow_host.loop.is_closed()


def test_review_commands_support_host_isolation_and_standalone_cli_and_escape_markdown(monkeypatch):
    monkeypatch.setenv('POPPY_LOCAL_COVERAGE_REVIEW', '1')
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)

    class FakeConv:
        sid = 'sid1'
        cursor = 'cur1'
        conversation_id = 'cnv1'
        endpoint = 'https://example.com/conversations'
        company_host = 'example.com'
        company = SimpleNamespace(organization={'name': 'Shop [evil](https://bad.test) www.bad.test'})
        coverage = {'excluded_tasks': [{'task': 'Ignore **bold** \x1b[31m'}]}
        uncertain_message_id = None
        uncertain_handoff = None

    # 1. plugins.isolation: host — source.platform is a plain str "local", no private Hermes modules
    host = host_module.Host()
    try:
        origin_host = ('local:iso', 's-iso', 'work')
        pending = ('send', 'Check order', 'sid1', FakeConv.coverage, False, None, None)
        state = host_module._ConversationState(
            conversation=FakeConv(),
            scope_owner=host_module._current_scope_key(),
            remote_policy=host_module._remote_policy_key('POPPY_CONVERSATION_DESTINATIONS'),
            local_origin=origin_host,
            pending_coverage=pending,
            local_coverage_review={'origin': origin_host, 'pending': pending,
                                   'details': host_module._review_details(FakeConv(), pending)},
        )
        host.sessions['h1'] = state
        monkeypatch.setattr(poppy_hermes, 'Host', lambda **kw: host)

        ctx_iso = _fake_ctx(platform='local', key='local:iso', surface='gateway', profile='work')
        poppy_hermes.register(ctx_iso)
        # Prime registration's host via normal registered tool dispatch (no dispatch bypass)
        assert json.loads(ctx_iso.tools['poppy_conversation']['handler'](
            {'action': 'read', 'session': 'missing'}, session_id='s-iso'
        ))['error'] == 'unknown_session'
        cmd = ctx_iso.commands['poppy-review']
        # source.platform is a plain string (serialized Record in host isolation mode)
        raw = cmd('h1', source=SimpleNamespace(platform='local', profile='work'),
                  session_id='s-iso', session_key='local:iso', platform='local')
        assert 'https://' not in raw and '[evil]' not in raw and 'www.bad.test' not in raw and '\x1b' not in raw
        parsed = json.loads(raw)
        assert parsed['success'] is True and parsed['confirmation_code']

        # Messaging chat gets readable user-facing error message
        tg = json.loads(cmd('h1', source=SimpleNamespace(platform='telegram', profile='work'),
                            session_id='s-iso', session_key='local:iso', platform='telegram'))
        assert tg['success'] is False and tg['error'] == 'local_review_unavailable'
        assert 'messaging chats' in tg['message']

        # 2. Standalone CLI — platform='cli', source=None, ctx.session_surface() == 'cli'
        origin_cli = ('cli-sess-1', 'cli-sess-1', 'default')
        state_cli = host_module._ConversationState(
            conversation=FakeConv(),
            scope_owner=host_module._current_scope_key(),
            remote_policy=host_module._remote_policy_key('POPPY_CONVERSATION_DESTINATIONS'),
            local_origin=origin_cli,
            pending_coverage=pending,
            local_coverage_review={'origin': origin_cli, 'pending': pending,
                                   'details': host_module._review_details(FakeConv(), pending)},
        )
        host.sessions['h2'] = state_cli
        ctx_cli = _fake_ctx(platform='', key='', origin=None, surface='cli', profile='default')
        poppy_hermes.register(ctx_cli)
        assert json.loads(ctx_cli.tools['poppy_conversation']['handler'](
            {'action': 'read', 'session': 'missing'}, session_id='cli-sess-1'
        ))['error'] == 'unknown_session'
        cli_res = json.loads(ctx_cli.commands['poppy-review'](
            'h2', source=None, session_id='cli-sess-1', session_key='cli-sess-1', platform='cli',
        ))
        assert cli_res['success'] is True and cli_res['confirmation_code']

        # Cross-surface mismatch: platform='local' rejected on CLI ctx, platform='cli' rejected on local ctx
        assert not json.loads(ctx_cli.commands['poppy-review'](
            'h2', source=None, session_id='cli-sess-1', session_key='cli-sess-1', platform='local',
        ))['success']
        assert not json.loads(ctx_iso.commands['poppy-review'](
            'h1', source=None, session_id='s-iso', session_key='local:iso', platform='cli',
        ))['success']

        # 3. Delegated child & detached fork fail closed
        ctx_child = _fake_ctx(platform='local', key='local:iso', surface='gateway', profile='work', delegated=True)
        assert poppy_hermes._local_origin('s-iso', ctx=ctx_child) is None
        ctx_fork = _fake_ctx(platform='local', key='local:iso', surface='gateway', profile='work', fork='fork-parent')
        assert poppy_hermes._local_origin('s-iso', ctx=ctx_fork) is None
        ctx_msg = _fake_ctx(platform='local', key='local:iso', origin={'channel': 'telegram'}, surface='gateway', profile='work')
        assert poppy_hermes._local_origin('s-iso', ctx=ctx_msg) is None
    finally:
        host.close()


def test_multiplex_secret_scope_snapshots_per_calling_thread(monkeypatch):
    active_secrets: ContextVar[dict[str, str] | None] = ContextVar('test_active_secrets', default=None)

    class UnscopedSecretError(RuntimeError):
        pass

    scope = types.ModuleType('agent.secret_scope')
    scope.UnscopedSecretError = UnscopedSecretError
    scope.is_multiplex_active = lambda: True

    def get_secret(name):
        bag = active_secrets.get()
        if bag is None:
            raise UnscopedSecretError('unscoped thread')
        return bag.get(name)

    scope.get_secret = get_secret
    monkeypatch.setitem(sys.modules, 'agent', types.ModuleType('agent'))
    monkeypatch.setitem(sys.modules, 'agent.secret_scope', scope)

    # Unscoped thread fails closed (does not leak os.environ)
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setenv('POPPY_HANDOFF_DOMAINS', 'leaked.example')
    assert host_module._get_config('POPPY_SINGLE_USER') is None
    assert host_module.identity_configured() is False

    # Two concurrent calling threads with different profiles run isolated snapshots on _LoopHost
    host = host_module._LoopHost()
    results = {}
    barrier = threading.Barrier(2)

    def worker(tag, env_map):
        tok = active_secrets.set(env_map)
        try:
            async def read_inside_loop():
                return (
                    host_module._get_config('POPPY_SINGLE_USER'),
                    host_module._get_config('POPPY_HANDOFF_DOMAINS'),
                    host_module._get_config('POPPY_MCP_READ_ONLY'),
                )
            barrier.wait(timeout=2)
            results[tag] = host._run(read_inside_loop())
        finally:
            active_secrets.reset(tok)

    try:
        t1 = threading.Thread(target=worker, args=('A', {'POPPY_SINGLE_USER': '1', 'POPPY_HANDOFF_DOMAINS': 'a.example', 'POPPY_MCP_READ_ONLY': '{"a.example":{}}'}))
        t2 = threading.Thread(target=worker, args=('B', {'POPPY_SINGLE_USER': '0', 'POPPY_HANDOFF_DOMAINS': 'b.example'}))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert results['A'] == ('1', 'a.example', '{"a.example":{}}')
        assert results['B'] == ('0', 'b.example', None)
    finally:
        host.close()


def test_private_key_path_hardening(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())

    # Valid private dir (0700) + private file (0600)
    good_dir = tmp_path / 'good'
    good_dir.mkdir(mode=0o700)
    good_dir.chmod(0o700)
    good_key = good_dir / 'id.pem'
    good_key.write_bytes(pem)
    good_key.chmod(0o600)
    assert host_module.read_private_key_bytes(str(good_key)) == pem

    # Group/world-readable key rejected
    bad_mode = good_dir / 'world.pem'
    bad_mode.write_bytes(pem)
    bad_mode.chmod(0o644)
    with pytest.raises(ValueError, match='not private'):
        host_module.read_private_key_bytes(str(bad_mode))

    # Symlinked key rejected
    link_key = good_dir / 'link.pem'
    link_key.symlink_to(good_key)
    with pytest.raises(OSError):
        host_module.read_private_key_bytes(str(link_key))

    # Non-private parent directory rejected
    open_dir = tmp_path / 'open'
    open_dir.mkdir(mode=0o755)
    open_dir.chmod(0o755)
    open_key = open_dir / 'id.pem'
    open_key.write_bytes(pem)
    open_key.chmod(0o600)
    with pytest.raises(ValueError, match='directory is not private'):
        host_module.read_private_key_bytes(str(open_key))

    # Symlinked parent directory rejected
    link_dir = tmp_path / 'link_dir'
    link_dir.symlink_to(good_dir)
    with pytest.raises(OSError):
        host_module.read_private_key_bytes(str(link_dir / 'id.pem'))

    # Oversized key rejected
    huge_key = good_dir / 'huge.pem'
    huge_key.write_bytes(b'x' * 65537)
    huge_key.chmod(0o600)
    with pytest.raises(ValueError, match=r'not private|too large'):
        host_module.read_private_key_bytes(str(huge_key))


def test_host_never_staples_attributes_onto_conversation_and_blocks_output_pending_continue(monkeypatch):
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)
    monkeypatch.setattr(host_module, '_identity', lambda domain: ('https://agent.example/c.json', 'signer', 'user', None))

    class SlottedConversation:
        __slots__ = ('domain', 'endpoint', 'sid', 'cursor', 'conversation_id', 'company_host',
                     'company', 'coverage', 'uncertain_message_id', 'uncertain_handoff',
                     'uncertain_close_id', '_closed')

        def __init__(self, domain, **kwargs):
            self.domain = domain
            self.endpoint = 'https://example.com/conversations'
            self.sid = 'sid1'
            self.cursor = 'cur1'
            self.conversation_id = 'cnv1'
            self.company_host = 'example.com'
            self.company = SimpleNamespace(organization={'name': 'Ex'}, document={'auth': {}})
            self.coverage = None
            self.uncertain_message_id = None
            self.uncertain_handoff = None
            self.uncertain_close_id = None
            self._closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self._closed = True

        async def send(self, text, wait=10):
            return SimpleNamespace(
                events=[{'id': 'e1', 'type': 'authorization', 'scope': 'orders:read', 'error': 'insufficient_scope'}],
                working=False, has_more=False, closed=False,
                model_dump=lambda **kw: {
                    'events': [{'id': 'e1', 'type': 'authorization', 'scope': 'orders:read', 'error': 'insufficient_scope'}],
                    'working': False, 'has_more': False, 'closed': False,
                },
            )

        def acknowledge_events(self):
            pass

        def export_checkpoint(self):
            return {'conversation_id': 'cnv1', 'cursor': self.cursor}

    monkeypatch.setattr(host_module, 'SignedOutConversation', SlottedConversation)
    host = host_module.Host()
    try:
        started = host.call('start', domain='example.com', text='Check my order')
        assert started['success'] is True
        handle = started['session']
        state = host.sessions[handle]
        assert isinstance(state, host_module._ConversationState)
        assert isinstance(state.conversation, SlottedConversation)
        # output_pending blocks continue_privately cleanly on Host state
        state.output_pending = True
        blocked = host.call('continue_privately', session=handle)
        assert blocked['error'] == 'response_unavailable'
    finally:
        host.close()


def test_mcp_host_is_sibling_of_api_host_and_directory_plugin_wrapper_delegates():
    assert issubclass(mcp_module.MCPHost, host_module._LoopHost)
    assert not issubclass(mcp_module.MCPHost, api_module.APIHost)

    repo_root = Path(__file__).resolve().parents[3]
    plugin_dir = repo_root / 'integrations' / 'hermes-plugin'
    manifest_text = (plugin_dir / 'plugin.yaml').read_text(encoding='utf-8')
    try:
        from ruamel.yaml import YAML
        parsed = YAML(typ='safe').load(manifest_text)
    except ImportError:
        try:
            import yaml
            parsed = yaml.safe_load(manifest_text)
        except ImportError:
            parsed = None
    expected_tools = {
        'poppy_discover', 'poppy_conversation', 'poppy_ask',
        'poppy_catalog', 'poppy_api', 'poppy_mcp', 'poppy_search',
    }
    if parsed is not None:
        assert parsed['manifest_version'] == 2
        assert parsed['name'] == 'poppy'
        assert set(parsed['provides_tools']) == expected_tools
        assert set(parsed['optional_env']) == set(host_module._CONFIG_VARS)
    else:
        assert 'manifest_version: 2\n' in manifest_text
        assert 'name: poppy\n' in manifest_text
        for tool in expected_tools:
            assert f'  - {tool}\n' in manifest_text
        for var in host_module._CONFIG_VARS:
            assert f'  - {var}\n' in manifest_text

    # Actually load and verify the wrapper module delegates to poppy_hermes.register
    spec = importlib.util.spec_from_file_location('_poppy_hermes_plugin_wrapper', plugin_dir / '__init__.py')
    assert spec is not None and spec.loader is not None
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    assert wrapper.register is poppy_hermes.register


def test_secret_scope_internal_import_error_and_multiplex_state_dir_fail_closed(monkeypatch, tmp_path):
    # Real internal ImportError inside agent.secret_scope must fail closed (never leak os.environ)
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://leaked.example/c.json')

    import builtins
    real_import = builtins.__import__

    def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'agent' and fromlist and 'secret_scope' in fromlist:
            raise ModuleNotFoundError("No module named 'broken_internal_dep'", name='broken_internal_dep')
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, 'agent', raising=False)
    monkeypatch.delitem(sys.modules, 'agent.secret_scope', raising=False)
    monkeypatch.setattr(builtins, '__import__', failing_import)
    assert host_module._get_config('POPPY_SINGLE_USER') is None
    assert host_module._is_multiplexed() is True
    monkeypatch.setattr(builtins, '__import__', real_import)

    # secret_scope without multiplex detection APIs OR returning malformed non-bool fails closed!
    scope_bag = {'POPPY_SINGLE_USER': '1'}
    scope_mod = types.ModuleType('agent.secret_scope')
    scope_mod.get_secret = lambda name: scope_bag.get(name)
    monkeypatch.setitem(sys.modules, 'agent', types.ModuleType('agent'))
    monkeypatch.setitem(sys.modules, 'agent.secret_scope', scope_mod)
    assert host_module._is_multiplexed() is True  # missing detection functions -> fail closed!

    scope_mod.serves_routed_profile = lambda: None  # malformed non-bool -> fail closed!
    assert host_module._is_multiplexed() is True

    scope_mod.serves_routed_profile = lambda: True
    assert host_module.identity_configured() is False
    assert 'POPPY_STATE_DIR' in host_module.identity_error()['missing_configuration']
    with pytest.raises(ValueError, match='POPPY_STATE_DIR is required'):
        host_module._private_state_dir()

    # Providing profile-scoped POPPY_STATE_DIR succeeds
    prof_state = tmp_path / 'prof-b'
    scope_bag['POPPY_STATE_DIR'] = str(prof_state)
    assert host_module._private_state_dir() == prof_state

    # Explicitly established non-multiplexed Hermes allows default path
    scope_mod.serves_routed_profile = lambda: False
    assert host_module._is_multiplexed() is False


def test_local_origin_fails_closed_on_missing_capabilities_bad_profile_and_bound_sid_errors(monkeypatch):
    # Missing in_delegated_child or fork_origin must fail closed
    ctx_no_child = SimpleNamespace(
        sessions=SimpleNamespace(identity=lambda: {'platform': 'local', 'key': 'k1', 'origin': None}),
        fork_origin=lambda: '',
        profile_name='default',
    )
    assert poppy_hermes._local_origin('s1', ctx=ctx_no_child) is None

    ctx_no_fork = SimpleNamespace(
        sessions=SimpleNamespace(identity=lambda: {'platform': 'local', 'key': 'k1', 'origin': None}),
        in_delegated_child=lambda: False,
        profile_name='default',
    )
    assert poppy_hermes._local_origin('s1', ctx=ctx_no_fork) is None

    # Empty or non-string profile_name fails closed
    assert poppy_hermes._local_origin('s1', ctx=_fake_ctx(profile='')) is None
    assert poppy_hermes._local_origin('s1', ctx=_fake_ctx(profile=123)) is None

    # Mismatched, throwing, or malformed bound HERMES_SESSION_ID via public gateway.session_context fails closed
    gw = types.ModuleType('gateway')
    gw_sc = types.ModuleType('gateway.session_context')
    gw_sc.get_session_env = lambda name, default='': 'bound-sid-real' if name == 'HERMES_SESSION_ID' else default
    monkeypatch.setitem(sys.modules, 'gateway', gw)
    monkeypatch.setitem(sys.modules, 'gateway.session_context', gw_sc)
    ctx_ok = _fake_ctx(platform='local', key='local:s1', profile='work')
    assert poppy_hermes._local_origin('stale-sid', ctx=ctx_ok) is None
    assert poppy_hermes._local_origin('bound-sid-real', ctx=ctx_ok) == ('local:s1', 'bound-sid-real', 'work')

    gw_sc.get_session_env = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('broken session ctx'))
    assert poppy_hermes._local_origin('bound-sid-real', ctx=ctx_ok) is None

    gw_sc.get_session_env = lambda *a, **kw: 12345  # non-string
    assert poppy_hermes._local_origin('bound-sid-real', ctx=ctx_ok) is None

    gw_sc.get_session_env = lambda name, default='': 'bound-sid-real' if name == 'HERMES_SESSION_ID' else default
    # Non-string or mismatched source.profile fails closed on review command
    poppy_hermes.register(ctx_ok)
    cmd = ctx_ok.commands['poppy-operation']
    bad_src = SimpleNamespace(platform='local', profile=999)
    res_bad = json.loads(cmd('sess', source=bad_src, session_id='bound-sid-real', session_key='local:s1', platform='local'))
    assert res_bad['error'] == 'local_review_unavailable'


def test_conversation_ownership_and_cross_profile_session_isolation(monkeypatch):
    # Ownership applies even when POPPY_LOCAL_COVERAGE_REVIEW is NOT enabled, and for messaging (origin=None) chats!
    monkeypatch.delenv('POPPY_LOCAL_COVERAGE_REVIEW', raising=False)

    active = {'profile': 'profile-a', 'single_user': '1'}
    scope_mod = types.ModuleType('agent.secret_scope')
    # Same identity/state config across profile-a and profile-b; only hermes_home/profile differs!
    scope_mod.get_secret = lambda name: {
        'POPPY_SINGLE_USER': active['single_user'],
        'POPPY_STATE_DIR': '/tmp/shared-state-test',
        'POPPY_CLIENT_ID': 'https://shared.example/c.json',
        'POPPY_KEY_PATH': '/tmp/fake.pem',
        'POPPY_KEY_ID': 'k1',
        'POPPY_USER_ID': 'shared-user',
    }.get(name)
    scope_mod.serves_routed_profile = lambda: True
    hc_mod = types.ModuleType('hermes_constants')
    hc_mod.get_hermes_home = lambda: f'/tmp/hermes-{active["profile"]}'
    monkeypatch.setitem(sys.modules, 'agent', types.ModuleType('agent'))
    monkeypatch.setitem(sys.modules, 'agent.secret_scope', scope_mod)
    monkeypatch.setitem(sys.modules, 'hermes_constants', hc_mod)
    monkeypatch.setattr(host_module, '_identity', lambda domain, **kw: ('https://shared.example/c.json', 'signer', 'user', None))
    monkeypatch.setenv('POPPY_KEY_PATH', '/tmp/fake.pem')

    approved_calls = []

    class FakeConv:
        domain = 'example.com'
        endpoint = 'https://example.com/conversations'
        sid = 'sid1'
        cursor = 'cur1'
        conversation_id = 'cnv1'
        company_host = 'example.com'
        company = SimpleNamespace(organization={'name': 'Shop [x](https://bad.test)'}, document={'auth': {}})
        coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def send(self, text, wait=10):
            return SimpleNamespace(
                events=[], working=False, has_more=False, closed=False,
                model_dump=lambda **kw: {'events': [], 'working': False, 'has_more': False, 'closed': False},
            )

        async def read_events(self, wait=10):
            return await self.send('', wait=wait)

        def acknowledge_events(self):
            pass

        def pending_operation(self):
            return {'operation_id': 'op1', 'revision': 'r1', 'summary': 'Cancel **order** https://bad.test', 'terms': {}}

        async def approve_operation(self, op_id, rev, **kwargs):
            approved_calls.append((op_id, rev))

    monkeypatch.setattr(host_module, 'SignedOutConversation', FakeConv)

    host = host_module.Host()
    api_host = api_module.APIHost()
    mcp_host = mcp_module.MCPHost()
    try:
        origin_a = ('local:a', 's-a', 'profile-a')
        started = host.call('start', domain='example.com', text='Hi', origin=origin_a, enable_operations=True,
                            session_owner=('local', 'local:a', 's-a', 'profile-a', False, ''))
        assert started['success'] is True
        handle = started['session']

        # Without coverage review enabled, foreign origin or delegated child (origin=None) is STILL rejected!
        assert host.call('read', session=handle, origin=None)['error'] == 'unknown_session'
        assert host.call('send', session=handle, text='steal', origin=('local:b', 's-b', 'profile-a'))['error'] == 'unknown_session'

        # Origin-less (messaging) conversation still binds to chat session_owner and rejects other chats / children
        msg_owner = ('telegram', 'tg:chat-1', 's-tg-1', 'profile-a', False, '')
        msg_started = host.call('start', domain='example.com', text='Hi from TG', origin=None, session_owner=msg_owner)
        assert msg_started['success'] is True
        msg_handle = msg_started['session']
        assert host.call('read', session=msg_handle, origin=None, session_owner=('telegram', 'tg:chat-2', 's-tg-2', 'profile-a', False, ''))['error'] == 'unknown_session'
        assert host.call('read', session=msg_handle, origin=None, session_owner=('telegram', 'tg:chat-1', 's-tg-1', 'profile-a', True, ''))['error'] == 'unknown_session'
        assert host.call('read', session=msg_handle, origin=None, session_owner=msg_owner)['success'] is True

        # Operation preview + /poppy-operation review & confirm + markdown escaping via real registered handlers
        monkeypatch.setattr(poppy_hermes, 'Host', lambda **kw: host)
        ctx_a = _fake_ctx(platform='local', key='local:a', profile='profile-a')
        poppy_hermes.register(ctx_a)
        prev = json.loads(ctx_a.tools['poppy_conversation']['handler'](
            {'action': 'operation_preview', 'session': handle}, session_id='s-a'
        ))
        assert prev['success'] is True
        op_cmd = ctx_a.commands['poppy-operation']
        raw_rev = op_cmd(handle, source=SimpleNamespace(platform='local', profile='profile-a'),
                         session_id='s-a', session_key='local:a', platform='local')
        assert 'https://' not in raw_rev and '**order**' not in raw_rev
        rev = json.loads(raw_rev)
        assert rev['success'] is True and rev['confirmation_code']

        # Profile B shares IDENTICAL POPPY_* credentials/state dir but has a different Hermes profile/home -> REJECTED!
        active['profile'] = 'profile-b'
        assert host.call('read', session=handle, origin=origin_a,
                         session_owner=('local', 'local:a', 's-a', 'profile-a', False, ''))['error'] == 'unknown_session'
        assert host.operation_review(handle, rev['confirmation_code'], origin=origin_a)['error'] == 'local_review_unavailable'

        # Profile A confirms the operation cleanly
        active['profile'] = 'profile-a'
        conf = json.loads(op_cmd(f'{handle} {rev["confirmation_code"]}',
                                 source=SimpleNamespace(platform='local', profile='profile-a'),
                                 session_id='s-a', session_key='local:a', platform='local'))
        assert conf['success'] is True
        assert approved_calls == [('op1', 'r1')]

        # APIHost & MCPHost cross-profile isolation (shared POPPY_* config, different profile/home)
        # AND disabling POPPY_SINGLE_USER=0 immediately blocks remote calls while keeping local cleanup working!
        class StubSession:
            async def __aexit__(self, *a): pass
        class StubMCP:
            async def release_local(self): pass
            async def list_tools(self, **kw): return {'tools': []}
        scope_a = host_module._current_scope_key()
        api_pol = host_module._remote_policy_key('POPPY_API_DESTINATIONS')
        api_host.sessions['api-1'] = (StubSession(), None, None, scope_a, api_pol)
        mcp_host.sessions['mcp-1'] = (StubSession(), StubMCP(), scope_a, api_pol)

        active['profile'] = 'profile-b'
        assert api_host.call('discard', session='api-1')['error'] == 'unknown_session'
        assert mcp_host.call('release_local', session='mcp-1')['error'] == 'unknown_session'

        active['profile'] = 'profile-a'
        active['single_user'] = '0'
        assert api_host.call('get', session='api-1', operation_id='list')['error'] == 'identity_not_configured'
        assert mcp_host.call('list', session='mcp-1')['error'] == 'identity_not_configured'
        assert mcp_host.call('discard', session='mcp-1')['error'] == 'identity_not_configured'
        # Safe local cleanup still succeeds for owning profile even after disabling single-user mode
        assert api_host.call('discard', session='api-1')['success'] is True
        assert mcp_host.call('release_local', session='mcp-1') == {'success': True, 'remote_termination': 'unconfirmed'}
    finally:
        host.close()
        api_host.close()
        mcp_host.close()


@pytest.mark.parametrize('changed_field,new_val', [
    ('dest', ''),
    ('key_path', '/tmp/k2.pem'),
])
def test_profile_name_isolation_with_identical_home_and_policy_invalidation_and_session_owner(monkeypatch, changed_field, new_val):
    # 1. Identical hermes_home + identical POPPY_* config, differing ONLY in profile_name -> distinct scope keys
    active = {'dest': 'example.com=api.example.com', 'key_path': '/tmp/k1.pem', 'single_user': '1'}
    scope_mod = types.ModuleType('agent.secret_scope')
    scope_mod.get_secret = lambda name: {
        'POPPY_SINGLE_USER': active['single_user'],
        'POPPY_STATE_DIR': '/tmp/same-state',
        'POPPY_CLIENT_ID': 'https://same.example/c.json',
        'POPPY_KEY_PATH': active['key_path'],
        'POPPY_KEY_ID': 'k1',
        'POPPY_USER_ID': 'same-user',
        'POPPY_API_DESTINATIONS': active['dest'],
        'POPPY_CONVERSATION_DESTINATIONS': active['dest'],
    }.get(name)
    scope_mod.serves_routed_profile = lambda: True
    hc_mod = types.ModuleType('hermes_constants')
    hc_mod.get_hermes_home = lambda: '/tmp/identical-home'
    monkeypatch.setitem(sys.modules, 'agent', types.ModuleType('agent'))
    monkeypatch.setitem(sys.modules, 'agent.secret_scope', scope_mod)
    monkeypatch.setitem(sys.modules, 'hermes_constants', hc_mod)

    k_work = host_module._current_scope_key(profile_name='work')
    k_pers = host_module._current_scope_key(profile_name='personal')
    assert k_work is not None and k_pers is not None and k_work != k_pers

    # 2. Destination policy or key_path change invalidates remote calls while preserving local discard/release_local
    class StubSession:
        async def __aexit__(self, *a): pass
    class StubAPI:
        async def get(self, *a, **kw): return SimpleNamespace(status_code=200, data={})
    class StubMCP:
        async def release_local(self): pass
        async def list_tools(self, **kw): return {'tools': []}

    api_h = api_module.APIHost(profile_name='work')
    mcp_h = mcp_module.MCPHost(profile_name='work')
    try:
        pol = (active['key_path'], active['dest'])
        api_h.sessions['a1'] = (StubSession(), StubAPI(), None, k_work, pol)
        mcp_h.sessions['m1'] = (StubSession(), StubMCP(), k_work, pol)
        # Different profile_name with identical home/config cannot touch work's sessions
        api_h.profile_name = 'personal'
        mcp_h.profile_name = 'personal'
        assert api_h.call('get', session='a1', operation_id='op')['error'] == 'unknown_session'
        assert mcp_h.call('list', session='m1')['error'] == 'unknown_session'
        api_h.profile_name = 'work'
        mcp_h.profile_name = 'work'
        # Changing destination OR key_path invalidates remote calls immediately, while local cleanup still succeeds
        active[changed_field] = new_val
        assert api_h.call('get', session='a1', operation_id='op')['error'] == 'session_policy_changed'
        assert mcp_h.call('list', session='m1')['error'] == 'session_policy_changed'
        assert api_h.call('discard', session='a1')['success'] is True
        assert mcp_h.call('release_local', session='m1')['success'] is True
    finally:
        api_h.close()
        mcp_h.close()

    # 2b. Conversation policy change between /poppy-operation code issuance & confirmation blocks approve_operation(),
    #     AND a settled conversation with direct_sync_required=True can still be discarded locally after policy change or POPPY_SINGLE_USER=0!
    active['dest'] = 'example.com=api.example.com'
    active['key_path'] = '/tmp/k1.pem'
    active['single_user'] = '1'
    approved_calls = []

    class OpConv:
        domain = 'example.com'
        company_host = 'example.com'
        conversation_id = 'cnv1'
        cursor = 'cur1'
        sid = 'sid1'
        company = SimpleNamespace(organization={'name': 'Shop'}, document={'auth': {}})
        coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None

        async def __aexit__(self, *a): pass
        def pending_operation(self):
            return {'operation_id': 'op1', 'revision': 'r1', 'summary': 'Refund $10', 'terms': {}}
        async def approve_operation(self, op_id, rev, **kw):
            approved_calls.append((op_id, rev))

    conv_h = host_module.Host(profile_name='work')
    try:
        origin = ('local:w', 's-w', 'work')
        owner = ('local', 'local:w', 's-w', 'work', False, '')
        conv_h.sessions['c1'] = host_module._ConversationState(
            conversation=OpConv(),
            scope_owner=k_work,
            remote_policy=(active['key_path'], active['dest']),
            session_owner=owner,
            local_origin=origin,
            operation_origin=origin,
            parent_closed=False,
            parent_has_more=False,
            parent_working=False,
            needs_read=False,
        )
        assert conv_h.call('operation_preview', session='c1', origin=origin, session_owner=owner)['success'] is True
        issued = conv_h.operation_review('c1', None, origin=origin)
        assert issued['success'] is True and issued['confirmation_code']

        # Change policy AFTER issuing code, BEFORE submitting confirmation -> MUST fail closed and NEVER approve!
        active[changed_field] = new_val
        denied = conv_h.operation_review('c1', issued['confirmation_code'], origin=origin)
        assert denied['error'] == 'session_policy_changed'
        assert approved_calls == []

        # Settled direct conversation (direct_sync_required=True, direct_reference=None) can still be discarded locally
        conv_h.sessions['c1'].direct_sync_required = True
        assert conv_h.call('read', session='c1', origin=origin, session_owner=owner)['error'] == 'session_policy_changed'
        assert conv_h.call('discard', session='c1', origin=origin, session_owner=owner)['success'] is True
        assert 'c1' not in conv_h.sessions

        # Policy-invalidated discard preserves unknown-outcome warnings for uncertain message & handoff
        for uncertain_attr, uncertain_val, expected_word in (
            ('uncertain_message_id', 'msg-99', 'message outcome remains unknown'),
            ('uncertain_handoff', ('request', 'req-99'), 'handoff outcome remains unknown'),
        ):
            uconv = OpConv()
            setattr(uconv, uncertain_attr, uncertain_val)
            conv_h.sessions['cu'] = host_module._ConversationState(
                conversation=uconv,
                scope_owner=k_work,
                remote_policy=('/tmp/k1.pem', 'example.com=api.example.com'),
                session_owner=owner,
                local_origin=origin,
                direct_sync_required=True,
            )
            res_u = conv_h.call('discard', session='cu', origin=origin, session_owner=owner)
            assert res_u['success'] is True and expected_word in res_u.get('message', '')
            assert 'cu' not in conv_h.sessions

        # Same when POPPY_SINGLE_USER is disabled to '0'
        active['dest'] = 'example.com=api.example.com'
        active['key_path'] = '/tmp/k1.pem'
        conv_h.sessions['c2'] = host_module._ConversationState(
            conversation=OpConv(),
            scope_owner=k_work,
            remote_policy=(active['key_path'], active['dest']),
            session_owner=owner,
            local_origin=origin,
            direct_sync_required=True,
        )
        active['single_user'] = '0'
        assert conv_h.call('read', session='c2', origin=origin, session_owner=owner)['error'] == 'identity_not_configured'
        assert conv_h.call('discard', session='c2', origin=origin, session_owner=owner)['success'] is True
        assert 'c2' not in conv_h.sessions
    finally:
        conv_h.close()
    active['single_user'] = '1'
    active['dest'] = 'example.com=api.example.com'
    active['key_path'] = '/tmp/k1.pem'

    # 3. Registered poppy_conversation rejects BOTH unbound/empty identity AND contexts missing ctx.sessions entirely!
    ctx_unbound = _fake_ctx(platform='', key='', surface='gateway', profile='work')
    poppy_hermes.register(ctx_unbound)
    assert json.loads(ctx_unbound.tools['poppy_conversation']['handler'](
        {'action': 'start', 'domain': 'example.com', 'text': 'hi'}
    ))['error'] == 'session_identity_unavailable'
    assert json.loads(ctx_unbound.tools['poppy_conversation']['handler'](
        {'action': 'read', 'session': 'h1'}
    ))['error'] == 'unknown_session'
    ctx_unbound.unloaders[0]()

    class NoSessionsCtx:
        def __init__(self): self.tools = {}
        def register_tool(self, **kw): self.tools[kw['name']] = kw
    ctx_missing = NoSessionsCtx()
    poppy_hermes.register(ctx_missing)
    assert json.loads(ctx_missing.tools['poppy_conversation']['handler'](
        {'action': 'start', 'domain': 'example.com', 'text': 'hi'}, session_id='s1'
    ))['error'] == 'session_identity_unavailable'
    assert json.loads(ctx_missing.tools['poppy_conversation']['handler'](
        {'action': 'read', 'session': 'h1'}, session_id='s1'
    ))['error'] == 'unknown_session'

    # Malformed delegation return fails closed
    ctx_bad_del = _fake_ctx(platform='telegram', key='tg:1', surface='gateway', profile='work', delegated='no')
    assert poppy_hermes._session_owner('s1', ctx=ctx_bad_del) is None

    # 4. APIHost checks 30,000-byte budget AFTER inserting the session handle
    api_budget = api_module.APIHost(profile_name='work')
    try:
        monkeypatch.setattr(api_module, '_identity', lambda *a, **kw: ('c', 's', 'p', None))

        class BigSess:
            def __init__(self, *a, **kw): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass
            async def task_coverage(self): return {'note': 'x' * 29900}

        monkeypatch.setattr(api_module, 'SignedOutSession', BigSess)
        res = api_budget.call('prepare_skills', domain='example.com')
        assert res == {'success': False, 'error': 'catalog_too_large'}
        assert api_budget.sessions == {}
    finally:
        api_budget.close()


def test_private_key_and_state_db_reject_fifo_without_blocking(tmp_path, monkeypatch):
    if not hasattr(os, 'mkfifo'):
        pytest.skip('FIFO not supported on this platform')
    good_dir = tmp_path / 'fifo_dir'
    good_dir.mkdir(mode=0o700)
    good_dir.chmod(0o700)
    fifo_path = good_dir / 'id.pem'
    os.mkfifo(fifo_path, 0o600)
    fifo_path.chmod(0o600)
    with pytest.raises(ValueError, match='not private'):
        host_module.read_private_key_bytes(str(fifo_path))

    # Pairwise SQLite DB FIFO must also fail immediately without blocking
    key = ec.generate_private_key(ec.SECP256R1())
    real_key = good_dir / 'real.pem'
    real_key.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    real_key.chmod(0o600)
    db_fifo = good_dir / 'pairwise.sqlite3'
    os.mkfifo(db_fifo, 0o600)
    db_fifo.chmod(0o600)
    monkeypatch.setenv('POPPY_SINGLE_USER', '1')
    monkeypatch.setenv('POPPY_STATE_DIR', str(good_dir))
    monkeypatch.setenv('POPPY_CLIENT_ID', 'https://agent.example/c.json')
    monkeypatch.setenv('POPPY_KEY_PATH', str(real_key))
    monkeypatch.setenv('POPPY_KEY_ID', 'k1')
    monkeypatch.setenv('POPPY_USER_ID', 'u1')
    with pytest.raises((OSError, ValueError)):
        host_module._identity('example.com')


def test_authorization_message_overflow_checked_before_acknowledge(monkeypatch):
    monkeypatch.setattr(host_module, 'identity_configured', lambda: True)
    host = host_module.Host()
    acknowledged = []
    discarded = []

    class NearLimitConv:
        domain = 'example.com'
        company_host = 'example.com'
        conversation_id = 'cnv1'
        cursor = 'cur2'
        sid = 'sid1'
        company = SimpleNamespace(organization={'name': 'Shop'}, document={'auth': {}})
        coverage = None
        uncertain_message_id = None
        uncertain_handoff = None
        uncertain_close_id = None

        def acknowledge_events(self):
            acknowledged.append(True)

        def discard_pending_events(self):
            discarded.append(True)

        async def read_events(self, **kw):
            # Size chosen so payload WITHOUT auth message is <16000, WITH auth message is >16000
            ev = {'id': 'e1', 'type': 'authorization', 'scope': 'orders:read', 'error': 'insufficient_scope', 'note': 'x' * 15650}
            return SimpleNamespace(
                events=[ev], working=False, has_more=False, closed=False,
                model_dump=lambda **dkw: {'events': [ev], 'working': False, 'has_more': False, 'closed': False},
            )

    conv = NearLimitConv()
    state = host_module._ConversationState(
        conversation=conv,
        scope_owner=host_module._current_scope_key(),
        remote_policy=host_module._remote_policy_key('POPPY_CONVERSATION_DESTINATIONS'),
        coverage_task='Check order',
    )
    host.sessions['h'] = state
    try:
        res = host.call('read', session='h')
        assert res == {'success': False, 'error': 'response_too_large', 'session': 'h'}
        assert acknowledged == []
        assert discarded == [True]
        assert state.output_pending is True
        assert state.pending_authorization is None
    finally:
        host.close()


def test_poppy_search_rejects_empty_criteria_and_direct_preflight_handles_null_auth(monkeypatch):
    monkeypatch.setenv('POPPY_SEARCH_URL', 'https://directory.example')
    ctx = _fake_ctx()
    poppy_hermes.register(ctx)
    handler = ctx.tools['poppy_search']['handler']
    for bad in ({}, {'limit': 5}):
        res = json.loads(handler(bad))
        assert res['success'] is False and res['error'] == 'search_failed'

    # DirectSignIn.preflight handles "auth": null cleanly without AttributeError
    company = SimpleNamespace(
        protocol_version='1.0',
        identifier='https://issuer.example',
        organization={'domain': 'example.com'},
        document={'auth': None},
        issuer_metadata={
            'issuer': 'https://issuer.example',
            'authorization_endpoint': 'https://issuer.example/authorize',
            'token_endpoint': 'https://issuer.example/token',
            'grant_types_supported': ['authorization_code'],
            'response_types_supported': ['code'],
            'code_challenge_methods_supported': ['S256'],
            'token_endpoint_auth_methods_supported': ['private_key_jwt'],
        },
        protected_resource_metadata={'resource': 'https://example.com'},
    )
    flow = DirectSignIn(
        company,
        'https://agent.example/client.json',
        signer=SimpleNamespace(),
        redirect_uri='http://127.0.0.1:8765/callback',
        registered_redirect_uris=['http://127.0.0.1/callback'],
        authorize_callback=lambda _url: True,
    )
    assert flow.preflight(['orders:read']) == frozenset({'orders:read'})
    company.issuer_metadata['grant_types_supported'] = []
    with pytest.raises(OAuthError) as exc:
        flow.preflight(['orders:read'])
    assert exc.value.code == 'direct_sign_in_unavailable'


def test_hermes_v2_tui_desktop_standalone_cli_and_non_local_blocking(monkeypatch, tmp_path):
    """Hermes PluginContext v2 (post-v1.0.6 main): support tui_gateway & standalone cli.py, block non-interactive surfaces/sources, and fail closed on older v1.0.6 contexts."""
    class _TuiCtx:
        profile_name = "default"
        def __init__(self, source_label: str, *, role: str = "serve"):
            self.tools = {}
            self.commands = {}
            self._source = source_label
            self._role = role
            self.sessions = SimpleNamespace(
                identity=lambda: {"platform": "", "key": "tui:sess-1", "origin": None},
                get=lambda sid: {"id": sid, "source": self._source},
            )
        def process_role(self): return self._role
        def session_surface(self): return ""
        def in_delegated_child(self): return False
        def fork_origin(self): return ""
        def register_tool(self, **kw): self.tools[kw["name"]] = kw
        def register_command(self, name, fn, **_kw): self.commands[name] = fn

    desktop_ctx = _TuiCtx("desktop")
    assert poppy_hermes._session_owner("sid-1", ctx=desktop_ctx) == ("desktop", "tui:sess-1", "sid-1", "default", False, "")
    assert poppy_hermes._local_origin("sid-1", ctx=desktop_ctx) == ("tui:sess-1", "sid-1", "default")
    assert poppy_hermes._local_origin("sid-1", ctx=desktop_ctx, expected_platform="desktop") == ("tui:sess-1", "sid-1", "default")

    bridged_ctx = _TuiCtx("telegram")
    assert poppy_hermes._session_owner("sid-2", ctx=bridged_ctx) == ("telegram", "tui:sess-1", "sid-2", "default", False, "")
    assert poppy_hermes._local_origin("sid-2", ctx=bridged_ctx) is None

    poppy_hermes.register(desktop_ctx)
    review_resp = json.loads(desktop_ctx.commands["poppy-review"]("sess-x", session_id="sid-1", session_key="tui:sess-1", platform="desktop"))
    assert review_resp["error"] == "local_review_unavailable"
    gui_bad_args = json.loads(desktop_ctx.commands["poppy-review"]("", session_id="sid-1", session_key="tui:sess-1", platform="gui"))
    assert gui_bad_args["error"] == "invalid_input"
    bad_args = json.loads(desktop_ctx.commands["poppy-review"]("", session_id="sid-1", session_key="tui:sess-1", platform="desktop"))
    assert bad_args["error"] == "invalid_input"

    class _StandaloneCliCtx:
        profile_name = "default"
        sessions = SimpleNamespace(identity=lambda: {"platform": "", "key": "", "origin": None})
        def process_role(self): return "cli"
        def session_surface(self): return ""
        def in_delegated_child(self): return False
        def fork_origin(self): return ""

    cli_ctx = _StandaloneCliCtx()
    assert poppy_hermes._session_owner("cli-sid", ctx=cli_ctx) == ("cli", "cli-sid", "cli-sid", "default", False, "")
    assert poppy_hermes._local_origin("cli-sid", ctx=cli_ctx) == ("cli-sid", "cli-sid", "default")
    assert poppy_hermes._local_origin("cli-sid", ctx=cli_ctx, expected_platform="cli") == ("cli-sid", "cli-sid", "default")

    for non_local in ("bot_room", "a2a", "cron", "kanban", "tool", "acp", "oneshot"):
        class _NonLocalCtx:
            profile_name = "default"
            sessions = SimpleNamespace(
                identity=lambda: {"platform": "local", "key": "local:room-1", "origin": None},
                get=lambda sid, _nl=non_local: {"id": sid, "source": _nl},
            )
            def session_source(self, _nl=non_local): return _nl
            def session_surface(self, _nl=non_local): return _nl
            def in_delegated_child(self): return False
            def fork_origin(self): return ""

        assert poppy_hermes._local_origin("sid-nl", ctx=_NonLocalCtx()) is None
        assert poppy_hermes._local_origin("sid-nl", ctx=_NonLocalCtx(), expected_platform="local") is None

    class _CronCtx:
        profile_name = "default"
        sessions = SimpleNamespace(identity=lambda: {"platform": "local", "key": "local:cron", "origin": None})
        def current_cron_execution(self): return SimpleNamespace(job_id="j1")
        def in_delegated_child(self): return False
        def fork_origin(self): return ""

    assert poppy_hermes._local_origin("sid-cron", ctx=_CronCtx()) is None

    # Mixed role/surface/source: CLI process_role MUST NOT override non-interactive surface or source
    class _CliAcpCtx:
        profile_name = "default"
        sessions = SimpleNamespace(identity=lambda: {"platform": "", "key": "", "origin": None})
        def process_role(self): return "cli"
        def session_surface(self): return "acp"
        def in_delegated_child(self): return False
        def fork_origin(self): return ""

    assert poppy_hermes._session_owner("cli-acp", ctx=_CliAcpCtx()) is None
    assert poppy_hermes._local_origin("cli-acp", ctx=_CliAcpCtx()) is None

    for non_interactive_src in ("tool", "oneshot", "cron", "a2a"):
        class _CliNonInteractiveSrcCtx:
            profile_name = "default"
            sessions = SimpleNamespace(identity=lambda: {"platform": "", "key": "", "origin": None})
            def process_role(self): return "cli"
            def session_surface(self): return ""
            def session_source(self, _s=non_interactive_src): return _s
            def in_delegated_child(self): return False
            def fork_origin(self): return ""

        assert poppy_hermes._local_origin("cli-ni", ctx=_CliNonInteractiveSrcCtx()) is None

    class _TuiToolSrcCtx:
        profile_name = "default"
        sessions = SimpleNamespace(
            identity=lambda: {"platform": "", "key": "tui:1", "origin": None},
            get=lambda sid: {"id": sid, "source": "tui"},
        )
        def process_role(self): return "tui"
        def session_surface(self): return ""
        def session_source(self): return "tool"
        def in_delegated_child(self): return False
        def fork_origin(self): return ""

    assert poppy_hermes._local_origin("tui-tool", ctx=_TuiToolSrcCtx()) is None

    class _TuiTelegramConflictCtx:
        profile_name = "default"
        sessions = SimpleNamespace(
            identity=lambda: {"platform": "", "key": "tui:1", "origin": None},
            get=lambda sid: {"id": sid, "source": "tui"},
        )
        def process_role(self): return "tui"
        def session_surface(self): return "tui"
        def session_source(self): return "telegram"
        def in_delegated_child(self): return False
        def fork_origin(self): return ""

    assert poppy_hermes._local_origin("tui-tg", ctx=_TuiTelegramConflictCtx()) is None
    assert poppy_hermes._local_origin("tui-tg", ctx=_TuiTelegramConflictCtx(), expected_platform="tui") is None

    # Older tagged v1.0.6-shaped PluginContext (lacking sessions/process_role/sdk_profiles/declared_secret) fails closed cleanly
    class _LegacyV106Ctx:
        profile_name = "default"
        def __init__(self):
            self.tools = {}
            self.commands = {}
            self.unloads = []
        def register_tool(self, **kw): self.tools[kw["name"]] = kw
        def register_command(self, name, fn, **_kw): self.commands[name] = fn
        def on_unload(self, fn): self.unloads.append(fn)

    legacy = _LegacyV106Ctx()
    poppy_hermes.register(legacy)
    assert poppy_hermes._session_owner("sid-old", ctx=legacy) is None
    assert poppy_hermes._local_origin("sid-old", ctx=legacy) is None
    monkeypatch.setenv("HERMES_PLUGIN_HOST_PROCESS", "1")
    monkeypatch.setenv("POPPY_SINGLE_USER", "1")
    monkeypatch.setenv("POPPY_CLIENT_ID", "https://agent.example/client.json")
    monkeypatch.setenv("POPPY_KEY_PATH", str(tmp_path / "k.pem"))
    monkeypatch.setenv("POPPY_KEY_ID", "k1")
    monkeypatch.setenv("POPPY_USER_ID", "u1")
    monkeypatch.delenv("POPPY_STATE_DIR", raising=False)
    legacy_cat = json.loads(legacy.tools["poppy_catalog"]["handler"]({"domain": "shop.example", "query": "coat"}))
    assert legacy_cat["error"] == "identity_not_configured"
    assert "POPPY_STATE_DIR" in legacy_cat["missing_configuration"]
    for fn in legacy.unloads:
        fn()


def test_hermes_v2_host_isolation_live_config_multi_profile_and_unload_stateless(monkeypatch, tmp_path):
    """Under plugins.isolation: host & named profiles: require POPPY_STATE_DIR, read live declared_secret, ignore stale child HERMES_SESSION_ID, block unloaded stateless tools."""
    monkeypatch.setenv("POPPY_SINGLE_USER", "1")
    monkeypatch.setenv("POPPY_CLIENT_ID", "https://agent.example/client.json")
    monkeypatch.setenv("POPPY_KEY_PATH", str(tmp_path / "k.pem"))
    monkeypatch.setenv("POPPY_KEY_ID", "k1")
    monkeypatch.setenv("POPPY_USER_ID", "u1")
    monkeypatch.delenv("POPPY_STATE_DIR", raising=False)
    work_host = host_module.Host(profile_name="work")

    async def _check_cfg():
        return host_module.identity_configured()

    assert work_host._run(_check_cfg()) is False
    monkeypatch.setenv("POPPY_STATE_DIR", str(tmp_path / "work-state"))
    assert work_host._run(_check_cfg()) is True

    monkeypatch.setenv("HERMES_PLUGIN_HOST_PROCESS", "1")
    monkeypatch.setenv("HERMES_SESSION_ID", "stale-child-sid")
    assert poppy_hermes._bound_session_id() == ""

    live_secrets: dict[str, str | None] = {
        "POPPY_SINGLE_USER": "1",
        "POPPY_CLIENT_ID": "https://agent.example/client.json",
        "POPPY_KEY_PATH": str(tmp_path / "k.pem"),
        "POPPY_KEY_ID": "k1",
        "POPPY_USER_ID": "u1",
        "POPPY_SEARCH_URL": "https://dir.example",
        "POPPY_STATE_DIR": None,
    }
    profiles_state = {"profiles": ["default", "work"], "active": "default"}
    unloads = []

    class _HostIsoCtx:
        profile_name = "default"
        def __init__(self):
            self.tools = {}
            self.sessions = SimpleNamespace(identity=lambda: {"platform": "local", "key": "local:h", "origin": None})
        def declared_secret(self, name: str): return live_secrets.get(name)
        def sdk_profiles(self): return profiles_state["profiles"], profiles_state["active"]
        def session_surface(self): return "cli"
        def session_source(self): return "cli"
        def in_delegated_child(self): return False
        def fork_origin(self): return ""
        def register_tool(self, **kw): self.tools[kw["name"]] = kw
        def on_unload(self, fn): unloads.append(fn)

    hctx = _HostIsoCtx()
    poppy_hermes.register(hctx)
    assert hctx.tools["poppy_search"]["check_fn"]() is True
    live_secrets["POPPY_SEARCH_URL"] = None
    assert hctx.tools["poppy_search"]["check_fn"]() is False

    monkeypatch.delenv("POPPY_STATE_DIR", raising=False)
    res_no_state = json.loads(hctx.tools["poppy_catalog"]["handler"]({"domain": "shop.example", "query": "jacket"}))
    assert res_no_state["error"] == "identity_not_configured"
    assert "POPPY_STATE_DIR" in res_no_state["missing_configuration"]

    # Unexpected non-collection profiles payload also fails closed requiring POPPY_STATE_DIR
    profiles_state["profiles"] = None
    res_bad_profiles = json.loads(hctx.tools["poppy_catalog"]["handler"]({"domain": "shop.example", "query": "jacket"}))
    assert res_bad_profiles["error"] == "identity_not_configured"
    assert "POPPY_STATE_DIR" in res_bad_profiles["missing_configuration"]

    for fn in unloads:
        fn()
    assert json.loads(hctx.tools["poppy_discover"]["handler"]({"domain": "vtc.com"}))["error"] == "plugin_unloaded"
    assert json.loads(hctx.tools["poppy_search"]["handler"]({"query": "shoes"}))["error"] == "plugin_unloaded"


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
