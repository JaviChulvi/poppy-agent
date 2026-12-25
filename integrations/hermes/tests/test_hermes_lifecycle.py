import asyncio

import pytest


def test_hermes_hosts_close_cleanly_and_idempotently():
    import warnings

    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    for cls in (host_module.Host, api_module.APIHost, mcp_module.MCPHost):
        host = cls()
        assert host.loop.is_running()
        assert host.thread.is_alive()
        host.close()
        assert host.loop.is_closed()
        assert not host.thread.is_alive()
        host.close()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            async def noop():
                return None
            with pytest.raises(RuntimeError):
                host._run(noop())
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_hermes_hosts_close_unblocks_concurrent_callers():
    import concurrent.futures
    import threading

    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    for cls in (host_module.Host, api_module.APIHost, mcp_module.MCPHost):
        host = cls()
        started = threading.Event()
        events: list[str] = []
        errors: list[BaseException] = []

        async def sleeper(started=started, events=events):
            try:
                started.set()
                await asyncio.sleep(10)
            finally:
                events.append('cleanup_started')
                await asyncio.sleep(0.01)
                events.append('cleanup_done')

        def caller(host=host, errors=errors, sleeper=sleeper):
            try:
                host._run(sleeper())
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=caller)
        worker.start()
        assert started.wait(timeout=2.0)
        host.close(timeout=2.0)
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert host.loop.is_closed()
        assert not host.thread.is_alive()
        assert events == ['cleanup_started', 'cleanup_done']
        assert len(errors) == 1
        assert isinstance(errors[0], concurrent.futures.CancelledError)


def test_hermes_hosts_close_handles_same_thread_delayed_and_idle_sessions():
    import threading

    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module

    import poppy_agent

    # Same-thread close scheduled on the host's own loop closes the loop cleanly.
    same_thread = host_module.Host()
    same_thread.loop.call_soon_threadsafe(same_thread.close)
    same_thread.thread.join(timeout=2.0)
    assert not same_thread.thread.is_alive()
    assert same_thread.loop.is_closed()

    # Delayed shutdown past close(timeout) still closes the loop once unblocked.
    delayed = api_module.APIHost()
    blocked = threading.Event()
    release = threading.Event()
    def hold_loop():
        blocked.set()
        release.wait(timeout=2.0)
    delayed.loop.call_soon_threadsafe(hold_loop)
    assert blocked.wait(timeout=2.0)
    delayed.close(timeout=0.05)
    release.set()
    delayed.thread.join(timeout=2.0)
    assert not delayed.thread.is_alive()
    assert delayed.loop.is_closed()

    # Idle SDK sessions and HTTP clients are closed and registries cleared on shutdown.
    api_host = api_module.APIHost()
    async def make_client():
        return poppy_agent._safe_client()
    http_client = api_host._run(make_client())
    class FakeSession:
        def __init__(self, http):
            self.http = http
        async def __aexit__(self, *args):
            await self.http.aclose()
    api_host.sessions['s1'] = (FakeSession(http_client), None, None, host_module._current_scope_key(), host_module._remote_policy_key('POPPY_API_DESTINATIONS'))
    api_host.close(timeout=2.0)
    assert api_host.sessions == {}
    assert http_client.is_closed

    conv_host = host_module.Host()
    conv_http = conv_host._run(make_client())
    conv_host.sessions['c1'] = FakeSession(conv_http)
    conv_host.close(timeout=2.0)
    assert conv_host.sessions == {}
    assert conv_http.is_closed

    mcp_host = mcp_module.MCPHost()
    mcp_http = mcp_host._run(make_client())
    mcp_actions = []
    class FakeMCPClient:
        async def release_local(self):
            mcp_actions.append('release_local')
        async def close(self):
            mcp_actions.append('remote_close')
    mcp_host.sessions['m1'] = (FakeSession(mcp_http), FakeMCPClient(), host_module._current_scope_key(), host_module._remote_policy_key('POPPY_API_DESTINATIONS'))
    mcp_host.close(timeout=2.0)
    assert mcp_host.sessions == {}
    assert mcp_http.is_closed
    assert mcp_actions == ['release_local']


def test_hermes_same_thread_shutdown_timeout_unblocks_caller_and_prepare_cancellation_closes_http(monkeypatch, caplog):
    import concurrent.futures
    import gc
    import logging
    import threading

    import poppy_hermes.api as api_module
    import poppy_hermes.host as host_module
    import poppy_hermes.mcp as mcp_module
    from cryptography.hazmat.primitives.asymmetric import ec

    from poppy_agent import DiscoveryResult
    from poppy_agent.conversation import Signer
    from poppy_agent.session import SignedOutSession

    caplog.set_level(logging.ERROR)

    # Same-thread shutdown whose drain deadline expires must still unblock pending callers cleanly.
    host = host_module.Host()
    started = threading.Event()
    errors = []

    async def slow_cleanup():
        try:
            started.set()
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(0.2)

    def caller():
        try:
            host._run(slow_cleanup())
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=caller)
    worker.start()
    assert started.wait(timeout=2.0)
    host.loop.call_soon_threadsafe(lambda: host.close(timeout=0.02))
    host.thread.join(timeout=2.0)
    worker.join(timeout=2.0)
    gc.collect()
    assert not host.thread.is_alive()
    assert host.loop.is_closed()
    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], concurrent.futures.CancelledError)
    assert not [r for r in caplog.records if r.name in ('asyncio', 'concurrent.futures') and r.levelno >= logging.ERROR]

    # Cancellation during APIHost / MCPHost prepare closes the entered SignedOutSession HTTP client.
    company = DiscoveryResult(
        'example.com', 'https://example.com/.well-known/poppy.json', '1.0',
        {'name': 'Example', 'domain': 'example.com'}, {},
        {'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
         'apis': [{'type': 'mcp', 'url': 'https://example.com/mcp'}]},
        identifier='https://example.com',
    )
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'kid')

    async def fake_discover(domain):
        return company

    async def fake_pairwise(issuer):
        return 'user-1'

    monkeypatch.setattr('poppy_agent.session.discover_async', fake_discover)
    for mod in (api_module, mcp_module):
        monkeypatch.setattr(mod, 'identity_configured', lambda: True)
        monkeypatch.setattr(mod, '_identity', lambda domain, **kw: ('https://agent.example/client.json', signer, fake_pairwise, None))

    for host_cls, call_kwargs in (
        (api_module.APIHost, {'action': 'prepare_skills', 'domain': 'example.com'}),
        (mcp_module.MCPHost, {'action': 'prepare', 'domain': 'example.com', 'task': 'Check status'}),
    ):
        prep_host = host_cls()
        entered = threading.Event()
        clients = []
        prep_errors = []

        async def suspended_coverage(self, clients=clients, entered=entered):
            clients.append(self.http)
            entered.set()
            await asyncio.sleep(10)

        monkeypatch.setattr(SignedOutSession, 'task_coverage', suspended_coverage)

        def run_prepare(prep_host=prep_host, call_kwargs=call_kwargs, prep_errors=prep_errors):
            try:
                prep_host.call(**call_kwargs)
            except BaseException as exc:
                prep_errors.append(exc)

        prep_worker = threading.Thread(target=run_prepare)
        prep_worker.start()
        assert entered.wait(timeout=2.0)
        prep_host.close(timeout=2.0)
        prep_worker.join(timeout=2.0)
        assert not prep_worker.is_alive()
        assert prep_host.loop.is_closed()
        assert prep_host.sessions == {}
        assert len(clients) == 1
        assert clients[0].is_closed
        assert len(prep_errors) == 1
        assert isinstance(prep_errors[0], concurrent.futures.CancelledError)

