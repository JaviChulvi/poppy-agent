"""Opt-in test with Hermes source on PYTHONPATH and poppy-hermes installed.

Only the model and company network transport are scripted; Hermes discovery,
registry, agent loop, search HTTP client and Poppy conversation client are real.
"""
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

if importlib.util.find_spec("run_agent") is None:
    pytest.skip("Hermes source is not on PYTHONPATH", allow_module_level=True)


def response(name=None, args=None, content=None):
    calls = None if name is None else [SimpleNamespace(id='call_' + name, type='function',
        function=SimpleNamespace(name=name, arguments=json.dumps(args)))]
    return SimpleNamespace(id='response', model='test/model', usage=None, choices=[SimpleNamespace(
        index=0, finish_reason='tool_calls' if calls else 'stop',
        message=SimpleNamespace(content=content, tool_calls=calls))])


@pytest.fixture
def index():
    requests = []
    class Index(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = json.dumps({'results': [{'domain': 'example.com', 'name': 'Example'}]}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Index)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_real_hermes_turn_searches_and_converses(tmp_path, monkeypatch, index):
    server, requests = index
    home = tmp_path / 'hermes'
    home.mkdir()
    (home / 'config.yaml').write_text('plugins:\n  enabled: [poppy]\n')
    empty = tmp_path / 'empty'
    empty.mkdir()
    key = ec.generate_private_key(ec.SECP256R1())
    key_path = tmp_path / 'key.pem'
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    for k, v in {'HERMES_HOME': str(home), 'HERMES_BUNDLED_PLUGINS': str(empty),
        'POPPY_SEARCH_URL': f'http://127.0.0.1:{server.server_port}', 'POPPY_SINGLE_USER': '1',
        'POPPY_CLIENT_ID': 'https://agent.example/agent.json', 'POPPY_KEY_PATH': str(key_path),
        'POPPY_KEY_ID': 'key', 'POPPY_USER_ID': 'test-user', 'POPPY_STATE_DIR': str(tmp_path / 'state')}.items():
        monkeypatch.setenv(k, v)
    import poppy_agent
    from hermes_cli import plugins
    from run_agent import AIAgent
    from tools.registry import registry

    company_calls = []
    async def company(request):
        company_calls.append((request.method, str(request.url)))
        if request.url.path == '/.well-known/poppy.json':
            return httpx.Response(200, json={'protocol_version': '1.0', 'organization': {'name': 'Example', 'domain': 'example.com'},
                'agent': {'protocols': [{'type': 'poppy', 'endpoint': 'https://example.com/conversations'}]}})
        if request.url.path == '/.well-known/oauth-protected-resource':
            return httpx.Response(404)
        assert request.method == 'POST' and request.url.path == '/conversations'
        assert json.loads(request.content)['message']['text'] == 'Hello company'
        assert 'poppy-session' in request.headers
        return httpx.Response(201, json={'conversation_id': 'cnv', 'cursor': '1', 'events': [
            {'id': 'event-1', 'type': 'message', 'created_at': '2026-01-01T00:00:00Z', 'message': {'id': 'msg-1', 'role': 'company', 'author': {'type': 'agent'}, 'text': 'Hello from Example'}}],
            'has_more': False, 'working': False, 'closed': False, 'handoff': 'none', 'responder': 'agent'})
    async def resolve(_host):
        return ['93.184.216.34']
    monkeypatch.setattr(poppy_agent, '_resolve_addresses', resolve)
    monkeypatch.setattr(poppy_agent, '_safe_client', lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(company)))
    monkeypatch.setattr('agent.title_generator.maybe_auto_title', lambda *a, **k: None)
    monkeypatch.setattr('agent.title_generator.start_title_upgrade', lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    plugins._reset_plugin_managers_for_tests()
    try:
        plugins.discover_plugins()
        manager = plugins.get_plugin_manager()
        assert registry.get_entry('poppy_search', scope=manager.scope_key)
        assert registry.get_entry('poppy_conversation', scope=manager.scope_key)
        with patch('agent.process_bootstrap.OpenAI'), patch('agent.model_metadata.fetch_model_metadata', return_value={}):
            agent = AIAgent(api_key='fake', base_url='http://127.0.0.1:9/v1', model='test/model', quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=['poppy'])
        agent._cached_system_prompt = 'You are helpful.'
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False
        steps = []
        def scripted(**kwargs):
            messages = kwargs['messages']
            if not steps:
                steps.append('search')
                return response('poppy_search', {'query': 'example company'})
            if len(steps) == 1:
                payload = json.loads(messages[-1]['content'])
                assert payload['success'] and payload['results'][0]['domain'] == 'example.com'
                steps.append('discovery')
                return response('poppy_discover', {'domain': payload['results'][0]['domain']})
            if len(steps) == 2:
                payload = json.loads(messages[-1]['content'])
                assert payload['success'] and payload['domain'] == 'example.com'
                steps.append('conversation')
                return response('poppy_conversation', {'action': 'start', 'domain': payload['domain'], 'text': 'Hello company'})
            payload = json.loads(messages[-1]['content'])
            assert payload['success'] and 'Hello from Example' in json.dumps(payload)
            steps.append('answer')
            return response(content='Example replied: Hello from Example')
        agent.client = MagicMock()
        agent.client.chat.completions.create.side_effect = scripted
        result = agent.run_conversation('Find an example company and say hello.')
        assert result['final_response'] == 'Example replied: Hello from Example'
        assert steps == ['search', 'discovery', 'conversation', 'answer']
        assert requests and requests[0].startswith('/search?')
        assert ('POST', 'https://example.com/conversations?wait=10') in company_calls
    finally:
        import poppy_hermes.host as host
        if host._host:
            import asyncio
            async def close_sessions():
                for conversation in host._host.sessions.values():
                    await conversation.__aexit__(None, None, None)
            asyncio.run_coroutine_threadsafe(close_sessions(), host._host.loop).result(timeout=5)
            host._host.loop.call_soon_threadsafe(host._host.loop.stop)
            host._host.thread.join()
            host._host = None
        plugins._reset_plugin_managers_for_tests()
