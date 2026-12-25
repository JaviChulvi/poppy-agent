import asyncio
from types import SimpleNamespace

import pytest

from poppy_agent.catalog import _check_ask_coverage as check_ask_coverage
from poppy_agent.conversation import ProtocolError


class Session:
    def __init__(self, document, result):
        self.sid = 'session-1'
        self._coverage_sid = None
        self.company = SimpleNamespace(document=document)
        self.result = result
        self.calls = 0

    async def task_coverage(self):
        self.calls += 1
        self._coverage_sid = self.sid
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.mark.parametrize('document,result', [({}, None), ({'tasks': {'endpoint': 'https://example.com/tasks'}}, {}), ({'tasks': {'endpoint': 'https://example.com/tasks'}}, {'excluded_tasks': []})])
def test_coverage_allows_no_exclusions(document, result):
    session = Session(document, result)
    assert asyncio.run(check_ask_coverage(session)) == 'session-1'
    assert session.calls == 1


@pytest.mark.parametrize('document,result', [
    ({'tasks': {'endpoint': 'https://example.com/tasks'}}, None),
    ({'tasks': {'endpoint': 'https://example.com/tasks'}}, {'excluded_tasks': [{'task': 'Buy only under conditions'}]}),
    ({'tasks': {'endpoint': 'https://example.com/tasks'}}, {'excluded_tasks': None}),
    ({'tasks': {'endpoint': 'https://example.com/tasks'}}, []),
    ({'excluded_tasks': {'url': 'https://example.com/tasks'}}, None),
])
def test_coverage_rejects_exclusions_and_indeterminate(document, result):
    with pytest.raises(ProtocolError):
        asyncio.run(check_ask_coverage(Session(document, result)))


def test_coverage_failure_propagates():
    with pytest.raises(ProtocolError, match='unavailable'):
        asyncio.run(check_ask_coverage(Session({'tasks': {}}, ProtocolError('unavailable'))))


def test_session_replacement_is_rejected():
    session = Session({'tasks': {}}, {})
    async def replace():
        session.sid = 'session-2'
        session._coverage_sid = session.sid
        return {}
    session.task_coverage = replace
    with pytest.raises(ProtocolError, match='Session changed'):
        asyncio.run(check_ask_coverage(session))


@pytest.mark.parametrize('version,excluded', [('1.0', []), ('1.0', [{'task': 'Search when restricted'}]), ('0.4', [])])
def test_real_session_fetches_coverage_with_same_sid(monkeypatch, version, excluded):
    import base64
    import json

    import httpx
    from cryptography.hazmat.primitives.asymmetric import ec

    import poppy_agent.session as module
    from poppy_agent.conversation import Signer
    from poppy_agent.session import SignedOutSession

    company = SimpleNamespace(protocol_version=version, organization={'domain': 'example.com'},
                              source_url='https://example.com/.well-known/poppy.json',
                              identifier='https://example.com',
                              document={'tasks': {'endpoint': 'https://example.com/tasks'}})
    async def discover(_): return company
    async def safe(_): pass
    seen = []
    def handle(request):
        seen.append(request)
        return httpx.Response(200, json={'excluded_tasks': excluded})
    monkeypatch.setattr(module, 'discover_async', discover)
    monkeypatch.setattr(module, '_assert_safe_url', safe)
    monkeypatch.setattr(module, '_rate_limited', lambda *args: 0)
    monkeypatch.setattr(module, '_safe_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    signer = Signer(ec.generate_private_key(ec.SECP256R1()), 'key')

    async def run():
        async with SignedOutSession('example.com', client_id='https://agent.example/client', pairwise_user_id='user',
                                    signer=signer, allow_legacy_openapi=True) as session:
            if excluded:
                with pytest.raises(ProtocolError, match='review'):
                    await check_ask_coverage(session)
            else:
                assert await check_ask_coverage(session) == session.sid
            assert len(seen) == 1 and 'authorization' not in seen[0].headers
            jwt = seen[0].headers['poppy-session'].split('.')[1]
            claims = json.loads(base64.urlsafe_b64decode(jwt + '=' * (-len(jwt) % 4)))
            assert claims['sid'] == session.sid

    asyncio.run(run())
