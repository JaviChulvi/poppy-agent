import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from poppy_hermes import account_direct, auth, continuation


@pytest.mark.parametrize('condition', ['closed', 'expired'])
@pytest.mark.parametrize('retry', [True, False])
def test_route_only_allows_existing_opening_after_parent_closed_or_expired(monkeypatch, tmp_path, condition, retry):
    data = {'checkpoint': {'account_key': 'grant'}, 'follow_up_ready': condition != 'closed'}
    if condition == 'closed':
        data['closed_observed'] = True
    if retry:
        data['direct'] = {'status': 'opening', 'intent': {'operation': 'open', 'id': 'original'}}
    receipt = SimpleNamespace(data=data, expired=condition == 'expired')
    @contextmanager
    def claim(*args):
        yield receipt
    calls = []
    async def run(domain, operation, claimed, root, path, lock_fd):
        # A fresh expired opening reaches the console, which performs the TTL guard.
        if claimed.expired and not retry:
            raise continuation.DirectConsoleError('expired')
        calls.append((operation, claimed))
    monkeypatch.setattr(continuation, 'claim', claim)
    monkeypatch.setattr(account_direct, 'run_account_direct', run)
    async def invoke():
        await auth._continue_locked(tmp_path, tmp_path / 'grant', 'example.com', 'ref', False, 1, direct='open')
    if retry:
        asyncio.run(invoke())
        assert calls == [('open', receipt)]
    else:
        with pytest.raises(continuation.DirectConsoleError):
            asyncio.run(invoke())
        assert not calls
