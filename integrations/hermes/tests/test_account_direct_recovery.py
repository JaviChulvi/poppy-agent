import pytest
from test_account_direct import env
from poppy_hermes.continuation import DirectConsoleError


@pytest.mark.parametrize('operation', ['read', 'close'])
def test_child_recovery_after_parent_closed(env, operation):
    env.open_state()
    env.receipt.data['closed_observed'] = True
    env.invoke(operation)
    assert len(env.changes['calls']) == 1


@pytest.mark.parametrize('operation', ['open', 'send'])
def test_parent_closed_blocks_child_writes(env, operation):
    env.open_state()
    env.receipt.data['closed_observed'] = True
    with pytest.raises(DirectConsoleError, match='parent conversation is closed'):
        env.invoke(operation)
    assert not env.changes['calls']


@pytest.mark.parametrize('operation', ['read', 'close'])
def test_child_challenge_allows_recovery_with_original_grant(env, operation):
    env.open_state()
    env.receipt.data['direct']['authorization_pending'] = True
    env.invoke(operation)
    assert env.receipt.data['direct']['authorization_pending'] is True
    assert len(env.changes['calls']) == 1


def test_child_challenge_blocks_send_and_preserves_new_challenge(env):
    env.open_state()
    env.changes['page'].events = [{'type': 'authorization'}]
    env.invoke('read')
    assert env.receipt.data['direct']['authorization_pending'] is True
    with pytest.raises(DirectConsoleError, match='new scope consent is not supported'):
        env.invoke('send')
    assert len(env.changes['calls']) == 1
