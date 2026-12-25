"""Shared pytest fixtures for poppy-hermes tests."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest


def _write_private_key(tmp_path, content, name="key.pem"):
    key_dir = tmp_path / "private_keys"
    key_dir.mkdir(mode=0o700, exist_ok=True)
    key_dir.chmod(0o700)
    key_path = key_dir / name
    key_path.write_bytes(content if isinstance(content, bytes) else content.encode())
    key_path.chmod(0o600)
    return key_path


def _wrap_state(conversation, **overrides):
    from poppy_hermes.host import (
        _ConversationState,
        _current_scope_key,
        _remote_policy_key,
    )
    fields = {f.name: getattr(conversation, f.name) for f in dataclasses.fields(_ConversationState)
              if f.name != "conversation" and hasattr(conversation, f.name)}
    fields.setdefault("scope_owner", _current_scope_key())
    fields.setdefault("remote_policy", _remote_policy_key("POPPY_CONVERSATION_DESTINATIONS"))
    fields.update(overrides)
    return _ConversationState(conversation=conversation, **fields)


def _session_ctx(*, platform="local", key="local:test", profile="default"):
    class Context:
        profile_name = profile
        def __init__(self):
            self.tools = {}
            self.sessions = SimpleNamespace(identity=lambda: {"platform": platform, "key": key, "origin": None})
        def session_surface(self): return "gateway"
        def in_delegated_child(self): return False
        def fork_origin(self): return ""
        def register_tool(self, **kwargs): self.tools[kwargs["name"]] = kwargs
    return Context()


@pytest.fixture
def write_private_key():
    return _write_private_key


@pytest.fixture
def wrap_state():
    return _wrap_state


@pytest.fixture
def session_ctx():
    return _session_ctx


@pytest.fixture(autouse=True)
def _cleanup_loop_hosts(monkeypatch):
    """Close every _LoopHost created during a test so background threads and FDs never leak."""
    from poppy_hermes import api as api_module
    from poppy_hermes import host as host_module
    from poppy_hermes import mcp as mcp_module

    created: list[host_module._LoopHost] = []
    orig_init = host_module._LoopHost.__init__

    def _tracking_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(host_module._LoopHost, "__init__", _tracking_init)
    yield
    failures: list[str] = []
    for instance in reversed(created):
        try:
            closed = instance.close()
            if closed is False:
                failures.append(f"{type(instance).__name__}.close() timed out")
        except Exception as exc:
            failures.append(f"{type(instance).__name__}.close() raised {exc!r}")
    for mod in (host_module, api_module, mcp_module):
        close_fn = getattr(mod, "close_host", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                failures.append(f"{mod.__name__}.close_host() raised {exc!r}")
    assert not failures, "LoopHost cleanup failures: " + "; ".join(failures)
