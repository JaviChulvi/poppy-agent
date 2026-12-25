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
