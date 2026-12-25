"""Shared pytest fixtures for poppy-hermes tests."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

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
    fields = {
        f.name: getattr(conversation, f.name)
        for f in dataclasses.fields(_ConversationState)
        if f.name != "conversation" and hasattr(conversation, f.name)
    }
    fields.setdefault("scope_owner", _current_scope_key())
    fields.setdefault("remote_policy", _remote_policy_key("POPPY_CONVERSATION_DESTINATIONS"))
    fields.update(overrides)
    return _ConversationState(conversation=conversation, **fields)


def _session_ctx(
    *,
    platform: str = "local",
    key: str = "local:test",
    profile: str | None = "default",
    origin: Any = None,
    ident: dict[str, Any] | None = None,
    surface: str = "gateway",
    role: str | None = None,
    source: str | None = None,
    delegated: Any = False,
    fork: Any = "",
    cron: Any = None,
    sessions_get: Any = None,
    commands: bool = False,
    skills: bool = False,
    unload: bool = False,
    declared_secrets: dict[str, str] | None = None,
    sdk_profiles_value: tuple[list[str], str] | None = None,
):
    class Context:
        profile_name = profile

        def __init__(self):
            self.tools: dict[str, Any] = {}
            self.commands: dict[str, Any] = {}
            self.skills: dict[str, Any] = {}
            self.unload_callbacks: list[Any] = []
            sess_attrs: dict[str, Any] = {
                "identity": (lambda: dict(ident)) if ident is not None else (lambda: {"platform": platform, "key": key, "origin": origin})
            }
            if sessions_get is not None:
                sess_attrs["get"] = sessions_get
            self.sessions = SimpleNamespace(**sess_attrs)

        def session_surface(self): return surface
        def in_delegated_child(self): return delegated() if callable(delegated) else delegated
        def fork_origin(self): return fork() if callable(fork) else fork
        def register_tool(self, **kwargs): self.tools[kwargs["name"]] = kwargs

    ctx = Context()
    if role is not None:
        ctx.process_role = lambda: role  # type: ignore[attr-defined]
    if source is not None:
        ctx.session_source = lambda: source  # type: ignore[attr-defined]
    if cron is not None:
        ctx.current_cron_execution = lambda: cron  # type: ignore[attr-defined]
    if commands:
        ctx.register_command = lambda name, handler, **kwargs: ctx.commands.__setitem__(name, {"handler": handler, **kwargs})  # type: ignore[attr-defined]
    if skills:
        ctx.register_skill = lambda name, path: ctx.skills.__setitem__(name, path)  # type: ignore[attr-defined]
    if unload:
        ctx.on_unload = lambda fn: ctx.unload_callbacks.append(fn)  # type: ignore[attr-defined]
    if declared_secrets is not None:
        ctx.declared_secret = lambda name: declared_secrets.get(name)  # type: ignore[attr-defined]
    if sdk_profiles_value is not None:
        ctx.sdk_profiles = lambda: sdk_profiles_value  # type: ignore[attr-defined]
    return ctx


@pytest.fixture
def write_private_key():
    return _write_private_key


@pytest.fixture
def wrap_state():
    return _wrap_state


@pytest.fixture
def session_ctx():
    return _session_ctx


@pytest.fixture
def configure_env(monkeypatch):
    def _configure(**overrides: str | None) -> None:
        defaults: dict[str, str | None] = {
            "POPPY_SINGLE_USER": "1",
            "POPPY_CLIENT_ID": "client",
            "POPPY_KEY_PATH": "key",
            "POPPY_KEY_ID": "kid",
            "POPPY_USER_ID": "user",
        }
        defaults.update(overrides)
        for key, value in defaults.items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, value)

    return _configure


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
