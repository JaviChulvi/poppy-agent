"""Executable checks for packaging, licensing, and architectural invariants."""
import ast
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_sdk_does_not_import_hermes():
    """poppy-agent SDK must stay independent of poppy-hermes."""
    sdk_root = REPO_ROOT / "src" / "poppy_agent"
    for py_file in sorted(sdk_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("poppy_hermes", "hermes_")), (
                        f"{py_file.name} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("poppy_hermes", "hermes_")), (
                    f"{py_file.name} imports from {node.module}"
                )


def test_http_transport_uses_public_apis_and_bounded_ranges():
    """SDK must avoid private httpx/httpcore hooks and use bounded dependency ranges."""
    sdk_root = REPO_ROOT / "src" / "poppy_agent"
    for py_file in sorted(sdk_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"_pool", "_network_backend"}, (
                    f"{py_file.name} accesses private transport attribute {node.attr}"
                )
    try:
        dist_reqs = requires("poppy-agent") or []
    except PackageNotFoundError:
        pytest.skip("poppy-agent distribution metadata not installed")
    deps = {Requirement(d).name: Requirement(d).specifier for d in dist_reqs}
    assert deps.get("httpx") == SpecifierSet(">=0.28,<1")
    assert deps.get("httpcore") == SpecifierSet(">=1,<2")


def test_licenses_match_in_source_tree():
    """Both distributions share identical Apache-2.0 source LICENSE files."""
    root_license = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    hermes_license = (REPO_ROOT / "integrations" / "hermes" / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in root_license
    assert root_license == hermes_license


def test_agent_facing_doc_byte_budgets():
    """Prevent unstructured prose bloat from creeping back into docs and skills."""
    assert (REPO_ROOT / "README.md").stat().st_size <= 1500
    assert (REPO_ROOT / "integrations" / "hermes" / "README.md").stat().st_size <= 1200
    assert (REPO_ROOT / "RELEASE.md").stat().st_size <= 1200
    skill = REPO_ROOT / "integrations" / "hermes" / "src" / "poppy_hermes" / "skills" / "known-company" / "SKILL.md"
    assert skill.stat().st_size <= 900


def test_hermes_uses_only_public_sdk_and_hermes_apis():
    """poppy-hermes must use only public poppy_agent and Hermes plugin APIs, and SDK stays Hermes-free."""
    hermes_core_roots = (
        "gateway", "hermes_cli", "hermes_state", "run_agent", "tools",
        "tui_gateway", "plugins", "cron", "agent", "hermes_constants",
    )
    allowed_hermes_modules = {"agent.secret_scope", "hermes_constants"}
    allowed_hermes_symbols = {("gateway.session_context", "get_session_env")}

    def _is_hermes_module(mod: str) -> bool:
        return any(mod == root or mod.startswith(root + ".") for root in hermes_core_roots)

    hermes_roots = [
        REPO_ROOT / "integrations" / "hermes" / "src" / "poppy_hermes",
        REPO_ROOT / "integrations" / "hermes-plugin",
    ]
    for root in hermes_roots:
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if _is_hermes_module(alias.name):
                            assert alias.name in allowed_hermes_modules, (
                                f"{py_file.name}:{node.lineno} imports private Hermes module {alias.name}"
                            )
                        parts = alias.name.split(".")
                        if parts[0] == "poppy_agent":
                            assert not any(p.startswith("_") for p in parts[1:]), (
                                f"{py_file.name}:{node.lineno} imports private SDK module {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mod = node.module
                    if _is_hermes_module(mod):
                        for alias in node.names:
                            full = f"{mod}.{alias.name}"
                            allowed = (
                                (mod in allowed_hermes_modules and not alias.name.startswith("_"))
                                or full in allowed_hermes_modules
                                or (mod, alias.name) in allowed_hermes_symbols
                            )
                            assert allowed, (
                                f"{py_file.name}:{node.lineno} imports private Hermes symbol {mod}.{alias.name}"
                            )
                    if mod == "poppy_agent" or mod.startswith("poppy_agent."):
                        parts = mod.split(".")
                        assert not any(p.startswith("_") for p in parts[1:]), (
                            f"{py_file.name}:{node.lineno} imports from private SDK module {mod}"
                        )
                        for alias in node.names:
                            assert not alias.name.startswith("_"), (
                                f"{py_file.name}:{node.lineno} imports private SDK symbol {mod}.{alias.name}"
                            )
    conv_src = (REPO_ROOT / "src" / "poppy_agent" / "conversation.py").read_text(encoding="utf-8")
    assert "output_pending" not in conv_src
