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
