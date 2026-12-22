# Release preparation

CI (`.github/workflows/ci.yml`) builds wheels/sdists, runs `twine check`, verifies bundled `LICENSE` files, and tests both distributions across Python 3.10–3.14.

## Publishing workflow (`.github/workflows/release.yml`)

1. **Authorization & OIDC**: Never upload unless explicitly authorized. Configure GitHub environments `testpypi` and `pypi` (restricted to `main`) with PyPI Trusted Publishers for `poppy-agent` and `poppy-hermes` (`JaviChulvi/poppy-agent`, `release.yml`).
2. **Stage to TestPyPI**: Dispatch **Publish Python packages** on `main` with `staged_run` blank. The workflow builds, checks, uploads the SDK, verifies its digests and a clean single-index install on `test.pypi.org`, then uploads and verifies Hermes.
3. **Promote to PyPI**: Dispatch the same workflow on the same `main` commit with `staged_run=<run_id>` to promote the exact archived bytes verified against TestPyPI. PyPI filenames are immutable—yank defective releases instead of deleting.

Never bump versions on regular PRs—bump only in explicit release PRs. See [docs/release.md](docs/release.md) for versioning and full checks.
