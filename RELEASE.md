# Release preparation

CI (`.github/workflows/ci.yml`) builds wheels/sdists, runs `twine check`, verifies bundled `LICENSE` files, and tests both distributions across Python 3.10–3.14.

## Human & PyPI gates (not automated)

1. **Authorization**: Never upload unless the release is explicitly authorized.
2. **Staging order & index isolation**: Check project name ownership separately on TestPyPI and PyPI. Publish `poppy-agent` first and verify single-index installation in a clean environment before publishing `poppy-hermes` (do not use `--extra-index-url` on TestPyPI).
3. **Artifact immutability**: Preserve exact checked artifacts and hashes between validation and upload; promote the same verified files. PyPI filenames cannot be reused—yank defective releases instead of deleting.
4. **Upload auth**: Prefer GitHub Trusted Publishing (OIDC) with a protected environment and scoped `id-token: write`; for manual uploads, use separate scoped credentials per index/project and never store tokens in repo, logs, or artifacts.
