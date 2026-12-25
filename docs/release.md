# Publish the SDK and Hermes plugin

The SDK and Hermes plugin are separate Apache-2.0 distributions. Both TestPyPI and PyPI make uploaded wheels and source archives public.

## Versioning

- Never bump versions on regular feature/fix PRs.
- Bump only in an explicit release PR when asked to cut a release: while on `0.x`, bump patch (`0.1.1`) for fixes and minor (`0.2.0`) for new features or breaking changes; never reuse a version already uploaded to PyPI.
- Keep `poppy-hermes`'s SDK floor (`poppy-agent>=...`) at the lowest compatible version, bumping it only when Hermes uses a new SDK API, and keep `integrations/hermes-plugin/plugin.yaml` (`version` and `python_dependencies`) synchronized with `integrations/hermes/pyproject.toml`.

## First-time setup

1. Set up a GitHub environment named `testpypi` and one named `pypi`, restricted to `main`. Enable required reviewers for production if your GitHub plan supports them.
2. On **each** index, configure `poppy-agent` and `poppy-hermes` to trust owner `JaviChulvi`, repository `poppy-agent`, workflow `release.yml`, and the matching environment. Use a pending publisher for a new project. Check name availability and ownership separately on each index. A pending publisher does not reserve a name. [PyPI setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

## Release from main

1. Check the versions and dependency ranges in `pyproject.toml`, `integrations/hermes/pyproject.toml`, and `integrations/hermes-plugin/plugin.yaml`. Confirm **Distribution tests** passed for the chosen main commit. Review the package contents, public descriptions and license files.
2. Open **Actions → Publish Python packages → Run workflow** on `main`. Leave `staged_run` blank to upload to TestPyPI. The workflow builds and checks both wheels and source distributions, installs the wheels, uploads the SDK, verifies its SHA-256 digests and a clean single-index SDK install from the destination index, then uploads and verifies Hermes.
3. Inspect the TestPyPI project pages and try the staged wheels. To use a fresh environment, install the SDK's declared third-party dependencies from PyPI, then install both explicitly versioned wheels using `--index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all:`. Run `python -m pip check` and verify that Hermes can enable the plugin. Known-domain discovery requires no directory URL.
4. To approve production publication, dispatch the same workflow on the same main commit and supply the successful staging **run ID** as `staged_run`. The job checks the run, retrieves its archived files, and compares them against TestPyPI before uploading those bytes to PyPI. Record the run IDs and verify a clean install from PyPI. If main moved or the artifact expired, select a new release candidate and stage it first, using fresh versions if the files changed.
5. If an upload failed partway, use **Re-run failed jobs** to reuse the prepared artifacts. Existing files must match their SHA-256 hashes. PyPI filenames are immutable, including after deletion. Use a new version for corrected files.

## Build and check locally

From a clean checkout of the chosen commit, install the build tools in a temporary virtual environment. These commands use POSIX shell syntax. The tool installation needs package-index access; once installed, the build itself can run offline because build isolation is disabled and its requirements are installed explicitly.

```sh
release_tmp=$(mktemp -d)
python3 -m venv "$release_tmp/build-env"
release_python="$release_tmp/build-env/bin/python"
"$release_python" -m pip install build twine 'setuptools>=77.0.3'
"$release_python" -m build --no-isolation --outdir "$release_tmp/sdk" .
"$release_python" -m build --no-isolation --outdir "$release_tmp/hermes" integrations/hermes
"$release_python" -m twine check "$release_tmp"/sdk/* "$release_tmp"/hermes/*
```

Keep the two output directories separate and inspect them: each should contain one wheel and one source distribution for the intended version. Local builds are preflight checks. The staging workflow builds the release artifacts; promote those exact archived artifacts without rebuilding. In addition to CI, test the built SDK alone in a clean environment outside the checkout, then install the built Hermes distribution against that SDK and verify its entry point and dependency resolution. Repeat for both wheel and source distribution. Simulated registration and local company tests do not establish interoperability with a real merchant.
