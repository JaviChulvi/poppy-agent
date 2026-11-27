# Release preparation

This checklist prepares the independent `poppy-agent` SDK and `poppy-hermes` integration for release. It does not publish either package. The repository and both distributions use Apache 2.0; each project contains its own license file so that both source distributions and wheels include it.

## Before building

1. Choose and review the exact commit to release, including any pending changes. Run the distribution CI on that commit; the [distribution verification PR](https://github.com/JaviChulvi/poppy-agent/pull/19) adds wheel and source-install tests across Python versions. Ensure that it has been merged and its checks pass before relying on it.
2. Check the current names and versions in both `pyproject.toml` files. Both are `0.1.3` at the time of writing; this is not an instruction to release that version. Choose unused versions after deciding which changes to include. Ensure the Hermes dependency range includes the SDK version being released and any SDK features it uses. Update stale statements about publication in both READMEs as part of the release commit.
3. Check name availability and ownership separately on [PyPI](https://pypi.org/) and [TestPyPI](https://test.pypi.org/). A name that is currently absent is not reserved. A TestPyPI project and account are separate from PyPI.
4. Review the artifact contents and metadata, including both READMEs, the license files, Python requirements, dependency ranges, and `hermes_agent.plugins` entry point. Confirm the repository link will be accessible to the intended audience; publication and repository visibility are separate decisions.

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

Keep the two output directories separate and inspect them: each should contain one wheel and one source distribution for the intended version. Preserve the exact checked artifacts and their hashes for staging and release; do not rebuild between validation and upload. In addition to CI, test the built SDK alone in a clean environment outside the checkout, then install the built Hermes distribution against that SDK and verify its entry point and dependency resolution. Repeat for both wheel and source distribution. Simulated registration and local company tests do not establish interoperability with a real merchant.

## TestPyPI and PyPI

Use separate TestPyPI and PyPI accounts and publishing configurations. First stage the SDK on TestPyPI, verify it, and then stage the compatible Hermes distribution. For a TestPyPI installation, install third-party dependencies separately from PyPI, then install the explicitly versioned TestPyPI wheels. For example, in a clean environment, substitute the chosen versions and install the dependency versions declared by the release's SDK metadata before running:

```sh
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: 'poppy-agent==SDK_VERSION'
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: 'poppy-hermes==HERMES_VERSION'
python -m pip check
```

Install the SDK before Hermes. Do not combine the indexes with `--extra-index-url`: pip does not prioritize them. Follow the [TestPyPI guide](https://packaging.python.org/en/latest/guides/using-testpypi/) and confirm the expected project, version, files, hashes, metadata, and entry point.

For production, publish the validated SDK first, verify it is available, then publish and verify Hermes. Use the same checked artifacts and versions; TestPyPI and PyPI are independent indexes. Verify installation from PyPI in a clean environment, and confirm the displayed project description and files. Record the release commit, versions, artifact hashes, and results.

### Authentication options

- **Trusted Publishing:** No publishing workflow exists in this repository yet. Before using this option, review and add a dedicated release workflow that uploads only the selected artifacts and requests `id-token: write` only in the publishing job. Configure TestPyPI and PyPI separately for each project. If a project does not yet exist on that index, add a pending publisher in the account's publishing settings; if it already exists, add a trusted publisher in that project's publishing settings. In either case, match the exact GitHub repository, workflow filename, and environment, using a protected production environment. A pending publisher neither reserves the name nor creates the project until its first successful upload. See [PyPI's pending-publisher setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/), [existing-project setup](https://docs.pypi.org/trusted-publishers/adding-a-publisher/), and [publishing guidance](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/).
- **Manual upload:** If chosen, use separate scoped credentials for each index and project, keep them in a secure credential store or prompt, and use Twine with the appropriate repository. After authorization, upload each checked directory separately, confirming SDK availability before Hermes. For TestPyPI, use `"$release_python" -m twine upload --repository testpypi "$release_tmp"/sdk/*` and then the same command with `"$release_tmp"/hermes/*`. For production, use `--repository pypi` instead, again SDK first. Never put tokens in source, shell history, logs, PRs, or package artifacts. Do not upload unless the release has been authorized.

PyPI distribution filenames cannot be reused after upload, even if deleted. Do not delete a release to replace its files. If a release is defective, assess whether to yank the affected release and publish a new version with the correction; a yank does not erase files already downloaded. See [PyPI's deletion and yanking guidance](https://pypi.org/help/#deleting).
