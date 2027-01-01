# Releasing FRB-Hough

FRB-Hough uses the same manual, automated release process as pyhough:
GitHub Actions tests the selected commit, computes a version, builds and
checks a wheel and source distribution, commits and tags the version,
publishes to PyPI, and creates a GitHub release with generated notes and
the distributions attached. Nothing is published on an ordinary push.

## One-time setup (before the first publication)

1. Confirm that the repository's MIT license and all material included in
   the distribution (including the catalog CSV) may be redistributed.
2. In the GitHub repository's **Settings → Environments**, create an
   environment named `pypi`. Restrict deployment to the `main` branch.
   You may also configure required reviewers if available.
3. Sign into [PyPI's Publishing settings](https://pypi.org/manage/account/publishing/)
   and add a **pending publisher** for GitHub Actions:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `frb-hough` |
   | Owner | `andrew-l-miller` |
   | Repository name | `frb-hough` |
   | Workflow filename | `release.yml` |
   | Environment name | `pypi` |

   If the project already exists and belongs to you, configure its Trusted
   Publisher under its project publishing settings instead. The workflow
   deliberately rejects the initial-release mode for an existing project.
   An HTTP 404 does not guarantee the name is available or unreserved.
   See the [PyPI documentation](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
   No API token or repository secret is necessary.

4. Ensure the repository's Actions policy and branch/tag protection rules
   permit the workflow's GITHUB_TOKEN to create the release version commit
   on main and its tag. Do not weaken unrelated protections. If your policy
   requires a PR for every version change, adapt that step to your policy
   before publishing.

## How to release

Open **Actions → Publish to PyPI → Run workflow**, select `main`, then choose:

| Bump | Example |
| --- | --- |
| initial | 0.1.0 (unpublished) → 0.1.0a1 |
| alpha | 0.1.0a1 → 0.1.0a2 |
| final | 0.1.0a2 → 0.1.0 |
| patch | 0.1.0 → 0.1.1 |
| minor | 0.1.1 → 0.2.0 |
| major | 0.2.0 → 1.0.0 |

Use `initial` for the first publication only. Use `alpha` for further
alpha iterations and `final` to promote one to the stable version.
Patch, minor and major create stable version numbers, including if used
while on an alpha. Before a stable release, update the development status
classifier if appropriate.

Leave **dry_run** selected on the first run. This checks PyPI version
availability, completes tests (or reuses successful push CI on the exact
same main commit), and builds the wheel and sdist with strict Twine
metadata checks. It uploads Actions artifacts for inspection but does not
commit, tag, publish, or create a GitHub release. Select **force_tests**
to always run the full test matrix. Download the distributions and check
their contents before the initial real release.

When a dry run succeeds, run the workflow again with the same bump and
**dry_run** unchecked. The workflow records the version in pyproject.toml,
creates the matching v-prefixed tag, and pushes them atomically before
publishing through Trusted Publishing. Alpha releases are marked as
prereleases on GitHub. Concurrent releases are serialized and main must
not have moved since the workflow started.

After a successful release:

    git switch main
    git pull --ff-only

Install the initial alpha with:

    python -m pip install --pre "frb-hough[filterbank]"

Once a stable version is published, the regular install is:

    python -m pip install "frb-hough[filterbank]"

The import name remains `frb_hough`.

## Failure and recovery

- Failed tests/build or an unavailable PyPI response: fix the issue and
  retry. No release commit or tag was created.
- If main changed or the atomic push was rejected: resolve the issue,
  sync main and start a fresh release. Do not force-push.
- If the version commit and tag were created but publication failed,
  check PyPI and correct Trusted Publishing or the reported error.
  Use **Re-run failed jobs** on the original workflow (while its artifacts
  are retained), rather than requesting a new bump. If PyPI already
  accepted one or both files, inspect the release and recover only the
  missing artifacts; do not attempt to overwrite a published file.
- If PyPI succeeded but GitHub release creation failed, rerun the failed
  GitHub release job, checking first whether a release already exists.
- If the original artifacts expired, recover from the recorded tag and
  verify what is already published before attempting manual recovery.
  Published PyPI versions cannot simply be overwritten.

Never delete or move a published tag to overwrite a release. A correction
should normally be another version.
