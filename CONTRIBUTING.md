# Contributing

## Branches

| Branch | Role |
|---|---|
| `dev` | Integration branch. All development is merged here. |
| `main` | Release branch. **Every push to `main` publishes a new version to PyPI.** |
| `feat/*`, `fix/*`, … | Short-lived branches created from `dev`. |

```
feat/xxx ──PR──▶ dev ──PR (release)──▶ main ──▶ PyPI + tag vX.Y.Z
```

## Day-to-day development

```bash
git switch dev && git pull
git switch -c feat/my-feature
# ... code ...
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
git push -u origin feat/my-feature
gh pr create --base dev
```

CI (`.github/workflows/ci.yml`) runs lint and type checks (ruff, mypy --strict), tests (Python 3.11 to 3.14, plus Windows, plus the oldest pandas, numpy and pyarrow
that `pyproject.toml` accepts, on Python 3.11) and a
package build on every PR to `dev` and every push to `dev`. A release PR (`dev` → `main`) does not
rerun it: its head commit is the `dev` commit whose checks already passed. A macOS test job also runs, but it is
informational only: it is not a required check and the release workflow skips it, because GitHub's
macOS runners are sometimes unavailable for a long time.

## Releasing

1. On `dev`, bump `__version__` in `dataset_inspector/__init__.py` and move the
   `[Unreleased]` entries of `CHANGELOG.md` under the new version with today's date.
2. Open a PR `dev` → `main` and merge it once CI is green.
3. `.github/workflows/release.yml` then:
   - runs the full CI again,
   - fails if the version already exists as a git tag or on PyPI (forgotten bump),
   - builds and publishes to PyPI via trusted publishing (no token stored in the repo),
   - creates the `vX.Y.Z` tag and a GitHub release with the built files.

Never push directly to `main` for anything other than a release.
