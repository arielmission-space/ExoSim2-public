# Releasing ExoSim 2

Full guide: `docs/source/contributing/releasing.rst`
(rendered at <https://exosim2-public.readthedocs.io/>, in Developer guide, Releasing).

## TL;DR

- **Versioning** is automatic (`setuptools-scm`, from git tags), so there is
  nothing to bump by hand. Every commit on `develop` is `X.Y.(Z+1).devN`.
- **Changelog**: when a piece of work is done, run `nox -s changelog-fragment`
  and describe it. The fragments are stored in `changelog.d/`.
- **Cut a release** from a clean, up-to-date `develop`:

  ```console
  nox -s release
  ```

  The command asks for major, minor or patch **and for a short release name**.
  It then folds the changelog fragments in, updates `CITATION.cff` and
  `codemeta.json`, commits, fast-forwards `main` and pushes the `vX.Y.Z` tag.

- The tag triggers `.github/workflows/release.yml`, which runs in this order:
  build, TestPyPI, verify the install, PyPI, GitHub Release, and finally a clone
  of the tag, the release and the wheels into `ExoSim2-public`.
  `sync-to-public.yml` mirrors the `main` code on every push.

## One-time setup

- Add a **PyPI trusted publisher** to the `exosim` project on both
  <https://pypi.org> and <https://test.pypi.org>:
  owner `arielmission-space`, repo `ExoSim2.0`, workflow `release.yml`,
  environment `pypi` / `testpypi`.
- Create the GitHub environments `pypi` and `testpypi` in the `ExoSim2.0` repo.
- Make sure the release author can fast-forward `main` (branch protection).
