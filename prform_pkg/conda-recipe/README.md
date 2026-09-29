# Bioconda packaging

`prform/meta.yaml` is laid out so it can be copied straight into
[bioconda-recipes](https://github.com/bioconda/bioconda-recipes) — bioconda
requires each recipe to live at `recipes/<package-name>/meta.yaml`, so the
directory name `prform/` is part of the contract.

`recipes/prform` already exists on bioconda (0.2.1 landed 2026-09-02), so a
new release is a version-bump PR against that recipe, not a new submission.

## Releasing a new version

The recipe pulls from PyPI, so **publish to PyPI first** — the source URL has
to resolve before bioconda CI can build.

1. Build and publish the sdist, then take its checksum. Pin the sha256 of the
   *exact file you uploaded*; do not rebuild, since a fresh sdist gets a new
   gzip timestamp and therefore a different hash:

   ```bash
   cd prform_pkg
   rm -rf dist && python -m build
   twine upload dist/*
   sha256sum dist/prform-<version>.tar.gz
   ```

2. Update `prform/meta.yaml`: bump `version`, reset `build: number: 0`, and
   re-pin `sha256` to that value. Confirm it matches what PyPI serves:

   ```bash
   curl -sL https://pypi.io/packages/source/p/prform/prform-<version>.tar.gz | sha256sum
   ```

3. Open the bump PR:

   ```bash
   git clone --depth 1 git@github.com:<you>/bioconda-recipes.git
   cd bioconda-recipes
   git checkout -b prform-<version>
   cp -r /path/to/PRForm/prform_pkg/conda-recipe/prform recipes/
   git add recipes/prform && git commit -m "Update prform to <version>"
   git push -u origin prform-<version>
   ```

4. Open a PR against `bioconda/bioconda-recipes` `master`. CI lints the recipe,
   builds it, and runs the `test:` block. A version bump from an existing
   maintainer is auto-mergeable — comment `@BiocondaBot please add label` once
   CI is green. The build appears on the channel within an hour of merge.

## Notes

- `noarch: python` — one build serves every platform; the dependencies
  (`pytorch` etc.) come from conda-forge per-platform.
- `pytorch` is the conda-forge name for the PyPI `torch` dependency. The rest
  of the run deps match `pyproject.toml` one-for-one.
- Both model checkpoints ship inside the sdist (~4.1 MB total as of 0.3.0,
  up from ~2.7 MB when only the 10k model was bundled), so there is no
  post-install download step.
- The `test:` block loads both bundled checkpoints. That is deliberate: a
  `package_data` mistake would otherwise yield a package that imports and
  passes `--help` but cannot predict.
