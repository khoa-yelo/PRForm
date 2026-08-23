# Bioconda submission

`prform/meta.yaml` is laid out so it can be copied straight into
[bioconda-recipes](https://github.com/bioconda/bioconda-recipes) — bioconda
requires each recipe to live at `recipes/<package-name>/meta.yaml`, so the
directory name `prform/` is part of the contract.

## Submitting a new version

1. Fork <https://github.com/bioconda/bioconda-recipes> on GitHub, then:

   ```bash
   git clone --depth 1 git@github.com:<you>/bioconda-recipes.git
   cd bioconda-recipes
   git checkout -b prform-0.2.0
   cp -r /path/to/PRForm/prform_pkg/conda-recipe/prform recipes/
   git add recipes/prform && git commit -m "Add prform 0.2.0"
   git push -u origin prform-0.2.0
   ```

2. Open a PR against `bioconda/bioconda-recipes` `master`. CI lints the recipe,
   builds it, and runs the `test:` block. A new recipe needs a maintainer
   review; comment `@BiocondaBot please add label` when CI is green.

3. After the PR merges, the package appears on the bioconda channel within an
   hour or so:

   ```bash
   conda install -c conda-forge -c bioconda prform
   ```

## Updating for a later release

Bump `version`, reset `build: number: 0`, and re-pin `sha256` to the new
published sdist:

```bash
curl -sL https://pypi.io/packages/source/p/prform/prform-<version>.tar.gz | sha256sum
```

The recipe pulls from PyPI, so **publish to PyPI first** — the source URL must
resolve before bioconda CI can build.

## Notes

- `noarch: python` — one build serves every platform; the dependencies
  (`pytorch` etc.) come from conda-forge per-platform.
- `pytorch` is the conda-forge name for the PyPI `torch` dependency. The rest
  of the run deps match `pyproject.toml` one-for-one.
- The bundled model checkpoint ships inside the sdist (~2.7 MB), so there is
  no post-install download step.
