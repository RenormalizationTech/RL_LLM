# T1 dependency locks

Tested target: Linux x86_64, CPython 3.13.3. The distribution currently declares
Python 3.13 only; later training-stack compatibility must be tested separately.
No training frameworks, CUDA packages, model weights, or cloud SDKs are included.

- `core.lock`: runtime dependencies and all transitive pins/hashes.
- `dev.lock`: core plus tests, lint/type checks, lock tooling, and build tools.
  Core versions are constrained by `core.lock`.
- `build.lock`: build frontend/backend and their transitive dependencies,
  constrained by `dev.lock`; inputs are in `build.in` and `pyproject.toml`.

Create a fresh development environment from the repository root:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements/dev.lock
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
# For checks that run without the private experiment archive, see the README.
# The full suite below requires additional local inputs.
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy
```

These locks install exact versions; recreating a venv must not enable system site
packages. Regenerate locks deliberately using the installed, pinned dev tooling:

```sh
.venv/bin/python requirements/compile_locks.py
```

The regeneration script uses public PyPI, disables pip configuration and extra
index sources, and stores its cache in ignored `artifacts/`. Existing pins remain
preferred. `--no-emit-index-url` omits index configuration from output; it does
**not** disable index access. `--no-index` appears only for local package installs.

To verify a non-editable wheel independently of the source layout:

```sh
.venv/bin/python -m build --no-isolation
python3.13 -m venv .venv-core
.venv-core/bin/python -m pip install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements/core.lock
.venv-core/bin/python -m pip install --no-index --no-deps dist/cmt_rl-0.1.0-py3-none-any.whl
```

`build --no-isolation` uses the exact build tooling in `dev.lock`; a standalone
builder can install `build.lock` with `--require-hashes` before that command.
Do not run an unlocked editable install to resolve project dependencies.
