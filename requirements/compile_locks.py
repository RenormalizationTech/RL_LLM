"""Regenerate public-PyPI locks using the tooling pinned in dev.lock.

Run from any directory using the project's isolated Python environment.
CUSTOM_COMPILE_COMMAND prevents misleading flag reconstruction in lock headers.
"""

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    for key in ("PIP_EXTRA_INDEX_URL", "PIP_NO_INDEX", "PIP_FIND_LINKS", "PIP_TRUSTED_HOST"):
        environment.pop(key, None)
    environment.update(
        PIP_CONFIG_FILE=os.devnull,
        PIP_INDEX_URL="https://pypi.org/simple",
        CUSTOM_COMPILE_COMMAND=".venv/bin/python requirements/compile_locks.py",
    )
    common = [
        sys.executable,
        "-m",
        "piptools",
        "compile",
        "--quiet",
        "--no-config",
        "--no-build-isolation",
        "--generate-hashes",
        "--allow-unsafe",
        "--strip-extras",
        "--index-url=https://pypi.org/simple",
        "--no-emit-index-url",
        "--no-emit-trusted-host",
        "--cache-dir=artifacts/t1/pip-tools-cache",
    ]
    jobs = [
        ["pyproject.toml", "--output-file=requirements/core.lock"],
        [
            "pyproject.toml",
            "--extra=dev",
            "--constraint=requirements/core.lock",
            "--output-file=requirements/dev.lock",
        ],
        ["requirements/build.in", "--output-file=requirements/build.lock"],
    ]
    for job in jobs:
        subprocess.run(common + job, cwd=root, env=environment, check=True)


if __name__ == "__main__":
    main()
