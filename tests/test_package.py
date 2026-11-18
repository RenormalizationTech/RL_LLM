"""Check installed package boundaries in a fresh isolated interpreter."""

import subprocess
import sys
from importlib.resources import files
from pathlib import Path


def test_both_packages_include_typing_markers() -> None:
    for package in ("cmt_rl", "cmt_verifier"):
        assert files(package).joinpath("py.typed").is_file()


def test_cpu_imports_without_optional_dependencies(tmp_path: Path) -> None:
    script = """
import importlib.abc
import importlib.metadata
import sys

blocked = {'torch', 'transformers', 'trl', 'peft', 'accelerate', 'openai', 'anthropic', 'cmt_rl'}
class RejectOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Forbidden dependency import: ' + fullname)

sys.meta_path.insert(0, RejectOptionalImports())
import cmt_verifier
assert 'cmt_rl' not in sys.modules
blocked.remove('cmt_rl')
import cmt_rl
import numpy
import sympy
assert cmt_rl.RunConfig(run_id='installed').seed == 0
assert importlib.metadata.version('cmt-rl') == '0.1.0'
assert not blocked.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
