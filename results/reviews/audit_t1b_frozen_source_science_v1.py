"""Narrow frozen-source probes; no accepted core/SQL/proof/worker calls."""
import builtins
import copy
import hashlib
import importlib.util
import json
import os
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path('/home/angkunwu/Documents/RL_LLM')
FROZEN = ROOT / 'artifacts/t9-cpu-recovery/t1b-source-implementation-v1/source-review-v1'
OUT = ROOT / 'artifacts/t9-cpu-recovery/t1b-science-source-review-v1'
sys.path.insert(0, str(ROOT))
original_import = builtins.__import__


def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'cmt_rl', 'cmt_verifier', 'torch', 'numpy', 'transformers',
                             'trl', 'peft', 'sqlite3'}:
        raise AssertionError('forbidden import: ' + name)
    return original_import(name, *args, **kwargs)


builtins.__import__ = guarded_import


def load(stem):
    name = 'tools.t9_cpu_recovery.' + stem
    path = FROZEN / 'tools/t9_cpu_recovery' / (stem + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    parent = sys.modules['tools.t9_cpu_recovery']
    setattr(parent, stem, module)
    return module


# Ensure parent package is imported before injecting exact frozen modules.
import tools.t9_cpu_recovery
c = load('controller_contracts_2048')
proof = load('g4_readonly_proof_2048')
r = load('transaction_resolver_2048')
report = {'actual_core_SQL_proof_worker_calls': 0, 'frozen_sources': {}, 'probes': {}}
for stem in ('controller_contracts_2048', 'g4_readonly_proof_2048', 'transaction_resolver_2048'):
    path = FROZEN / 'tools/t9_cpu_recovery' / (stem + '.py')
    report['frozen_sources'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

handoff_path = ROOT / 'artifacts/judge-fixtures/s1/implementation/handoff.json'
raw = handoff_path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == c.FIXED_RUNTIME_SHA['core.handoff']
try:
    c.decode(raw)
except c.ControllerContractError as exc:
    report['probes']['pinned_handoff_canonical_rejection'] = {
        'reproduced': True, 'error': list(exc.args), 'raw_bytes': len(raw),
        'sha256': hashlib.sha256(raw).hexdigest(),
        'historical_JSON_valid': isinstance(json.loads(raw), dict),
        'canonical_wire_equals_historical_raw': c.canonical(json.loads(raw)) == raw,
        'scope': 'Exact parser call used at RuntimeInputCarrier line286; not a full carrier enrollment.'}
else:
    raise AssertionError('expected frozen V1 historical-handoff rejection')

owner = r.Resolver(r._ISSUER, None, None, None, SimpleNamespace())
permit = r.RestorePermit()
owner._permit = permit
r._OWNERS[permit] = weakref.ref(owner)
clone = copy.copy(owner)
clone._enter(consuming=True, permit=permit)
report['probes']['known_copied_owner'] = {
    'reproduced': clone._consumed is True and owner._consumed is False,
    'registered_owner_is_original': r._OWNERS[permit]() is owner,
    'scope': 'White-box injected private state; _enter only, no _run/private plan/actual proof.'}
assert report['probes']['known_copied_owner']['reproduced']
clone._leave()

calls = []
metadata_raw = b'Name: annotated-types\nVersion: 0.8.0\n\n'
record_raw = b'annotated_types/__init__.py,sha256=example,12\n'

class FakeDistribution:
    version = '0.8.0'
    def read_text(self, name):
        calls.append(name)
        return {'METADATA': metadata_raw, 'RECORD': record_raw}[name].decode()

runtime = SimpleNamespace(runtime_wire=b'{}', artifacts=(
    SimpleNamespace(name='python.executable', value=SimpleNamespace(raw=b'python')),
    SimpleNamespace(name='dependency.record/annotated-types', value=SimpleNamespace(raw=record_raw)),
))
custody = SimpleNamespace(runtime_root=SimpleNamespace(absolute_path='/tmp/t1b-mocked-runtime'),
                          runtime_executable=SimpleNamespace(absolute_path='/tmp/t1b-mocked-python'))
fake_sys = SimpleNamespace(implementation=SimpleNamespace(name='cpython'), version='3.13.3',
                           prefix='/tmp/t1b-mocked-runtime', executable='/tmp/t1b-mocked-python',
                           modules={})
with patch.object(c, 'owned_runtime', lambda value: value), \
     patch.object(c, 'decode', lambda raw: {'core_source_pins': [], 'tool_source_pins': []}), \
     patch.object(r, 'sys', fake_sys), \
     patch.object(r, '_path', lambda value: 123), \
     patch.object(r, '_read_fd', lambda fd, maximum: (b'python', ())), \
     patch.object(r, 'os', SimpleNamespace(close=lambda fd: None)), \
     patch.object(r.importlib.metadata, 'distribution', lambda name: FakeDistribution()):
    try:
        r._runtime(runtime, custody, SimpleNamespace(tick=lambda: None))
    except r.Problem as exc:
        report['probes']['metadata_vs_record'] = {
            'reproduced': calls == ['METADATA'], 'read_text_arguments': calls,
            'status': exc.status, 'reason': exc.reason, 'stage': exc.stage,
            'metadata_differs_from_enrolled_record': metadata_raw != record_raw,
            'scope': 'Pure injected runtime/filesystem/distribution mocks; only dependency comparison body real.'}
    else:
        raise AssertionError('expected metadata-vs-RECORD mismatch')
assert report['probes']['metadata_vs_record']['reproduced']

open_calls = []
with patch.object(r, 'os', SimpleNamespace(
        O_RDONLY=os.O_RDONLY, O_NOFOLLOW=os.O_NOFOLLOW, O_DIRECTORY=os.O_DIRECTORY,
        open=lambda name, flags, dir_fd: open_calls.append(flags) or 123)):
    assert r._open_at(1, 'manifest.json') == 123
report['probes']['file_open_nonblocking_guard'] = {
    'O_NONBLOCK_present': bool(open_calls[0] & os.O_NONBLOCK),
    'scope': 'Flag observation via pure mock, no FIFO/device/open or blocking child executed.'}

# Source-independent binder schema comparison: parse source text, never import/execute it.
import ast
binder_path = ROOT / 'results/reviews/bind_t1b_stage_b_runtime_science_v1.py'
binder_tree = ast.parse(binder_path.read_bytes())
wire_nodes = [n for n in ast.walk(binder_tree) if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'runtime' for t in n.targets)
              and isinstance(n.value, ast.Call)]
assert len(wire_nodes) == 1
binder_keys = sorted(k.arg for k in wire_nodes[0].value.keywords)
assert binder_keys == sorted(c.RUNTIME_FIELDS)
report['binder_runtime_fieldnames'] = {'match': True, 'fields': binder_keys,
    'binder_executed_or_imported': False,
    'carrier_names': {'fixed': 4, 'core': 58, 'tools': 17, 'dependency_RECORD': 8, 'total': 87}}
report['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
path = OUT / 'narrow-probes.json'
with path.open('x') as stream:
    json.dump(report, stream, sort_keys=True, indent=2)
    stream.write('\n')
print(json.dumps(report, sort_keys=True))
