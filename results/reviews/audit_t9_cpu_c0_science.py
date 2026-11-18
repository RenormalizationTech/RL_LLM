"""Read-only C0 evidence audit; stdlib plus accepted pure byte validators, no native imports."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.t9_cpu_recovery.leaf_contracts import named_layout
from tools.t9_cpu_recovery.safetensors_bytes import validate_safetensors_bytes
from tools.t9_cpu_recovery.state_bytes import FrozenStateContext, validate_state_bytes


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canon(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def load(p):
    return json.loads((ROOT / p).read_bytes())


def main():
    gp = 'results/reviews/t9_cpu_c0_execution_approval.json'
    gate = load(gp)
    for p, h in gate['input_sha256'].items():
        assert sha((ROOT / p).read_bytes()) == h, p
    assert len(gate['input_sha256']) == 86
    assert sha((ROOT / gate['source']).read_bytes()) == gate['source_sha256']
    assert sha((ROOT / gate['supervisor']).read_bytes()) == gate['supervisor_sha256']
    assert sha((ROOT / 'artifacts/t9-cpu-recovery/c0-execution-candidate-v3.json').read_bytes()) == gate['candidate_sha256']
    site = ROOT / '.venv-t9-cpu-recovery/lib/python3.13/site-packages'
    env = load('results/reviews/t9_cpu_environment_preparation.json')
    for p, h in (env['source_matches_pinned_CPU_probe'] | gate['Qwen_source_sha256']).items():
        assert sha((site / p).read_bytes()) == h, p
    out = ROOT / 'artifacts/t9-cpu-recovery/native-layouts-v1'
    sup = load('artifacts/t9-cpu-recovery/c0-supervision-v1.json')
    report = json.loads((out / 'report.json').read_bytes())
    inv = load('artifacts/t9-cpu-recovery/c0-invocation-v1.json')
    assert inv['gate_sha256'] == sup['gate_sha256'] == report['execution_approval_sha256'] == sha((ROOT / gp).read_bytes())
    assert inv['attempt'] == sup['attempts'] == 1
    assert sup['status'] == 'passed' and sup['child_exit'] == 0 and sup['child_reaped'] and sup['reason'] is None
    assert report['source_sha256'] == gate['source_sha256'] and sup['supervisor_sha256'] == gate['supervisor_sha256']
    assert set(p.name for p in out.iterdir()) == set(sup['inventory'])
    for n, ref in sup['inventory'].items():
        p = out / n
        assert p.is_file() and not p.is_symlink()
        assert {'bytes': len(p.read_bytes()), 'sha256': sha(p.read_bytes())} == ref, n
    assert len(sup['inventory']) == 26
    assert sum(v['bytes'] for v in sup['inventory'].values()) == 288760
    log = (ROOT / 'artifacts/t9-cpu-recovery/c0-native-layouts-v1.log').read_bytes()
    assert len(log) == sup['log_bytes'] == 113 and sha(log) == sup['log_sha256']
    assert sup['elapsed_seconds'] < 180 and report['wall_seconds'] < sup['elapsed_seconds']
    assert sum(v['bytes'] for v in sup['inventory'].values()) + len(log) + len(canon(sup)) + len(canon(inv)) < 16777216
    assert report['versions'] == env['distribution_versions']
    assert report['versions']['torch'] == '2.9.1+cpu'
    assert report['seeds'] == gate['seeds'] == {'model': 20261130, 'training': 20261201, 'sampler': 20261202}
    assert report['threads'] == 1 and report['GPU_initialized'] is False and report['attention'] == 'eager'
    assert report['base_frozen_all_steps'] is True
    diag = [json.loads(s) for s in report['diagnostic_records_json']]
    tensors = {}
    for entry in report['tensor_files']:
        n = entry['file']; raw = (out / n).read_bytes()
        role = 'base' if n == 'probe-base.safetensors' else ('adapter' if '-adapter-' in n else 'optimizer')
        step = None if role != 'optimizer' else int(n.split('step')[1].split('.')[0])
        val = validate_safetensors_bytes(raw, entry['ref'], named_layout(role, logical_step=step))
        assert val.semantic_sha256 == entry['semantic_sha256'] and val.layout_sha256 == entry['layout_sha256']
        headerlen = struct.unpack('<Q', raw[:8])[0]; header = json.loads(raw[8:8+headerlen]); data = raw[8+headerlen:]
        decoded = {}; sem = []
        for k, t in sorted(header.items()):
            a,b = t['data_offsets']; payload = data[a:b]
            assert t['dtype'] == 'F32' and len(payload) == 4 * math.prod(t['shape'])
            values = [v[0] for v in struct.iter_unpack('<f', payload)]
            assert all(math.isfinite(x) for x in values)
            if k.startswith('step::'): assert values == [float(step)]
            if k.startswith('exp_avg_sq::'): assert all(x >= 0 for x in values)
            decoded[k] = payload
            sem.append(dict(name=k,dtype=t['dtype'],shape=t['shape'],data_sha256=sha(payload)))
        assert sha(b't9cpu-tensor-semantic-v1\0'+canon(sem)) == entry['semantic_sha256']
        assert len(header) == entry['tensor_count']
        meta = [d for d in diag if d['label'] == 'native_tensor_metadata' and d['filename'] == n]
        assert len(meta) == 1
        assert meta[0]['tensors'] == {k: dict(shape=v['shape'],dtype='torch.float32',device='cpu') for k,v in header.items()}
        tensors[n] = decoded
    assert len(tensors) == 9
    base = tensors['probe-base.safetensors']
    assert base['lm_head.weight'] == base['model.embed_tokens.weight']
    assert not tensors['probe-optimizer-step0.safetensors']
    for step in (1,2,3):
        prev = tensors[f'probe-adapter-step{step-1}.safetensors']; now = tensors[f'probe-adapter-step{step}.safetensors']
        assert any(now[k] != prev[k] for k in now)
    lr = .003
    for step in range(4):
        cursor = json.loads((out / f'probe-cursor-step{step}.json').read_bytes())
        ctx = FrozenStateContext('t9cpu-state-context-v1',step,canon(cursor),5056,5056)
        for kind in ('optimizer','scheduler','rng','cursor'):
            n = f'probe-{kind}-step{step}.json'; raw = (out / n).read_bytes()
            val = validate_state_bytes(raw, report['state_files'][n], kind, ctx)
            assert val.runtime_compatibility_unassessed and not val.restore_authorized
        native = report['native_keys'][step]
        assert native['step'] == step and native['optimizer_lr_hex'] == lr.hex()
        assert native['torch_rng_bytes'] == native['sampler_rng_bytes'] == 5056
        for d in diag:
            if d.get('step') == step and 'observed_keys' in d:
                assert d['observed_keys'] == d['expected_keys']
            if d.get('step') == step and d['label'] == 'native_parameter_order':
                assert d['expected'] == d['observed']
        opt = json.loads((out/f'probe-optimizer-step{step}.json').read_bytes())
        sch = json.loads((out/f'probe-scheduler-step{step}.json').read_bytes())
        assert opt['group']['lr_hex'] == sch['_last_lr_hex'][0] == lr.hex()
        assert sch['last_epoch'] == step and sch['_step_count'] == step+1
        lr *= .8
    assert len(report['state_files']) == 16
    assert all(math.isfinite(v) for v in report['ordinary_CE_losses']) and len(report['ordinary_CE_losses']) == 3
    assert not any(m in sys.modules for m in ('torch','numpy','transformers','peft','safetensors'))
    return dict(status='passed',input_pins=86,tensor_files=9,state_files=16,total_files=26,output_bytes=288760,complete_artifact_bytes=292515,
                gate_sha256=sha((ROOT/gp).read_bytes()),report_sha256=sha((out/'report.json').read_bytes()),
                supervision_sha256=sha((ROOT/'artifacts/t9-cpu-recovery/c0-supervision-v1.json').read_bytes()),
                child_seconds=report['wall_seconds'],supervisor_seconds=sup['elapsed_seconds'],native_imports=False,
                raw_tensor_semantics_independently_recomputed=True,adapter_changes_each_step=True)

if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True, indent=2))
