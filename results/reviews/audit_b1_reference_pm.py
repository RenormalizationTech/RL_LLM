"""Independent stdlib readback of frozen B1 references; no product imports."""
import hashlib
import json
import math
import struct
from pathlib import Path

ROOT = Path('artifacts/t9-cpu-recovery/b1-independent-token-reference-v1')
manifest = json.loads((ROOT / 'manifest.json').read_bytes())
rows = []
for case in manifest['cases']:
    data = {}
    for category in ('token_file', 'stats_file'):
        entry = case[category]
        raw = (ROOT / entry['path']).read_bytes()
        assert len(raw) == entry['bytes'] and hashlib.sha256(raw).hexdigest() == entry['sha256']
        size, = struct.unpack('<Q', raw[:8])
        header = json.loads(raw[8:8 + size])
        payload = raw[8 + size:]
        covered = []
        for name, metadata in header.items():
            start, end = metadata['data_offsets']
            covered.append((start, end))
            values = tuple(v[0] for v in struct.iter_unpack('<q' if metadata['dtype'] == 'I64' else '<f', payload[start:end]))
            count = math.prod(metadata['shape'])
            assert len(values) == count
            data[name] = values
        cursor = 0
        for start, end in sorted(covered):
            assert start == cursor and end > start
            cursor = end
        assert cursor == len(payload)
    b, p, c = (case[key] for key in ('B', 'P', 'C'))
    valid = b in (4, 8) and 1 <= p <= 2048 and 1 <= c <= 8
    valid &= all(0 <= x <= 100 for key in ('prompt_ids', 'completion_ids') for x in data[key])
    valid &= all(x in (0, 1) for key in ('prompt_mask', 'completion_mask') for x in data[key])
    projections = []
    for i in range(b):
        ids = data['completion_ids'][i*c:(i+1)*c]
        mask = data['completion_mask'][i*c:(i+1)*c]
        stop = ids.index(1) + 1 if 1 in ids else c
        if 1 not in ids and c != 8:
            valid = False
        valid &= all(x == 0 for x in ids[stop:])
        valid &= mask == (1,) * stop + (0,) * (c-stop)
        projections.append(''.join(chr([9, 10, 13, *range(32, 127)][x-3]) for x in ids[:stop] if 3 <= x <= 100))
        for key in ('old_per_token_logps', 'ref_per_token_logps'):
            values = data[key][i*c:(i+1)*c]
            valid &= all(math.isfinite(x) and x <= 1e-6 and (mask[j] != 0 or x == 0) for j, x in enumerate(values))
    expected = case['expected']['admitted_under_new2048_context']
    assert bool(valid) is expected, case['case_id']
    if valid:
        assert projections == case['expected']['raw_ascii'], case['case_id']
    rows.append({'case_id': case['case_id'], 'admitted': bool(valid)})
result = {'schema_version': 1, 'decision': 'independent_raw_reference_readback_matches_18_literal_cases', 'cases': rows, 'admitted': sum(x['admitted'] for x in rows), 'native_or_product_imports': False, 'context_profile_binding_unassessed': True, 'implementation_acceptance': False}
output = Path('results/reviews/t9_cpu_b1_reference_pm_readback.json')
with output.open('x') as handle:
    json.dump(result, handle, sort_keys=True, indent=2)
    handle.write('\n')
print(json.dumps({'cases': len(rows), 'admitted': result['admitted'], 'status': 'passed'}))
