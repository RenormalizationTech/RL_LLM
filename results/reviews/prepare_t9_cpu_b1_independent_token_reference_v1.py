"""Independent literal B1 token/stat bytes. Stdlib only; no product imports."""
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path('/home/angkunwu/Documents/RL_LLM')
OUT = ROOT / 'artifacts/t9-cpu-recovery/b1-independent-token-reference-v1'
SUMMARY = ROOT / 'results/reviews/t9_cpu_b1_independent_token_reference_v1.json'
ALPHABET = tuple(chr(x) for x in (9, 10, 13, *range(32, 127)))
CAP = 8

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def ref(raw):
    return dict(bytes=len(raw), sha256=sha(raw))

def save(name, raw):
    assert type(raw) is bytes and 0 < len(raw) <= 1048576
    with (OUT / name).open('xb') as f:
        f.write(raw)
    return ref(raw)

def wire(tensors):
    header = {}
    data = bytearray()
    semantics = []
    for name, dtype, shape, payload in sorted(tensors):
        assert dtype in ('I64', 'F32') and all(type(d) is int and d > 0 for d in shape)
        elements = 1
        for d in shape:
            elements *= d
        assert len(payload) == elements * (8 if dtype == 'I64' else 4)
        start = len(data)
        data.extend(payload)
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
        semantics.append(dict(name=name, dtype=dtype, shape=shape, data_sha256=sha(payload)))
    encoded = canonical(header)
    encoded += b' ' * (-len(encoded) % 8)
    raw = struct.pack('<Q', len(encoded)) + encoded + data
    # Independent framing/readback of these literal bytes, not a product parser.
    width = struct.unpack('<Q', raw[:8])[0]
    assert width % 8 == 0 and json.loads(raw[8:8 + width]) == header
    end = 0
    for name, dtype, shape, payload in sorted(tensors):
        a, b = header[name]['data_offsets']
        assert a == end and raw[8 + width + a:8 + width + b] == payload
        end = b
    assert 8 + width + end == len(raw)
    return raw, dict(records=semantics, canonical_manifest_sha256=sha(canonical(semantics)), tensor_semantic_sha256=sha(b't9cpu-tensor-semantic-v1\0' + canonical(semantics)))

def pack_i64(rows):
    return b''.join(struct.pack('<q', x) for row in rows for x in row)

BASE_ROWS = (
    (39, 1, 0, 0, 0, 0, 0, 0),
    (0, 2, 40, 1, 0, 0, 0, 0),
    (41, 0, 2, 42, 43, 44, 45, 46),
    (1, 0, 0, 0, 0, 0, 0, 0),
)
BASE_MASKS = (
    (1, 1, 0, 0, 0, 0, 0, 0),
    (1, 1, 1, 1, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1, 1, 1),
    (1, 0, 0, 0, 0, 0, 0, 0),
)
BASE_RAW = ('A', 'B', 'CDEFGH', '')


def literal_case(case_id, B, P, mutation=None, expected_error=None):
    C = 3 if mutation == 'short_no_eos' else 8
    ids = [list(BASE_ROWS[i % 4][:C]) for i in range(B)]
    masks = [list(BASE_MASKS[i % 4][:C]) for i in range(B)]
    expected_raw = [BASE_RAW[i % 4] for i in range(B)]
    effective = [list(BASE_ROWS[i % 4][:sum(BASE_MASKS[i % 4])]) for i in range(B)]
    term = ['length' if i % 4 == 2 else 'eos' for i in range(B)]
    if mutation == 'bad_tail': ids[0][3] = 40
    elif mutation == 'extra_eos_tail': ids[0][3] = 1
    elif mutation == 'short_no_eos': ids[0] = [39, 40, 41]; masks[0] = [1, 1, 1]
    elif mutation == 'bad_mask': masks[0][3] = 1
    elif mutation == 'invisible_length':
        ids[0] = [0, 2] * 4; masks[0] = [1] * 8
        expected_raw[0] = ''; effective[0] = list(ids[0]); term[0] = 'length'
    elif mutation == 'bad_vocab': ids[0][0] = 101
    prompt_ids, prompt_masks = [], []
    for i in range(B):
        pad = i % 4
        prompt_ids.append([0] * pad + [39 + i % 4] * (P - pad))
        prompt_masks.append([0] * pad + [1] * (P - pad))
    token_tensors = [(name, 'I64', [B, P if name.startswith('prompt') else C], pack_i64(rows)) for name, rows in [('prompt_ids',prompt_ids),('prompt_mask',prompt_masks),('completion_ids',ids),('completion_mask',masks)]]
    stat_tensors = []
    stats_rows = {}
    for name, offset in [('old_per_token_logps', 0), ('ref_per_token_logps', 1)]:
        rows = []
        for i in range(B):
            # Expected stats have literal zero outside the LITERAL correct mask.
            row = [(-(i + 1) / 8 - j / 16 - offset / 16) if BASE_MASKS[i % 4][j] else 0.0 for j in range(C)]
            rows.append(row)
        if mutation == 'masked_stat' and offset == 0: rows[0][2] = -0.125
        payload = b''.join(struct.pack('<f', v) for row in rows for v in row)
        if mutation == 'nan_stat' and offset == 0:
            payload = struct.pack('<I', 0x7FC00000) + payload[4:]
        stats_rows[name] = rows
        stat_tensors.append((name, 'F32', [B, C], payload))
    token_raw, token_semantic = wire(token_tensors)
    stats_raw, stats_semantic = wire(stat_tensors)
    # Logical checks use literal row meaning, not native tokenizer or validators.
    failures = []
    if P > 2048: failures.append('prompt_bound')
    for i, row in enumerate(ids):
        if any(type(t) is not int or not 0 <= t <= 100 for t in row): failures.append('token_range'); continue
        if 1 in row:
            end = row.index(1) + 1
            if any(t != 0 for t in row[end:]): failures.append('post_eos_tail'); continue
        else:
            if len(row) != 8: failures.append('incomplete_generation'); continue
            end = len(row)
        if masks[i] != [int(j < end) for j in range(C)]: failures.append('completion_mask'); continue
        if expected_error is None:
            assert row[:end] == effective[i]
            decoded = ''.join(ALPHABET[t - 3] for t in row[:end] if t >= 3)
            assert decoded == expected_raw[i]
    if mutation == 'masked_stat': failures.append('masked_stat_nonzero')
    if mutation == 'nan_stat': failures.append('stat_nonfinite')
    assert (not failures) if expected_error is None else expected_error in failures
    return dict(case_id=case_id, B=B, P=P, C=C, mode='sampled_literal_token_bytes', external_context_sha256=None, external_wholeprofile_sha256=None,
        token_file=dict(path=case_id+'.tokens.safetensors', **save(case_id+'.tokens.safetensors',token_raw), semantic=token_semantic),
        stats_file=dict(path=case_id+'.stats.safetensors', **save(case_id+'.stats.safetensors',stats_raw), semantic=stats_semantic),
        expected=dict(admitted_under_new2048_context=expected_error is None, failure=expected_error, observed_literal_failures=failures,
            prompt_recipe='row i: i%4 left PAD0 with mask0, then repeated token39+i%4 with mask1 up to P',
            rectangular_ids=ids, completion_masks=masks,
            effective_ids=effective if expected_error is None else None,
            raw_ascii=expected_raw if expected_error is None else None,
            termination=term if expected_error is None else None,
            truncated=[v=='length' for v in term] if expected_error is None else None,
            stats_recipe='active(i,j)=-(i+1)/8-j/16, reference subtract1/16; exact positive0 in inactive literal mask slots; all values binary-exactF32 except explicit negative fixture'))


def main():
    assert not SUMMARY.exists() and not OUT.exists()
    assert not any(n.split('.')[0] in {'cmt_rl','cmt_verifier','torch','numpy','transformers','trl','safetensors','tokenizers'} for n in sys.modules)
    OUT.mkdir()
    script_raw = Path(__file__).read_bytes()
    script_ref = save('prepare_reference.py',script_raw)
    cases = []
    for B in (4,8):
        for P in (1024,1025,1618,2048): cases.append(literal_case(f'b{B}-p{P}',B,P))
        cases.append(literal_case(f'b{B}-p2049-reject',B,2049,expected_error='prompt_bound'))
    for kind, error in [('invisible_length',None),('bad_tail','post_eos_tail'),('extra_eos_tail','post_eos_tail'),('short_no_eos','incomplete_generation'),('bad_mask','completion_mask'),('masked_stat','masked_stat_nonzero'),('nan_stat','stat_nonfinite'),('bad_vocab','token_range')]:
        cases.append(literal_case('edge-'+kind,4,16,kind,error))
    manifest=dict(schema_version=1,protocol='independent-b1-literal-token-reference-v1', scope='Pure literal bytes; not PublicTask/problem/model outputs or accepted old1024/newprofile authority.',encoding='SafeTensors: little-endian unsigned64 header byte count; UTF8 sorted compact descriptor JSON padded with spaces to multiple8; contiguous little-endian I64/F32 data; no metadata.',semantic_projection='Sort tensors by name; records{name,dtype,shape,data_sha256}; canonicalASCII JSON. Provide raw manifestSHA and SHA256(t9cpu-tensor-semantic-v1 + NUL + manifestbytes). No context/profile assumption.',script=script_ref,cases=cases)
    manifest_raw=canonical(manifest);save('manifest.json',manifest_raw)
    files={p.name:ref(p.read_bytes()) for p in sorted(OUT.iterdir())}
    total=sum(v['bytes'] for v in files.values());assert len(cases)==18 and total<=8*1024*1024
    summary=dict(schema_version=1,status='independent_literal_reference_frozen',root=str(OUT.relative_to(ROOT)),script_sha256=sha(script_raw),manifest_ref=ref(manifest_raw),files=files,fixture_count=len(cases),admitted_count=sum(c['expected']['admitted_under_new2048_context'] for c in cases),aggregate_bytes=total,resource_bounds=dict(file_bytes=1048576,aggregate_bytes=8388608,cases=18),unbound_context_and_profile=True,old1024qualification_claim=False,new2048product_acceptance_claim=False,native_or_core_imports=False,expected_failures={c['case_id']:c['expected']['failure'] for c in cases if c['expected']['failure']})
    with SUMMARY.open('x') as f:json.dump(summary,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(summary=str(SUMMARY),cases=len(cases),aggregate_bytes=total,summary_sha256=sha(SUMMARY.read_bytes()))))

if __name__=='__main__':main()
