"""Pure guard probes only; NOT a semantic proof or a full valid integration output."""
import importlib.util,json
from pathlib import Path
path=Path('results/reviews/consume_s2d_actual_pm_v1.py')
spec=importlib.util.spec_from_file_location('s2d_science_consumer',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
required=['invocation.json','joint.json','plan.json','execution.json','input.json','outcome.json','result.json','COMPLETE']
record=dict(schema_version=1,protocol='fixture-s2d-actual-child-v1',gate_ref={},output_identity={},artifact_refs={},source_sha256={},calls={},rlimits={},reuse_rejected=True,elapsed_ns=1,scope='software_fixture_only_no_training_or_GPU')
rows=[]
for version in [2,True,1.0]:
 record['schema_version']=version
 files={name:b'{}'for name in required};files['result.json']=json.dumps(record).encode()
 try:m.validate(files,b'{}',{},b'{}',{})
 except ValueError as e:rows.append(dict(version=version,first_failure=str(e)))
assert rows[0]['first_failure']=='result_protocol'
assert rows[1]['first_failure']==rows[2]['first_failure']=='gate_ref'
counts=dict(m.EXPECTED_CALLS);counts['actual_solve']=True
assert counts==m.EXPECTED_CALLS and m.canonical(counts)!=m.canonical(m.EXPECTED_CALLS)
print(json.dumps({'scope':'synthetic prefix/guard-only; no full acceptance, no actual calls or fabricated live proof claims','version_guards':rows,'bool_count_matches_python_dict_equality':True,'canonical_typed_bytes_differ':True},sort_keys=True,indent=2))
