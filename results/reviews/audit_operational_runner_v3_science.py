"""Pure metadata negatives; no solver/core/C1 import or operational launch."""
import copy
import hashlib
import importlib.abc
import json
import sys
import tempfile
import time
from pathlib import Path
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'cmt_rl','cmt_verifier','torch','numpy','trl','transformers','peft'}:
            raise RuntimeError('forbidden import: '+fullname)
sys.meta_path.insert(0,Block())
from tools.judge_fixture_solver import run_abstract as r

base = r.ROOT / 'artifacts/judge-fixtures/s2c/zero-min-reference-v1'
with tempfile.TemporaryDirectory() as tmp:
    output, control = r.Directory(Path(tmp)/'output'), r.Directory(Path(tmp)/'control')
    try:
        invocation = control.write('invocation.json', b'{"test":"metadata_only"}', 65536)
        (output.path/'child.log').write_bytes(b'')
        raw_input = (base/'input.canonical.json').read_bytes()
        output.write('input.json', raw_input, r.LIMITS['input_bytes'])
        proofs=[]
        for i,kind in enumerate(('local','family','summary')):
            raw=(base/(kind+'.canonical.json')).read_bytes();name=f'proof-{i}.json'
            proofs.append(dict(kind=kind,name=name,**output.write(name,raw,r.LIMITS['proof_bytes']),packet_sha256=r.H(kind,raw)))
        summary_raw=(base/'summary.canonical.json').read_bytes()
        context=dict(input_ref=r.ref(raw_input),case='zero',acceptance_sha256='a'*64,core_pins={},expected_summary=json.loads(summary_raw),expected_summary_raw=summary_raw,gate=dict(source_sha256={p:hashlib.sha256((r.ROOT/p).read_bytes()).hexdigest() for p in r.SOURCES},cases={'zero':dict(input_domain_sha256=r.H('input',raw_input),expected_proofs=[{k:p[k] for k in ('kind','bytes','sha256','packet_sha256')} for p in proofs])}))
        observation=dict(child_pid=123,child_exit=0,parent_reason=None,direct_child_reaped=True,owned_group_cleanup=False)
        body=dict(schema_version=1,protocol='fixture-s2c-child-result-v1',invocation_ref=invocation,solver_state=context['expected_summary']['state'],checker_state=context['expected_summary']['state'],verified_input_sha256=r.H('input',raw_input),proofs=proofs,operational_stop=None,failure_reason=None,effective_limits=dict(CPU=[120,120],AS=[536870912]*2,FSIZE=[16777216]*2),process=dict(pid=123,group=123,session=123),installed_core_sha256={},tool_source_sha256=context['gate']['source_sha256'],elapsed_ns=1)
        r.validate_result(body,context,invocation,observation,output)
        result_ref=output.write('child-result.json',r.C(body),65536)
        started=time.monotonic()
        receipt=r.publish_outcome(context,invocation,observation,output,control,started,body,result_ref)
        original=json.loads(control.read('outcome.json',65536))
        elapsed=int((time.monotonic()-started)*1e9)+1000000
        inventory={}
        for scope,directory in [('output',output),('control',control)]:
            for name,reference in directory.inventory().items():
                if scope+'/'+name!='control/outcome.json': inventory[scope+'/'+name]=reference
        def qualify(candidate, trusted_inventory=None):
            raw=r.C(candidate)
            status=r.C(dict(schema_version=1,protocol='fixture-s2c-parent-publication-v1',receipt_ref=r.ref(raw),execution_disposition='completed',total_artifact_bytes=sum(v['bytes'] for v in candidate['inventory'].values())+len(raw),post_publication_elapsed_ns=receipt['post_publication_elapsed_ns']))
            try:
                r.validate_completed_publication(raw,status,0,elapsed,context,invocation,output.identity,inventory if trusted_inventory is None else trusted_inventory)
                return {'accepted':True}
            except (ValueError,TypeError,KeyError) as exc:
                return {'accepted':False,'exception':type(exc).__name__,'reason':str(exc)}
        results={'valid_baseline':qualify(original),'mutations':{}}
        changes={
            'child_pid_null':{'child_pid':None},
            'output_identity_null':{'output_identity':None},
            'cleanup_nonboolean':{'owned_group_cleanup':'not-a-boolean'},
            'child_result_ref_null':{'child_result_ref':None},
            'empty_inventory':{'inventory':{},'prior_artifact_bytes':0},
            'proof_refs_replaced':{'inventory':{k:({'bytes':1,'sha256':'f'*64} if k.startswith('output/proof-') else v) for k,v in original['inventory'].items()}},
        }
        for name,change in changes.items():
            candidate=copy.deepcopy(original);candidate.update(change)
            candidate['prior_artifact_bytes']=sum(v['bytes'] for v in candidate['inventory'].values())
            results['mutations'][name]=qualify(candidate)
        assert results['valid_baseline']['accepted']
        assert all(not v['accepted'] for v in results['mutations'].values())
        results['malformed_inventory_even_if_supplied_as_independent']={}
        for name in ('empty_inventory','proof_refs_replaced'):
            candidate=copy.deepcopy(original);candidate.update(changes[name]);candidate['prior_artifact_bytes']=sum(v['bytes'] for v in candidate['inventory'].values())
            results['malformed_inventory_even_if_supplied_as_independent'][name]=qualify(candidate,candidate['inventory'])
            assert not results['malformed_inventory_even_if_supplied_as_independent'][name]['accepted']
        results['no_core_or_native_imports']=not any(n in sys.modules for n in ('cmt_rl','cmt_verifier','torch','numpy'))
        dest=r.ROOT/'artifacts/judge-fixtures/s2c/operational-science-closure-v3-probes.json'
        with dest.open('x') as handle: json.dump(results,handle,indent=2,sort_keys=True);handle.write('\n')
        print(json.dumps(results,indent=2,sort_keys=True))
    finally:
        output.close();control.close()
