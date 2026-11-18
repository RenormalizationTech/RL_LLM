import builtins,json,sys
from pathlib import Path
from unittest.mock import patch
from cmt_rl import fixture_plan as p
from cmt_rl import fixture_plan_contracts as c
from pydantic import ValidationError
raw=Path('data/manifests/judge_role_inventory_v1.json').read_bytes()
ref=json.loads(Path('results/reviews/judge_fixture_s2a_metadata_reference.json').read_bytes())
expected=json.dumps(ref['expected_plan'],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
sources=c.PlannerSourceClaim(version='fixture-metadata-planner-source-v1',attestation='caller_provided_provenance_not_authorization',fixture_plan_contracts_sha256='1'*64,fixture_plan_sha256='2'*64)
checks=[]
def rejects(name,fn):
 try:fn()
 except (c.MetadataContractError,ValidationError):checks.append(name)
 else:raise AssertionError(name+' accepted')
def noio(*a,**k):raise AssertionError('Product filesystem I/O')
with patch.object(builtins,'open',noio),patch.object(Path,'open',noio):
 snapshot=p.load_inventory(raw,expected_file_sha256=c.REVIEW_PINS['inventory_file_sha256'])
 plan=p.plan_from_inventory(snapshot,planner_sources=sources)
 assert plan.plan_sha256==ref['expected_plan']['plan_sha256'];checks.append('fullgolden')
 assert p.dump_plan(plan,snapshot,expected_planner_sources=sources)==expected;checks.append('exactcanonical')
 assert p.load_plan(expected,snapshot,expected_plan_sha256=plan.plan_sha256,expected_planner_sources=sources)==plan;checks.append('roundtrip')
 rejects('rawsnapshotforgery',lambda:p.plan_from_inventory(snapshot.model_copy(update={'raw_json':b'{}'}),planner_sources=sources))
 rejects('relaxedclassvalidation',lambda:c.FixturePlan.model_validate_json(expected,strict=False))
 rejects('duplicatekeys',lambda:p.load_plan(expected.replace(b'"body":{',b'"body":{"schema_version":1,',1),snapshot,expected_plan_sha256=plan.plan_sha256,expected_planner_sources=sources))
 badbody=plan.body.model_copy(update={'production_access_authorized':True})
 rejects('copiedaccessflag',lambda:p.dump_plan(plan.model_copy(update={'body':badbody}),snapshot,expected_planner_sources=sources))
 rp=plan.body.roles.judge_rubric_tuning;index=next(i for i,g in enumerate(rp.groups) if g.repeat_base)
 groups=list(rp.groups);groups[index]=groups[index].model_copy(update={'repeat_base':False})
 roles=plan.body.roles.model_copy(update={'judge_rubric_tuning':rp.model_copy(update={'groups':tuple(groups)})})
 bad=plan.model_copy(update={'body':plan.body.model_copy(update={'roles':roles})})
 rejects('copiedrepeatflag',lambda:p.dump_plan(bad,snapshot,expected_planner_sources=sources))
 rejects('expectedsourcepin',lambda:p.load_plan(expected,snapshot,expected_plan_sha256=plan.plan_sha256,expected_planner_sources=sources.model_copy(update={'fixture_plan_sha256':'3'*64})))
 wrong=expected.replace(b'"source_groups":50',b'"source_groups":50.0')
 rejects('floatfixedcount',lambda:c.FixturePlan.model_validate_json(wrong))
 wrong=expected.replace(b'"schema_version":1',b'"schema_version":true',1)
 rejects('boolversion',lambda:c.FixturePlan.model_validate_json(wrong))
assert not any(x.startswith('cmt_verifier') or x.startswith('cmt_rl.private_') or x.startswith('cmt_rl.dataset_') for x in sys.modules)
print(json.dumps(dict(status='passed',checks=checks,forbidden_transitive_imports=False,filesystem_traps=True,module=p.__file__)))
