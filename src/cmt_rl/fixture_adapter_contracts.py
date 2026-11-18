"""Closed software-only adapter packets. Serialized records grant no live authority."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from math import gcd
from typing import Annotated, Any, ClassVar, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    PlainSerializer,
    PrivateAttr,
    model_validator,
)

from cmt_rl.private_rubric_contracts import VerifiedTruth
from cmt_verifier.contracts import StrictRecord, VersionOne

SPEC_SHA256 = "8dc62df4a5240861d84ba75c70befe448ddde7d47cc61ab443ee8ff3583ee0f1"
SPEC_BYTES = (
    b'{"API_contract":{"cases":"Exact immutable tuple of seven SoftwareCaseInput o'
    b"wned carriers. No dict/lazy iterable coercion. Raw claims compared against a"
    b'ccepted binding allowlist before catalog work.","consume_errors":"Invalid/fo'
    b"reign/copied/PID-mismatched/already-burned/reentrant handle or malformed/sta"
    b"le expected_execution_sha256 raises bounded AdapterContractError (ValueError"
    b" subtype) before extra solver/check work. After valid atomic burn, authority"
    b" recheck failure returns input_integrity_error AdapterOutcome with actual pr"
    b"epared identities and zero-call observation; handle remains burned. Correctl"
    b"y formed cases that fail preparation return PreparationFailure, not undefine"
    b'd AdapterFailure.","consume_signature":"solve_checked_software(prepared, *, '
    b'expected_execution_sha256) -> AdapterOutcome","expected_source_sha256":"Requ'
    b"ired exact sorted immutable tuple of68 exact(str,lower64hex) pairs. Keys exa"
    b"ctly accepted66 source paths plus fixture_adapter.py and fixture_adapter_con"
    b"tracts.py. Values for66 exactly normative accepted baseline; new2 are nonemp"
    b"ty strict externally reviewed hashes, never embedded source-selfhash values."
    b" Reject duplicate/unknown/missing keys, unsorted tuples, bool/path objects/m"
    b"aps, malformed values and contradictory merges. Copy once before authority/v"
    b"alidate_pool, then bind exact map into ExecutionBinding/private handle. No I"
    b"/O scanning; this is a declared trusted pin context, NOT proof of installed "
    b"file contents. PM source/snapshot/wheel/installed hash audits independently "
    b'establish equality at source/execution gates.","external_pins":"Other expect'
    b"ed spec hashes are required strict lower64hex values exactly matching frozen"
    b" pins and this normative adapter spec. Invalid source pin =>PreparationFailu"
    b"re preflight/input_integrity_error/invalid_source_pin with no grade/solve/ch"
    b"eck. Invalid other spec pin =>invalid_spec_pin. Missing/unknown Python keywo"
    b"rd arguments raise normal Python TypeError before function work. Never fill "
    b'missing pins or merge overriding values.","prepare_signature":"prepare_softw'
    b"are_graph(cases, *, expected_s2b_spec_sha256, expected_s2c_spec_sha256, expe"
    b"cted_adapter_spec_sha256, expected_source_sha256, rubric) -> PreparedSoftwar"
    b'eGraph | PreparationFailure","rubric":"Required exact accepted cmt_rl.privat'
    b"e_rubric_contracts.RubricSpec, revalidated and privately owned through its a"
    b"ccepted strict contract. No invented FrozenRubricSpec class and no default g"
    b'uessed rubric. Rubric digest must match all accepted pool annotations."},"FA'
    b'MILIES":["p1","sw","normal_order"],"SLOTS":["exact","equivalent","critical",'
    b'"base_control","panel_p1_75","panel_sw_25","panel_sw_50"],"acceptance_requir'
    b'ements":{"actual_reference_minimum":"Full coordinate/predicate/eligibility/t'
    b"ier/rejection and admitted-byte mapping checks across1183 positions; at leas"
    b"t key literal row cases independently reconstructed; canonical physical alia"
    b"s mapping and HP exclusion; exact stable/execution projection mutations. No "
    b'need to add physical inputs.","engineering_failure_vectors":"Before source g'
    b"ate freeze literal mock-result expectation vectors for typed empty operation"
    b"al EarlyFailure, typed empty integrity EarlyFailure, empty claimed feasible/"
    b"infeasible, nonempty operational summary, checker operational stop and check"
    b"er explicit rejection. Assert calls/start flags/nullability/counts/selection"
    b"; no actual solver required. External pin mutation/refusal cases before new "
    b'grading also required.","frozen_failures":"Finite early-failure schema/nulla'
    b"bility tests; one unavailable in validation position j retains checked prefi"
    b"x and not_checked suffix, original raws unchanged; authority-invalid, malfor"
    b"med capture and one-shot/reentrant negative fixtures. No actual certificatio"
    b'n or calls in this design preparation.","remaining_actual_reference":"BEFORE'
    b" source gate/freeze, independently derive actual seven GroupCommitments, ful"
    b"l JointPoolCommitment, fixed AdapterPlan and exact five-primary canonical S2"
    b"c Input bytes/domain hash from all seven existing manual anchors and frozen "
    b"actual49 complete catalog artifacts, using pure byte readback if available. "
    b"Otherwise retain this as a pending gate needing explicitly approved bounded "
    b"fixture capture. No product constructor as oracle. Toy metadata does NOT sat"
    b'isfy this gate.","syntax_vectors":"Separate toy packets below are canonical/'
    b"hash tests only. They cannot establish software input authority, actual cata"
    b'log semantics, feasible allocation or an actual prepared handle."},"accepted'
    b'_baseline_source_sha256":{"src/cmt_rl/__init__.py":"9a2aeb23ad8eb39ca02f18e4'
    b'459cc653ddf830106682d099497a7a272190c0f0","src/cmt_rl/_private_truth_worker_'
    b'entry.py":"ed10aae4433df0ea71a5cdb99488824d984c71be3d78afba7830be7f52b6038b"'
    b',"src/cmt_rl/config.py":"20267c5f0e6d8e605f3a2910d8f205aa834e8576c9bfb7dbb7d'
    b'f5a47525451d9","src/cmt_rl/dataset_build.py":"94f9698c1d4367211e12abb49dcfda'
    b'239bfad07259ef20f2a26f533af3d22cb0","src/cmt_rl/dataset_exclusions.py":"0273'
    b'fc52ad19eee8bc84619339312e813c017e1cb5bf011068fcdb98390dbd71","src/cmt_rl/da'
    b'taset_identity.py":"90ea6abd11d2fbf92268e278bf82c930c245e02e8d669bd32e0f2738'
    b'ea466228","src/cmt_rl/dataset_io.py":"a435775605c82448e4989425f9b6779a02ffb3'
    b'4f61bab9cb568d5deaf28c8f2d","src/cmt_rl/dataset_keys.py":"f4914abc2e70281b40'
    b'11b9f8bb60262669e542b3d2918c1e202c497af093ce51","src/cmt_rl/dataset_pool.py"'
    b':"e85668f665815db7884a979f5b361ac38d8d42f428a368ee4a1b2e59e327101c","src/cmt'
    b'_rl/dataset_protocol.py":"753db4159d496407190b62181fce0b0ab2d572f12896290a0c'
    b'85723a2bcf96b1","src/cmt_rl/dataset_sealed.py":"e1003bcb2fd239bcf8f8f72da93c'
    b'f9acca0540fa383660448672e5fff538afdc","src/cmt_rl/dataset_sealed_freeze.py":'
    b'"2834c0fa25ef41f43b6cf32df5bd6218e9306c8695911eef876b556e1a544df6","src/cmt_'
    b'rl/dataset_sealed_protocol.py":"a32af65164118abc83c1c55465efaedd49e51b67f95d'
    b'15c48ea943f2f3d79517","src/cmt_rl/dataset_stage_a.py":"5f28e5c8cf7b8c2c4c658'
    b'5a27354d3d2171519078ae796172cc71812568eab60","src/cmt_rl/dataset_stage_b.py"'
    b':"6fb1791a99f66fe18e856c7c1cd343187e5e746edf765bd9635b5ff7e5e8d154","src/cmt'
    b'_rl/fixture_catalog.py":"38a5fae984664ee2c8c67463015683b97bbcd5db064e7377552'
    b'daed9871bd7f2","src/cmt_rl/fixture_catalog_construct.py":"74baa810abff267101'
    b'a15b0568ca7784b78f0e8fdc88006e039a9b147de3a299","src/cmt_rl/fixture_catalog_'
    b'contracts.py":"4718c4546903389932b38f0cb1324efedba0387a46de382a85c53ac1d9827'
    b'14b","src/cmt_rl/fixture_catalog_spec.py":"f99db2a8056d4ab2ce09375db5f920fc6'
    b'5c9a9b14f2864c2f46f00b7954f6008","src/cmt_rl/fixture_plan.py":"b92821e5850ab'
    b'f957985de63664f5b2352eb0e1aab6287bf836257f1b96bbac0","src/cmt_rl/fixture_pla'
    b'n_contracts.py":"70ce46c5bf2d2c96ab1ddd5dc7778b4ab9f768fce349b884713d3212e71'
    b'4bb71","src/cmt_rl/fixture_solver.py":"21ccb9d103d76abd1c02fdd0172cb32cd9d52'
    b'bdb975c223f3c4387a995d338a5","src/cmt_rl/fixture_solver_contracts.py":"0b347'
    b'049700ef5ad761bd764fe064061bc5b36a600c127217b4aeabf5a7baa36","src/cmt_rl/jud'
    b'ge_backend.py":"5fee509953778a5fb335093b1b6dcaa4abc913a234b55ed42ef6bc95cc5a'
    b'f03c","src/cmt_rl/judge_binding.py":"f67c6a207eeb8a7ce247ed34a9a4997cdc3973c'
    b'842ba687b0670bcbb3ba6bdef","src/cmt_rl/judge_cache.py":"dc927ba2279c980dc9f0'
    b'51b60515d1b98c3a8f2cf9852c0df40f5a8d0a643639","src/cmt_rl/judge_cache_contra'
    b'cts.py":"87ca46286b9f1639150423fb6d015983007a03766150a8df341e9d44721ea3b9","'
    b'src/cmt_rl/judge_contracts.py":"52a8459c483787a17ceddfab3fad9496da4a8c9f6a0d'
    b'c49da059006d184ba58b","src/cmt_rl/judge_observation_contracts.py":"03e0ef5e7'
    b'5472bfaad9894c47172ca4e84473774409674361a266dc999a14c3b","src/cmt_rl/judge_o'
    b'bservation_store.py":"69ae8f4afe76410b16f9633a519dca7a266c68b873dfdaf9c888d3'
    b'c9c1382431","src/cmt_rl/judge_observations.py":"efb913e1a813e9c1812297c85ad3'
    b'e69581177c3f9e751b217e2ea0725ab03476","src/cmt_rl/judge_request.py":"cc2fac3'
    b'abfe591ea0e00b82d21982da831cc857b93bdba7fc838327b4f504d1f","src/cmt_rl/judge'
    b'_rubric.py":"4cca44ad9b08b57c283d092ecc445a8ca500bfa5900f333e0b917ba11df64de'
    b'a","src/cmt_rl/judge_scores.py":"1cc140cf807fb48d5d72a9bf4c752de54b516c544c5'
    b'a93bc51e27854cda7ff72","src/cmt_rl/judge_store.py":"d8777d9666606faea914889f'
    b'bfd0634cf5f0e2762b038dc5834938e93041b7e8","src/cmt_rl/judge_transport.py":"6'
    b'aa156401c2cf27f53736503d6dcd72c67c50e38088f8c31a079d27c8fbfad9f","src/cmt_rl'
    b'/operator_development.py":"cc8d58510719e251b7e56da6597581cf3f10a94dd33d502c4'
    b'7baa05f7eb67140","src/cmt_rl/p1_development.py":"9176ce775936e730a0ef253c031'
    b'b7b651812f160dfb4cb296d2aafc67b4f0f29","src/cmt_rl/private_fixture_transform'
    b's.py":"be6d2ec519651db277e93889eeff8850f55a4225bd8e4cb4f14ba48108570469","sr'
    b'c/cmt_rl/private_rubric.py":"6bf8324235e60715d0848fd33e4c9bbab49b7b16f02f7b8'
    b'c56f8468f36e3e4e3","src/cmt_rl/private_rubric_contracts.py":"6844b2f49460c71'
    b'bb1865c6965e5f5830d978efb3a0a0ccb225609be3dfdaabc","src/cmt_rl/private_truth'
    b'_worker.py":"98381d4e03cb1879c9d91f93f22a0636ea0681ec8370f4788061661f4969837'
    b'6","src/cmt_rl/public_tasks.py":"be7563d02807deda7f0f6a6fdfe4319b94a4126c9e7'
    b'10a8ae8cde408598344bc","src/cmt_rl/reward_ledger.py":"8fec20ae0514f49a449af2'
    b'2737874cfdecb892fa945a27442b160b3685388b6a","src/cmt_rl/reward_ledger_contra'
    b'cts.py":"8c248f16bbc4914fefcc0085593b360bcdf30ebf4b9b3ff32bc46e2fba8c4e2c","'
    b'src/cmt_rl/reward_ledger_store.py":"03613af7b947dcb9a0217ade7d32e5bf1e548641'
    b'115cd5a556c709cd06a8dfe9","src/cmt_rl/rewards.py":"133370293f9d82d29bb590795'
    b'5ad62d128a4107230192603ba077fa6aaf3640e","src/cmt_rl/sw_development.py":"ff3'
    b'494fe09009047691bf7652d2f1f55fbec2aa8d9c53874e289800162fa97e0","src/cmt_veri'
    b'fier/__init__.py":"a9fc162a30bc4eb5b16935902cb957a724fed9753e3db02fb9a563ea3'
    b'15cff10","src/cmt_verifier/_format_worker_entry.py":"b48d96394727c99115f66c1'
    b'4054deab471b781f0bc82bb3c553e5b4ea22b1e21","src/cmt_verifier/_worker_entry.p'
    b'y":"c541a19f0c905ef9a86ee7e5b3ac96a2f1dd2d051ee797ca883b80b1b80613d1","src/c'
    b'mt_verifier/contracts.py":"fb731bc1013395593160407f5d605705bdd9ccc85e1ac6dbd'
    b'ce302fd37a03fa6","src/cmt_verifier/format_contracts.py":"2fdf42b2d2642bea711'
    b'af0dbefffc39b8abca73bd5fb1a1310e03b730ad8e778","src/cmt_verifier/format_pars'
    b'e.py":"005cc80c60aa90d4a22c32d0c23fde068a5abd5931fbd42c8d4bb9a93edfb354","sr'
    b'c/cmt_verifier/format_worker.py":"0f03405f4cf74182a57aeea24bcdc95262a6d67e8b'
    b'25c150474fb279582ea467","src/cmt_verifier/operator_contracts.py":"a387287c89'
    b'855346462f3f20a4e8729e90a6760e881da5d10ed21be4d94dbf29","src/cmt_verifier/op'
    b'erator_oracle.py":"8ec0d7fc9f8d1d60062ff65d7317771070ba4de079fcbd64485b8a9c3'
    b'4a3135c","src/cmt_verifier/operators.py":"1c584526fcb4a502a17d82c4eb7a786645'
    b'4e3b06cb125e37fd5ca9eec3f2abdb","src/cmt_verifier/p1_contracts.py":"d7b0b800'
    b'43adafa3aec00590cd8e90353d29f4b557a58ac6762b28d3e75dc326","src/cmt_verifier/'
    b'p1_oracle.py":"7b3702bcfecff417c73de455fcffd158027f8fbf1e5c76bb26dc190204418'
    b'943","src/cmt_verifier/perturbation.py":"48d6d108afa414568a66801cf17b3b39951'
    b'24a439d7dcfa7948ecf01f17e9f2d","src/cmt_verifier/rational.py":"3f0ab7e3666a1'
    b'91d185e0853b050de6e3fc3a475fe92a84ab551cc08f74e3dc0","src/cmt_verifier/schri'
    b'effer_wolff.py":"f5a63dca05072b3e39bc5f5956f63de25c6f1a85c9a2c2f35710b180e0f'
    b'b7840","src/cmt_verifier/sw_contracts.py":"7454690c7d54d611ad2c8e232ad3670d7'
    b'04775d0bcea230a05c5749ee9e8d5d4","src/cmt_verifier/sw_oracle.py":"cc8670a5bd'
    b'e21d41065a0d682dc3e04faa4b6baaf7214858e4017aa1178ead72","src/cmt_verifier/wo'
    b'rker.py":"1ce5242d750ed29d773bc76d8380e3a348cbcd68815d235ffc9aa0b8c2fa7f12"}'
    b',"call_result_state_table":[{"case":"post-burn authority_recheck failure bef'
    b'ore solve invocation","checker":null,"checker_call_started":false,"delivered'
    b'_proofs":[],"failure_reason":"authority_invalid","failure_stage":"authority_'
    b'recheck","observed_delivery_count":null,"outcome_state":"input_integrity_err'
    b'or","proof_capture_complete":false,"solver":null,"solver_call_started":false'
    b'},{"case":"solver invocation started, raised before typed result","checker":'
    b'null,"checker_call_started":false,"delivered_proofs":[],"failure_reason":"in'
    b'ternal_error","failure_stage":"solver","observed_delivery_count":null,"outco'
    b'me_state":"allocation_unavailable","proof_capture_complete":false,"solver":n'
    b'ull,"solver_call_started":true},{"case":"solver returned typed result; deliv'
    b'ery validation/capture prevents checker call","checker":null,"checker_call_s'
    b'tarted":false,"delivered_proofs":"safe reached prefix only","failure_reason"'
    b':"incomplete_delivery|capture_overflow|invalid_proof","failure_stage":"proof'
    b'_capture","observed_delivery_count":"exact typed owned tuple length if cheap'
    b'ly known else null","outcome_state":"allocation_unavailable for incomplete/o'
    b'ver-bound; input_integrity_error for malformed refs/semantics","proof_captur'
    b'e_complete":"true only for actual entire safely captured list","solver":"act'
    b'ual returned SolverObservation","solver_call_started":true},{"case":"checker'
    b' invocation started, raised before typed result","checker":null,"checker_cal'
    b'l_started":true,"delivered_proofs":"complete captured solver delivery","fail'
    b'ure_reason":"internal_error","failure_stage":"checker","observed_delivery_co'
    b'unt":"exact list length","outcome_state":"allocation_unavailable","proof_cap'
    b'ture_complete":true,"solver":"actual returned SolverObservation","solver_cal'
    b'l_started":true},{"case":"both invocations returned typed results","checker"'
    b':"actual returned CheckerObservation","checker_call_started":true,"delivered'
    b'_proofs":"unchanged exact captured delivery","failure_reason":"v2 rules","fa'
    b'ilure_stage":"v2 rules","observed_delivery_count":"exact list length","outco'
    b'me_state":"v2 exact feasibility/infeasibility/unavailable/integrity truth ta'
    b'ble unchanged","proof_capture_complete":true,"solver":"actual returned Solve'
    b'rObservation","solver_call_started":true},{"checker":null,"checker_call_star'
    b'ted":false,"outcome":"allocation_unavailable","proof_capture_complete":true,'
    b'"proof_count":0,"scenario":"typed_operational_EarlyFailure_empty_delivery","'
    b'selection":null,"solver":"nonnull actual validated returned metadata and Ear'
    b'lyFailure ref","solver_call_started":true},{"checker":null,"checker_call_sta'
    b'rted":false,"outcome":"input_integrity_error","proof_capture_complete":true,'
    b'"proof_count":0,"scenario":"typed_integrity_EarlyFailure_empty_delivery","se'
    b'lection":null,"solver":"nonnull actual validated returned metadata and Early'
    b'Failure ref","solver_call_started":true},{"checker":null,"checker_call_start'
    b'ed":false,"outcome":"input_integrity_error","scenario":"empty_claimed_feasib'
    b'le_or_infeasible_without_valid_EarlyFailure","selection":null,"solver_call_s'
    b'tarted":true}],"canonical_and_hash":{"adapter_spec":"H(domains.adapter_spec,'
    b"normative_spec). Outer proposal metadata/input pins/vector list and this dig"
    b'est are excluded. No file-selfhash cycle.","canonical":"UTF8 json.dumps(sort'
    b"_keys=True,separators=(comma,colon),ensure_ascii=False,allow_nan=False), no "
    b"newline. Reject duplicate/escaped duplicate keys, all JSON floating/nonfinit"
    b"e tokens, excessive depth/containers/integers before typed construction. No "
    b'repr/str/deepcopy fallback.","execution":"ExecutionBinding certificate is tr'
    b"uth_certificate_ref ONLY; full raw certificate bytes exclusively in owned ev"
    b"idence bundle. Cases sorted binding SHA; catalogs SLOTS order; validation_re"
    b"f resolves exact canonical ValidationSnapshot. source_sha256 hashes all curr"
    b"ent68 sources externally pinned. No raw bytes, base64, embedded certificate "
    b'JSON, or certificate nonce fields in this hashed record.","group_joint":"Joi'
    b"nt.groups contains seven FULL GroupCommitment records, sorted by binding_sha"
    b"256, no refs/implicit hashes. Each group hash is H(group,complete GroupCommi"
    b"tment). catalogs are exactly seven CatalogRef in SLOTS order. Joint HP list "
    b'exactly original plus/minus binding hashes sorted.","hash_rule":"H(domain,re'
    b"cord)=SHA256(ASCII(domain)+one NUL+canonical exact closed record). Raw FileR"
    b"ef is plain SHA256 exact bytes. Hash every listed field, no recursive field "
    b'removal. Own result digest is outside record.","plan":"primary_groups sorted'
    b" by FAMILIES index then group_id/example_id, exact5. quotas exactly frozen t"
    b"hree records in FAMILIES order. group_pool_sha256 equals H(group,that full g"
    b'roup). S2c.plan_sha256=H(plan,full AdapterPlan).","projection":"SoftwareTask'
    b"Projection is captured exact canonical record and raw-ref bound in execution"
    b". public_problem_json and answer_contract_json are canonical JSON STRINGS; p"
    b"rompt exact render_public. Original problem only changes its top-level publi"
    b"c-copy ID via accepted opaque_problem. Physical SHA uses accepted S2c ensure"
    b"_ascii=False physical canonical body with ONLY top-level problem_id removed."
    b" Public opaque ID separately uses accepted dataset digest ensure_ascii=True."
    b'","raw_refs":"Hash records store FileRef only. Every referenced raw byte pac'
    b"ket must resolve in the private evidence bundle, with full-byte equality on "
    b'SHA collision and exact counts. No refs to managed filesystem paths."},"carr'
    b'ier_types":{"OwnedEvidenceBundle":"Exact tuple of immutable positive rawRef/'
    b"bytes pairs under declared cap, no live capabilities in serialized records. "
    b'Missing, unsafe or oversized raw carrier cannot be silently replaced.","Soft'
    b'wareCaseInput":"Exact owned immutable record: binding_raw:bytes, original_pr'
    b"oblem_raw:bytes, proposed_final_raw:bytes, truth_certificate_raw:bytes, orig"
    b"inal_truth:actual process-local VerifiedTruth reference, catalogs:tuple<RawC"
    b"atalogInput>[7,7]. RawCatalogInput exact catalog_id:CatalogID,pool_raw:bytes"
    b". No callbacks/paths/lazy iterators/model serialization before cheap raw-bou"
    b"nd capture. Parse original problem/binding from exact already-allowlisted ra"
    b"w bytes using pinned existing strict types only; require_authority/validate_"
    b"pool still check original live truth and original raw ID. Caller certificate"
    b"/proposed bytes are only audit claims until compared to original truth. Call"
    b'er arrival order may vary, but canonical captured order is fixed."},"domains'
    b'":{"adapter_spec":"fixture-s2d-adapter-spec-v1","execution":"fixture-s2d-sof'
    b'tware-execution-v1","group":"fixture-s2d-software-group-v1","joint":"fixture'
    b'-s2d-software-joint-v1","outcome":"fixture-s2d-software-outcome-v1","plan":"'
    b'fixture-s2d-software-plan-v1","supplied_inventory":"fixture-s2d-software-sup'
    b'plied-inventory-v1"},"evidence_bundle":{"capture_bounds":"Supplied original '
    b"catalog raws<=32MiB and total unique owned evidence<=64MiB, each new packet<"
    b"=8MiB; solver input<=4MiB, delivered proof sum<=8MiB. Source runtime/JSON bo"
    b"unds otherwise unchanged. Diagnostic<=4096 UTF8. Evidence cap is cooperative"
    b' admission, not OS aggregate disk/CPU containment.","in_memory":"Private exa'
    b"ct immutable tuple of (PositiveFileRef, exact bytes), sorted(sha256,bytes), "
    b"unique digest. Deduplicate identical content; unequal full bytes sharing a d"
    b"igest is integrity_error. No pickle/models/callbacks/lazy iterators/path loa"
    b"ders. Capture exact bytes before validation or waiting; integer byte caps ch"
    b"ecked before copy/parse. It is an accidental-forgery API boundary, not hosti"
    b'le Python/FS isolation.","retention":"Retain original problem/proposed final'
    b"/binding/certificate and all49 original pool raw bytes; any reached rebuilt-"
    b"unavailable records/diagnostics separately; public projections/validation/in"
    b"ventory/joint/plan/input/execution and captured solver/checker failure packe"
    b"ts/proofs as generated. Canonical JSON records are referenced by raw FileRef"
    b', never reparsed to rewrite original evidence.","unsafe_or_oversize_input":"'
    b"Do not iterate arbitrary objects, invoke caller conversions, hash uncaptured"
    b" unbounded bytes or fill gaps. Return bounded PreparationFailure with null u"
    b"ncaptured inventory/progress refs and no usable graph. Preserve only already"
    b"-owned safe complete evidence refs; oversized/partial captures cannot be cal"
    b'led complete inventory. No source/drop/reset/refill is authorized."},"limits'
    b'":{"binding_raw_bytes":4096,"cases":7,"catalogs":49,"certificate_raw_bytes":'
    b'65536,"check_calls_per_handle":1,"delivered_proof_bytes":8388608,"diagnostic'
    b'_bytes":4096,"evidence_bundle_raw_bytes":67108864,"json_containers":100000,"'
    b'json_depth":16,"json_integer_digits":78,"new_packet_bytes":8388608,"original'
    b'_problem_raw_bytes":65536,"positions":1183,"primary_groups":5,"primary_posit'
    b'ions":845,"proposed_final_raw_bytes":4096,"solve_calls_per_handle":1,"solver'
    b'_input_bytes":4194304,"supplied_catalog_raw_bytes":33554432,"validate_pool_c'
    b'alls":49},"one_shot_handle":{"authority_recheck":"After atomic burn, recheck'
    b" require_authority against all original problems/capabilities and original b"
    b"inding/raw-certificate equality; no recertification. Failure makes input_int"
    b"egrity_error with no solver call, keeps actual prepared IDs only. Checked re"
    b"cord bytes/hash/ref revalidation is cheap and deterministic; no new grading/"
    b'49 validate_pool calls during solve consume.","carrier":"Private exact objec'
    b"t identity in issuer registry, bound to minting PID, immutable owned bundle/"
    b"input/joint/plan/execution and actual original7 live capabilities. No datacl"
    b'ass/model_copy/manual __new__/copy/pickle/deserialization acceptance.","no_g'
    b'lobal_exactly_once":"One handle means at most one solve and one check; a new'
    b"ly separately authorized preparation is not coalesced automatically. No exac"
    b"tly-once physical/provider claim. Registry uses live handles/owned reference"
    b's, no unbounded cumulative process or retired-handle history table.","state_'
    b'machine":"ISSUED -> RUNNING_BURNED atomically under issuer lock BEFORE autho'
    b"rity recheck/solver/check. Reentrant/concurrent or repeated consume, foreign"
    b" issuer/PID, forged or stale handle rejects AdapterContractError before new "
    b"work. Never return handle to ISSUED after exception/unavailable. Final state"
    b' CONSUMED_SUCCESS or CONSUMED_FAILURE for audit only."},"ordering_and_invari'
    b'ants":{"HP":"All7 full group commitments enter joint, including both HP task'
    b"s, with separate physical keys and full30 maps. hp_related_bindings links th"
    b'em privately. Neither HP is mapped to normal_order nor fed to solver.","allo'
    b'wlist":"Exactly original7 binding hashes and their purposes/tasks; all origi'
    b"nal problem/proposed-final/binding bytes compare against frozen S2b allowlis"
    b"t before catalog validation. Preserve original process-local truth capabilit"
    b'y; public copy never replaces original authority object.","candidate_table":'
    b'{"active_tier_eligible":"copy row.active_tier_eligible","admitted_final_json'
    b'":"exact admitted bytes.decode UTF8, no reserialization/normalization","alge'
    b'braic":"equivalent AND descriptor.admission_gate.algebraic is exactly true; '
    b'all other false","candidate_map":"Copy existing validated CompleteMap entrie'
    b"s (coordinate,(n,d)) into nested JSON arrays directly, including full3/12/15"
    b"/30 zero coordinates; these are rational pairs, not Number objects. Truth co"
    b'efficients Fraction values map to reduced numerator/denominator pairs.","cat'
    b'alog_id":"unchanged validated pool.catalog_id","critical_predicates":"Assert'
    b" original annotation predicate tuple has no duplicates, then copy tuple(sort"
    b"ed(annotation.critical_predicates)) into S2c input/selected rows. Historical"
    b" S1 evaluation order may be unsorted; preserve original full annotation/cert"
    b"ificate/pool bytes unchanged in evidence and semantic commitment. Nonempty i"
    b'mplies actual ticks0/critical_error; no inferred class.","descriptor_sha256"'
    b':"row.descriptor_sha256","locally_eligible":"copy row.locally_eligible","pos'
    b'ition":"row.position","rejection":"copy exact accepted row.local_rejection_o'
    b"r_null; unadmitted construction_ineligible or format_rejected as accepted st"
    b'ates","state":"graded iff actual row.admission_state graded; otherwise only '
    b'construction-ineligible/format-rejected can become unadmitted","ticks":"actu'
    b'al row.annotation_or_null.ticks"},"declared_inventory_not_authority":"Suppli'
    b"edInventory commits raw capture and declared bindings only; creation does no"
    b"t establish authority, completed grading or usable joint/plan. Missing/dupli"
    b"cate/malformed capture that cannot meet exact7x7 yields no inventory ID, no "
    b'invented empty raw bytes.","full_inventory":"Every primary group has exact16'
    b"9 rows in SLOTS/position order. Every original49 catalog and1183 positions r"
    b"emains captured/joint-bound, including HP, inactive and rejected rows. Unava"
    b'ilable/not_evaluated_due_to_abort never becomes an unadmitted candidate.","i'
    b'nput_arrival":"Caller cases/catalogs may arrive in any order after strict im'
    b"mutable typed carrier checks; snapshot raw bytes, reject duplicates, then so"
    b"rt cases by binding SHA/catalog SLOTS. Never select representative on collis"
    b'ion.","physical_aliases":"Reject same canonical physical body or opaque exam'
    b"ple_id in primary groups even if caller varies original ID, prompt or contra"
    b"ct; hash collision requires unequal-body rejection. Verify derived prompt/co"
    b'ntract/exact physical bytes as full triple. No silent merge.","preparation_p'
    b'rogress":"PrepareFailure refs follow table. A populated plan hash requires p'
    b"opulated joint; populated solver_input requires populated plan; none mint ha"
    b"ndle. Current complete-input late pre-issue failures still return Preparatio"
    b'nFailure. Only complete prepared handle may enter solver API.","resource_ide'
    b'ntity":"Full map is negative diversity resource, admitted bytes positive res'
    b"ource, both accepted S2c domains. Positive ticks4 iff map==truth. Lower cont"
    b'rol tiers preserved inactive and cannot be activated by matching failure.","'
    b'source_maps_and_specs":"Stable hashes retain accepted catalog semantic sourc'
    b"e/rubric/map/bytes/tier/rejection bindings through pool_content_sha256. No f"
    b"resh-cert scrubber. Adapter own source hashes are execution-only; stable ada"
    b'pter_spec hash commits this normative behavior and accepted baseline.","vali'
    b'dation_vector":"Exactly49 entries sorted(binding_sha256,SLOTS index), unique'
    b" expected7x7 positions. checked implies original pool completely validated a"
    b"nd no rebuilt_unavailable ref. unavailable implies actual returned rebuilt-u"
    b"navailable bytes ref, diagnostic optional. checked/unavailable require attem"
    b"pted=true. not_checked with attempted=false has rebuilt_unavailable and diag"
    b"nostic null. A catalog validation that raises has state=not_checked, attempt"
    b"ed=true and a bounded diagnostic_ref; no rebuilt_unavailable ref and no fals"
    b"e successful check. Only one such stopping position is permitted. supplied_p"
    b"ool_raw_ref exact for all entries once full capture completed. ValidationSna"
    b"pshot exists only after full raw inventory capture; unavailable is retained "
    b'separately from original raw pool bytes."},"pins":{"s2b_spec_sha256":"d1733c'
    b'145eefb5ff64ca96c17b4f81afbe8dffc70cc8603251f596c7c3c388cd","s2c_boundary_sh'
    b'a256":"f2f35185f1e936ae98c7026b10259c0efed82853bfb3a86d08d42f19219f1f89","s2'
    b'c_spec_sha256":"ac46f8a294fa05e4a9ad90ed36efa3b21724584d4177a942718457a70911'
    b'6a52"},"preparation_failure_table":[{"calls":"zero catalog/solve/check calls'
    b'","joint":"null","plan":"null","reason_examples":["invalid_spec_pin","invali'
    b'd_carrier","byte_limit","depth_limit","invalid_source_pin"],"solver_input":"'
    b'null","stage":"preflight","supplied_inventory":"null","validation":"null"},{'
    b'"calls":"zero catalog/solve/check calls","joint":"null","plan":"null","reaso'
    b'n_examples":["inventory_mismatch","byte_limit","integer_limit","capture_over'
    b'flow"],"solver_input":"null","stage":"inventory_capture","supplied_inventory'
    b'":"null until complete exact7x7 bounded raw inventory is owned","validation"'
    b':"null"},{"calls":"zero validate_pool until exact7 bindings/original live au'
    b'thorities checked","joint":"null","plan":"null","reason_examples":["authorit'
    b'y_invalid","original_binding_mismatch"],"solver_input":"null","stage":"autho'
    b'rity","supplied_inventory":"complete raw inventory ref","validation":"all49 '
    b'not_checked"},{"calls":"at most49 validate_pool; zero solver/checker","joint'
    b'":"null","plan":"null","reason_examples":["catalog_invalid","catalog_unavail'
    b'able","memory_limit"],"solver_input":"null","stage":"catalog_validation","su'
    b'pplied_inventory":"complete raw inventory ref","validation":"checked prefix,'
    b' possibly one unavailable, remainder not_checked; fixed binding+SLOTS order"'
    b'},{"calls":"zero solver/checker","joint":"null until complete commitment byt'
    b'es exist","plan":"null","reason_examples":["identity_conflict","projection_m'
    b'ismatch","integer_limit","internal_error"],"solver_input":"null","stage":"pr'
    b'ojection","supplied_inventory":"complete ref","validation":"all49 checked"},'
    b'{"calls":"zero solver/checker; no issued handle on failure","joint":"nonnull'
    b'","plan":"nullable until complete plan","reason_examples":["byte_limit","cap'
    b'ture_overflow","internal_error"],"solver_input":"null unless complete exact '
    b'canonical bounded input exists","stage":"solver_input_capture","supplied_inv'
    b'entory":"complete ref","validation":"all49 checked"}],"protocol":"fixture-s2'
    b'd-normative-spec-v3","quotas":[{"algebraic_minimum":0,"family":"p1","groups"'
    b':2,"panel_p1_75":1,"panel_sw_25":0,"panel_sw_50":0},{"algebraic_minimum":0,"'
    b'family":"sw","groups":1,"panel_p1_75":0,"panel_sw_25":1,"panel_sw_50":1},{"a'
    b'lgebraic_minimum":0,"family":"normal_order","groups":2,"panel_p1_75":0,"pane'
    b'l_sw_25":0,"panel_sw_50":0}],"records":{"AdapterOutcome":{"exact_fields":{"a'
    b'dapter_plan_sha256":"Hash","checker_state":"enum:software_graph_feasible|quo'
    b'ta_infeasible|allocation_unavailable|input_integrity_error|null","execution_'
    b'sha256":"Hash","failure":"SolveFailure|null","joint_pool_sha256":"Hash","pro'
    b'of_refs":"array<DeliveredProof>[0,5]","protocol":"literal:fixture-s2d-softwa'
    b're-outcome-v1","purpose":"literal:software_catalog_adapter","role":"literal:'
    b'software","schema_version":"literal-int:1","selection":"array<SelectedRow>[0'
    b',23]|null","solve_observation_ref":"PositiveFileRef","solver_input_ref":"Pos'
    b'itiveFileRef","state":"enum:software_graph_feasible|quota_infeasible|allocat'
    b'ion_unavailable|input_integrity_error"},"extra_fields":"forbidden","required'
    b'":"every field, including nullable fields"},"AdapterPlan":{"exact_fields":{"'
    b'adapter_spec_sha256":"Hash","joint_pool_sha256":"Hash","primary_groups":"arr'
    b'ay<PrimaryGroup>[5,5]","protocol":"literal:fixture-s2d-software-plan-v1","pu'
    b'rpose":"literal:software_catalog_adapter","quotas":"array<Quota>[3,3]","role'
    b'":"literal:software","schema_version":"literal-int:1"},"extra_fields":"forbi'
    b'dden","required":"every field, including nullable fields"},"CatalogRef":{"ex'
    b'act_fields":{"catalog_id":"CatalogID","pool_content_sha256":"Hash"},"extra_f'
    b'ields":"forbidden","required":"every field, including nullable fields"},"Che'
    b'ckerObservation":{"exact_fields":{"counters":"array<Counter>[0,16]","early_f'
    b'ailure_raw_ref":"PositiveFileRef|null","hard_CPU_or_AS_isolation_proven":"li'
    b'teral-bool:false","operational_stop":"SolverStop|null","state":"enum:softwar'
    b"e_graph_feasible|quota_infeasible|allocation_unavailable|input_integrity_err"
    b'or","verified_input_sha256":"Hash|null","wall_seconds_hex":"FiniteNonnegativ'
    b'eFloatHex"},"extra_fields":"forbidden","required":"every field, including nu'
    b'llable fields"},"Counter":{"exact_fields":{"name":"ASCII[1,128]","value":"Ex'
    b'actInt[0,1000000000]"},"extra_fields":"forbidden","required":"every field, i'
    b'ncluding nullable fields"},"DeliveredProof":{"exact_fields":{"domain_sha256"'
    b':"Hash","kind":"enum:local|family|summary","raw_ref":"PositiveFileRef"},"ext'
    b'ra_fields":"forbidden","required":"every field, including nullable fields"},'
    b'"ExecutionBinding":{"exact_fields":{"adapter_plan_sha256":"Hash","cases":"ar'
    b'ray<ExecutionCase>[7,7]","joint_pool_sha256":"Hash","protocol":"literal:fixt'
    b'ure-s2d-software-execution-v1","purpose":"literal:software_catalog_adapter",'
    b'"role":"literal:software","schema_version":"literal-int:1","solver_input_ref'
    b'":"PositiveFileRef","source_sha256":"SourcePinMap","supplied_inventory_ref":'
    b'"PositiveFileRef","validation_ref":"PositiveFileRef"},"extra_fields":"forbid'
    b'den","required":"every field, including nullable fields"},"ExecutionCase":{"'
    b'exact_fields":{"binding_sha256":"Hash","catalogs":"array<ExecutionCatalog>[7'
    b',7]","original_problem_ref":"PositiveFileRef","proposed_final_ref":"Positive'
    b'FileRef","public_projection_ref":"PositiveFileRef","truth_certificate_ref":"'
    b'PositiveFileRef"},"extra_fields":"forbidden","required":"every field, includ'
    b'ing nullable fields"},"ExecutionCatalog":{"exact_fields":{"catalog_id":"Cata'
    b'logID","checked_pool_execution_sha256":"Hash","supplied_pool_execution_sha25'
    b'6":"Hash","supplied_pool_raw_ref":"PositiveFileRef"},"extra_fields":"forbidd'
    b'en","required":"every field, including nullable fields"},"FileRef":{"exact_f'
    b'ields":{"bytes":"ExactInt[0,67108864]","sha256":"Hash"},"extra_fields":"forb'
    b'idden","required":"every field, including nullable fields"},"GroupCommitment'
    b'":{"exact_fields":{"answer_contract_ref":"PositiveFileRef","binding_sha256":'
    b'"Hash","catalogs":"array<CatalogRef>[7,7]","physical_key":"Hash","prompt_ref'
    b'":"PositiveFileRef","protocol":"literal:fixture-s2d-software-group-v1","publ'
    b'ic_problem_ref":"PositiveFileRef","purpose":"literal:software_catalog_adapte'
    b'r","role":"literal:software","schema_version":"literal-int:1","task":"Task",'
    b'"truth_map":"FullMap[task]"},"extra_fields":"forbidden","required":"every fi'
    b'eld, including nullable fields"},"JointPoolCommitment":{"exact_fields":{"ada'
    b'pter_spec_sha256":"Hash","groups":"array<GroupCommitment>[7,7]","hp_related_'
    b'bindings":"array<Hash>[2,2]","protocol":"literal:fixture-s2d-software-joint-'
    b'v1","purpose":"literal:software_catalog_adapter","role":"literal:software","'
    b'rubric_sha256":"Hash","s2b_spec_sha256":"Hash","s2c_boundary_sha256":"Hash",'
    b'"s2c_spec_sha256":"Hash","schema_version":"literal-int:1"},"extra_fields":"f'
    b'orbidden","required":"every field, including nullable fields"},"PositiveFile'
    b'Ref":{"exact_fields":{"bytes":"ExactInt[1,67108864]","sha256":"Hash"},"extra'
    b'_fields":"forbidden","required":"every field, including nullable fields"},"P'
    b'reparationFailure":{"exact_fields":{"adapter_plan_sha256":"Hash|null","diagn'
    b'ostic":"UTF8Text[0,4096]","joint_pool_sha256":"Hash|null","protocol":"litera'
    b'l:fixture-s2d-software-preparation-failure-v1","purpose":"literal:software_c'
    b'atalog_adapter","reason":"FailureReason","role":"literal:software","schema_v'
    b'ersion":"literal-int:1","solver_input_ref":"PositiveFileRef|null","stage":"P'
    b'reparationStage","state":"enum:allocation_unavailable|input_integrity_error"'
    b',"supplied_inventory_ref":"PositiveFileRef|null","validation_ref":"PositiveF'
    b'ileRef|null"},"extra_fields":"forbidden","required":"every field, including '
    b'nullable fields"},"PrimaryGroup":{"exact_fields":{"binding_sha256":"Hash","e'
    b'xample_id":"ID","family":"Family","group_id":"ID","group_pool_sha256":"Hash"'
    b'},"extra_fields":"forbidden","required":"every field, including nullable fie'
    b'lds"},"Quota":{"exact_fields":{"algebraic_minimum":"enum-int:0|5","family":"'
    b'Family","groups":"ExactInt[0,20]","panel_p1_75":"ExactInt[0,20]","panel_sw_2'
    b'5":"ExactInt[0,20]","panel_sw_50":"ExactInt[0,20]"},"extra_fields":"forbidde'
    b'n","required":"every field, including nullable fields"},"SelectedRow":{"exac'
    b't_fields":{"admitted_final_ref":"PositiveFileRef","binding_sha256":"Hash","c'
    b'atalog_id":"CatalogID","critical_predicates":"array<ASCII[1,128]>[0,30]","de'
    b'scriptor_sha256":"Hash","full_map_resource_sha256":"Hash","group_id":"ID","p'
    b'osition":"ExactInt[0,31]","slot":"CatalogID","ticks":"ExactInt[0,4]"},"extra'
    b'_fields":"forbidden","required":"every field, including nullable fields"},"S'
    b'oftwareTaskProjection":{"exact_fields":{"answer_contract_json":"UTF8Text[1,4'
    b'096]","binding_sha256":"Hash","example_id":"ID","physical_key":"Hash","promp'
    b't":"UTF8Text[1,32768]","protocol":"literal:fixture-s2d-software-task-v1","pu'
    b'blic_problem_json":"UTF8Text[1,65536]","purpose":"literal:software_catalog_a'
    b'dapter","role":"literal:software","schema_version":"literal-int:1","task":"T'
    b'ask"},"extra_fields":"forbidden","required":"every field, including nullable'
    b' fields"},"SolveFailure":{"exact_fields":{"diagnostic":"UTF8Text[0,4096]","r'
    b'eason":"FailureReason","stage":"enum:handle_validation|authority_recheck|sol'
    b'ver|proof_capture|checker|selection_binding"},"extra_fields":"forbidden","re'
    b'quired":"every field, including nullable fields"},"SolveObservation":{"exact'
    b'_fields":{"checker":"CheckerObservation|null","checker_call_started":"bool",'
    b'"delivered_proofs":"array<DeliveredProof>[0,5]","expected_input_domain_sha25'
    b'6":"Hash","input_ref":"PositiveFileRef","observed_delivery_count":"ExactInt['
    b'0,100000]|null","proof_capture_complete":"bool","protocol":"literal:fixture-'
    b's2d-software-solve-observation-v1","purpose":"literal:software_catalog_adapt'
    b'er","role":"literal:software","schema_version":"literal-int:1","solver":"Sol'
    b'verObservation|null","solver_call_started":"bool"},"extra_fields":"forbidden'
    b'","required":"every field, including nullable fields"},"SolverObservation":{'
    b'"exact_fields":{"counters":"array<Counter>[0,16]","early_failure_raw_ref":"P'
    b'ositiveFileRef|null","hard_CPU_or_AS_isolation_proven":"literal-bool:false",'
    b'"state":"enum:software_graph_feasible|quota_infeasible|allocation_unavailabl'
    b'e|input_integrity_error","verified_input_sha256":"Hash|null","wall_seconds_h'
    b'ex":"FiniteNonnegativeFloatHex"},"extra_fields":"forbidden","required":"ever'
    b'y field, including nullable fields"},"SolverStop":{"exact_fields":{"family":'
    b'"Family|null","group_id":"ID|null","reason":"ASCII[1,128]","stage":"ASCII[1,'
    b'128]"},"extra_fields":"forbidden","required":"every field, including nullabl'
    b'e fields"},"SuppliedCase":{"exact_fields":{"binding_raw_ref":"PositiveFileRe'
    b'f","binding_sha256":"Hash","catalogs":"array<SuppliedCatalog>[7,7]","origina'
    b'l_problem_ref":"PositiveFileRef","proposed_final_ref":"PositiveFileRef","tru'
    b'th_certificate_ref":"PositiveFileRef"},"extra_fields":"forbidden","required"'
    b':"every field, including nullable fields"},"SuppliedCatalog":{"exact_fields"'
    b':{"catalog_id":"CatalogID","pool_raw_ref":"PositiveFileRef"},"extra_fields":'
    b'"forbidden","required":"every field, including nullable fields"},"SuppliedIn'
    b'ventory":{"exact_fields":{"adapter_spec_sha256":"Hash","cases":"array<Suppli'
    b'edCase>[7,7]","protocol":"literal:fixture-s2d-software-supplied-inventory-v1'
    b'","purpose":"literal:software_catalog_adapter","role":"literal:software","sc'
    b'hema_version":"literal-int:1"},"extra_fields":"forbidden","required":"every '
    b'field, including nullable fields"},"ValidationEntry":{"exact_fields":{"attem'
    b'pted":"bool","binding_sha256":"Hash","catalog_id":"CatalogID","diagnostic_re'
    b'f":"PositiveFileRef|null","rebuilt_unavailable_raw_ref":"PositiveFileRef|nul'
    b'l","state":"enum:checked|unavailable|not_checked","supplied_pool_raw_ref":"P'
    b'ositiveFileRef|null"},"extra_fields":"forbidden","required":"every field, in'
    b'cluding nullable fields"},"ValidationSnapshot":{"exact_fields":{"entries":"a'
    b'rray<ValidationEntry>[49,49]","protocol":"literal:fixture-s2d-software-valid'
    b'ation-v1","purpose":"literal:software_catalog_adapter","role":"literal:softw'
    b'are","schema_version":"literal-int:1"},"extra_fields":"forbidden","required"'
    b':"every field, including nullable fields"}},"scope":{"allowed_inputs":[{"bin'
    b'ding_sha256":"b963f612b1bf591ca98a6a5d9ecb3e05f0e6a5b04d098f28b4f62c3e91c890'
    b'8b","case_id":"pm-nonzero_cubic","primary_family":"p1","purpose":"manual_sof'
    b'tware","solver_admitted":true,"task":"p1"},{"binding_sha256":"891795d4c09874'
    b'ea7cdda66faedb73fac4142ba5ea586c793066f8284bb22105","case_id":"pm-diagonal",'
    b'"primary_family":"p1","purpose":"manual_software","solver_admitted":true,"ta'
    b'sk":"p1"},{"binding_sha256":"31e3f52016f0c49c1e7d61cb7563c80bf91908f90696202'
    b'b6902d87e7702a799","case_id":"pm-degenerate_retained_general_vd","primary_fa'
    b'mily":"sw","purpose":"manual_software","solver_admitted":true,"task":"sw"},{'
    b'"binding_sha256":"9d0a073da73e27b63b49e7c11f4666e8c1218585c3f932c70c092f7789'
    b'82548e","case_id":"pm-a2_adagger2","primary_family":"normal_order","purpose"'
    b':"manual_software","solver_admitted":true,"task":"normal_order"},{"binding_s'
    b'ha256":"6ea12d99ff8579342912b5454bcc907af9417002a961544605ef7c6a70a4a1d3","c'
    b'ase_id":"pm-zero_cancellation","primary_family":"normal_order","purpose":"ma'
    b'nual_software","solver_admitted":true,"task":"normal_order"},{"binding_sha25'
    b'6":"ad42aac53c7508a99a4f734dcb36a26ab6b99da60cf690cd4e2f441ce7730e90","case_'
    b'id":"pm-hp_plus","primary_family":null,"purpose":"manual_software","solver_a'
    b'dmitted":false,"task":"hp_plus"},{"binding_sha256":"1b7408d7f4f8339530b8d42e'
    b'7f939782137858a87c5d97c7fbebc0458409e308","case_id":"pm-hp_minus","primary_f'
    b'amily":null,"purpose":"manual_software","solver_admitted":false,"task":"hp_m'
    b'inus"}],"catalog_coverage":"Exactly7 approved existing manual software bindi'
    b"ngs,7 fixed catalogs each,49 complete catalogs and1183 retained positions. T"
    b'hese are seven cases, not seven total catalog inventories.","demonstration_o'
    b'nly":"HP plus/minus remain two linked demonstration tasks in one hp_demo rel'
    b"ated group. Preserve both full169-position inventories and validation eviden"
    b"ce. Neither is mapped into normal_order nor counted for primary quotas. No H"
    b'P extension to frozen S2c.","excluded":["No production or ML-role row loader'
    b", truth grant, purpose relabeling, metadata planner role assignment, publica"
    b'tion/export or calibration qualification.","No new Hamiltonian/operator/grou'
    b"p, fresh nomination, refill, adaptive pool expansion, altered scalar grammar"
    b'/rubric, runtime private fallback or model/judge call.","No imports or execu'
    b"tion of PM/SCI golden constructors/auditors in product. No solver call durin"
    b'g this design task."],"primary_group_counts":{"normal_order":2,"p1":2,"sw":1'
    b'},"primary_solver_groups":5,"purpose":"software_catalog_adapter","role":"sof'
    b'tware"},"solver_and_failure":{"call_consistency":"solver_call_started=false '
    b"=> solver=null, checker_call_started=false,checker=null, empty delivered_pro"
    b"ofs,proof_capture_complete=false,observed_delivery_count=null. solver_call_s"
    b"tarted=true and solver=null => no checker call, checker=null,empty proofs,ca"
    b"pture false,count null. checker_call_started=true requires solver_call_start"
    b"ed=true,nonnull validated solver and complete delivery. checker_call_started"
    b"=false =>checker=null; checker_call_started=true +checker=null explicitly me"
    b"ans no accepted returned checker result. Never synthesize checker_state from"
    b" solver; AdapterOutcome.checker_state equals checker.state only when checker"
    b" exists, else null. A known zero-length typed solver delivery has count0; no"
    b'-result/no-call has countnull.","call_start_semantics":"Set solver_call_star'
    b"ted=true immediately before invoking the pinned solver entrypoint, and check"
    b"er_call_started=true immediately before invoking the pinned checker. This is"
    b" an attempted invocation flag, not proof of physical work/completion. A resu"
    b"lt is nonnull only after a returned typed record is validated/captured. Neve"
    b"r fabricate state/counters/wall for an exception or missing result. A known "
    b"typed semantic-invalid returned object is captured safely as evidence but no"
    b't mislabeled a valid result; fail integrity under existing raw bound.","clas'
    b'sification_priority":"First reject explicit malformed returned shapes, wrong'
    b" input/domain/raw refs, delivered proof integrity violations or actual check"
    b"er rejection as input_integrity_error, even if operational metadata also app"
    b"ears. Then valid typed EarlyFailure exemption uses its exact state without c"
    b"hecker. Then nonempty complete proof delivery receives independent checker; "
    b"a validated operational stop/unavailable from solver or checker remains allo"
    b"cation_unavailable unless a concrete integrity violation was established. Ne"
    b"ver infer corruption from ordinary resource stop or call checker with empty "
    b"proof list. Partial/missing/overcap delivery is allocation_unavailable/captu"
    b"re failure unless a concrete identity/schema violation is established. Mathe"
    b"matically feasible/infeasible only when both source solver and checker agree"
    b' on complete required proof inventory.","exception_classification":"Expected'
    b" operational unavailable and unclassified exceptions before a typed result r"
    b"eturn map allocation_unavailable with original call stage and bounded intern"
    b"al_error diagnostic. Explicit accepted InvalidPacket/identity/ref violations"
    b" map input_integrity_error/invalid_proof. Do not infer mathematical infeasib"
    b"ility from exception. Retain safe diagnostic evidence without repr/custom co"
    b'nversion, no extra solve/check/retry, consumed handle remains burned.","inde'
    b'pendent_refs":"proof_capture_complete=false if delivery missing/over-count/o'
    b"verflow or raw evidence unsafe; observed_delivery_count records exact alread"
    b"y-owned tuple length when cheaply known, else null. Reached prefix refs are "
    b"diagnostic and cannot establish valid proof. Retain DeliveredProof in actual"
    b" accepted delivery order (local, family proofs in FAMILIES order as present,"
    b" summary last). Preserve duplicates/foreign packets in captured evidence; th"
    b"ey must fail checker, not be sorted/deduplicated into a valid proof. Each ra"
    b"w_ref count/plainSHA plus accepted domainSHA recomputed. Proof bounds before"
    b' decode.","infeasibility":"quota_infeasible iff solver AND checker quota_inf'
    b"easible on complete required proofs; selection null, failure null. No summar"
    b"y/tier/quota fallback. Missing/invalid proof cannot establish infeasibility."
    b'","integrity":"Verified checker rejection, input/proof ref mismatch or seman'
    b"tic state disagreement is input_integrity_error, selection null, failure pop"
    b'ulated. Do not disguise failed integrity as infrastructure Pending/zero.","o'
    b'bservation_binding":"SolveObservation captures actual counters sorted(name) '
    b"and canonical float.hex wall observations, accepted early failure raw ref wh"
    b"en present, checker operational_stop when present. These are private non-aut"
    b"hority observations and not semantic proof hashes. AdapterOutcome binds its "
    b'exact raw ref; no false bare-ticks API.","once":"One solve_abstract invocati'
    b"on per valid consumed handle. Exactly one check_abstract for a complete boun"
    b"ded NONEMPTY delivery, on same input/raw/ref tuple, subject to explicit type"
    b"d early-failure exemption below. Never call checker on an empty early failur"
    b'e. No solve-as-check/retry/refill.","replay":"Offline byte checker may read '
    b"existing artifacts without issuing a fresh handle or solve. Serialized handl"
    b"e/plan/execution/certificate bytes confer no live authority; future replay A"
    b'PIs separately scoped.","result_field_mapping":"Map actual SolveResult.input'
    b"_sha256/CheckResult.input_sha256 to observation verified_input_sha256. Actua"
    b"l packet.ref.sha256 is domain digest; raw SHA(raw) stays separate FileRef. R"
    b"eturned counters/wall only from validated returned ExecutionEvidence, never "
    b"synthesized. On checker success/infeasibility require its packet_refs equal "
    b"exact captured domain-ref tuple in order, and its input hash equal invoked i"
    b"nput. Successful validate_pool returns supplied original pool, so checked_po"
    b"ol_execution_sha256 equals supplied_execution_sha256; no recertification or "
    b'invented replacement.","success":"AdapterOutcome software_graph_feasible iff'
    b" solver AND independent checker both feasible for identical input and exact "
    b"delivered refs. proof_refs exact complete list, checker_state feasible, sele"
    b"ction nonnull full checked SelectedRow list sorted(group order,SLOTS index);"
    b" failure null. Each SelectedRow mapped back to original binding/catalog/posi"
    b"tion/descriptor/raw/map/predicates. Compare recomputed counts to checked sum"
    b'mary. No export or truth capability.","typed_early_failure":"After exact ret'
    b"urned SolveResult/ExecutionEvidence validation, packets=() is admissible ONL"
    b"Y when failure is exact accepted EarlyFailure, solver state matches failure."
    b"state in {allocation_unavailable,input_integrity_error}, result.input_sha256"
    b" is null, failure expected_input_sha256 equals invoked input domain hash, ve"
    b"rified_input_sha256/summary_sha256/counts null, selected_refs empty. Capture"
    b" original canonical EarlyFailure/raw actual counters/wall. Set solver_call_s"
    b"tarted=true, solver nonnull, proofs=[],observed_delivery_count=0,proof_captu"
    b"re_complete=true, checker_call_started=false/checker=null/checker_state=null"
    b". Operational typed early failure =>allocation_unavailable; typed integrity "
    b"early failure=>input_integrity_error. No checker invocation or fabricated pr"
    b"oof/summary. Empty packets with missing/contradictory failure, claimed feasi"
    b"ble/infeasible or nonnull input_sha contradict accepted returned shape and f"
    b'ail input_integrity_error/invalid_proof.","unavailable":"Any solver or check'
    b"er operational_stop/unavailable or missing/truncated delivery/capture limit "
    b"is allocation_unavailable, selection null, bounded failure populated. Checke"
    b"r operational-stop keeps exact verified input SHA when known, zero counterfe"
    b'it proof/summary. Reached proof refs remain diagnostic only."},"type_languag'
    b'e":{"ASCII[lo,hi]":"Exact string, ASCII-only byte count in inclusive bounds;'
    b' no NUL.","CatalogID":["exact","equivalent","critical","base_control","panel'
    b'_p1_75","panel_sw_25","panel_sw_50"],"ExactInt[lo,hi]":"Exact int, never boo'
    b'l/float, inclusive bounds, lexical digit cap78 before decode.","FailureReaso'
    b'n":["invalid_spec_pin","invalid_carrier","inventory_mismatch","original_bind'
    b'ing_mismatch","authority_invalid","catalog_invalid","catalog_unavailable","i'
    b'dentity_conflict","projection_mismatch","invalid_proof","solver_checker_disa'
    b'greement","byte_limit","depth_limit","integer_limit","container_limit","wall'
    b'_limit","memory_limit","operation_limit","capture_overflow","incomplete_deli'
    b'very","internal_error","invalid_source_pin"],"Family":["p1","sw","normal_ord'
    b'er"],"FiniteNonnegativeFloatHex":"Exact canonical finite nonnegative float.h'
    b"ex() string; parse to finite nonnegative Python float and require roundtrip "
    b'.hex() equality. Observation only; no JSON float tokens.","FullMap[task]":"J'
    b"SON array of exact [[eta,p,q],[n,d]] entries, no objects. Coordinates are st"
    b"rict nonnegative ints. n,d exact ints, d>0, gcd(abs(n),d)=1; zero exactly[0,"
    b"1]. Exact sorted full coordinate domain: p1 [(o,0,0) o0..2], sw [(o,i,j) o0."
    b".2 i,j0..1], normal [(0,p,q) p0..4 q0..4-p], hp [(eta,p,q) eta0..1 p0..4 q0."
    b".4-p]. 3/12/15/30 entries including zeros. New wire integer digit78 restrict"
    b"ion may cause operational refusal if a future nonallowlisted value exceeds i"
    b't; no rounding or mislabeling.","Hash":"lowercase ASCII ^[a-f0-9]{64}$","ID"'
    b':"ASCII ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$","PreparationStage":["preflight",'
    b'"inventory_capture","authority","catalog_validation","projection","solver_in'
    b'put_capture"],"SourcePinMap":"Exact JSON object, string path keys length1..2'
    b"56 and lowercase Hash values. Exact68 expected keys: accepted66 source paths"
    b" plus src/cmt_rl/fixture_adapter_contracts.py and src/cmt_rl/fixture_adapter"
    b".py. Compare all values against external source gate; no source-selfhash con"
    b'stants. No paths are executed/imported from records.","Task":["p1","sw","nor'
    b'mal_order","hp_plus","hp_minus"],"UTF8Text[lo,hi]":"Exact string, strict UTF'
    b"8 byte count inclusive; no invalid surrogates; original spelling retained. N"
    b'o automatic strip except existing S2b admitted span.","grammar":"Types are n'
    b"amed records/primitives; T|null means exact null or T. array<T>[lo,hi] is a "
    b"JSON array of that length. Nested type names resolve exactly here; no tuple/"
    b"string/object guessing. literal-int/bool distinguish bool from integer; enum"
    b"-int permits only strict exact int members. All records require every exact "
    b'field and reject extras."}}'
)
_SPEC = json.loads(SPEC_BYTES)


class AdapterContractError(ValueError):
    """A bounded invalid caller/handle contract, never a score or retry permit."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise AdapterContractError(reason)


def normative() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(SPEC_BYTES))


def sha(raw: bytes) -> str:
    require(type(raw) is bytes, "immutable_bytes")
    return hashlib.sha256(raw).hexdigest()


def canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise AdapterContractError("canonical_json") from exc


def domain_hash(domain: str, value: object) -> str:
    return sha(domain.encode("ascii") + b"\0" + canonical(value))


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, "duplicate_key")
        result[key] = value
    return result


def _integer(text: str) -> int:
    require(len(text.lstrip("-")) <= 78, "integer_limit")
    return int(text)


def _reject_number(_: str) -> Any:
    raise AdapterContractError("number_token")


def decode(raw: bytes, *, maximum: int = 8388608) -> Any:
    require(type(raw) is bytes and 0 < len(raw) <= maximum, "byte_limit")
    # Lexical depth/container admission BEFORE JSON allocation; quoted text is inert.
    depth = containers = 0
    quoted = escaped = False
    try:
        text = raw.decode("utf-8", "strict")
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                containers += 1
                require(depth <= 16, "depth_limit")
                require(containers <= 100000, "container_limit")
            elif char in "]}":
                depth -= 1
        return json.loads(
            text,
            object_pairs_hook=_unique,
            parse_int=_integer,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, AdapterContractError):
            raise
        raise AdapterContractError("invalid_json") from exc


def _ascii(value: str) -> str:
    require(value.isascii() and "\0" not in value, "ascii_label")
    return value


def _utf8(value: str) -> str:
    try:
        value.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise AdapterContractError("utf8") from exc
    return value


def _hex(value: str) -> str:
    try:
        number = float.fromhex(value)
    except (ValueError, OverflowError) as exc:
        raise AdapterContractError("wall_hex") from exc
    require(math.isfinite(number) and number >= 0 and number.hex() == value, "wall_hex")
    return value


def _map(value: tuple[Any, ...]) -> tuple[Any, ...]:
    keys = tuple(key for key, _ in value)
    require(keys == tuple(sorted(set(keys))), "map_order")
    for key, pair in value:
        require(len(key) == 3 and all(type(i) is int and i >= 0 for i in key), "map_key")
        n, d = pair
        require(type(n) is int and type(d) is int and d > 0 and gcd(n, d) == 1, "map_pair")
        require(max(len(str(abs(n))), len(str(d))) <= 78, "integer_limit")
    return value


def _pin_map(value: Any) -> Any:
    if type(value) is dict:
        require(len(value) == 68, "invalid_source_pin")
        require(
            all(type(k) is str and type(v) is str for k, v in value.items()), "invalid_source_pin"
        )
        return tuple(sorted(value.items()))
    return value


def _false(value: bool) -> bool:
    require(value is False, "strict_false")
    return value


def _minimum(value: int) -> int:
    require(type(value) is int and value in (0, 5), "strict_minimum")
    return value


def _source_pin_pairs(value: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    return validate_source_pins(value)


FalseFlag = Annotated[bool, AfterValidator(_false)]
Minimum = Annotated[int, AfterValidator(_minimum)]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
FullMap = Annotated[
    tuple[tuple[tuple[int, int, int], tuple[int, int]], ...],
    Field(min_length=3, max_length=30),
    AfterValidator(_map),
]
FiniteNonnegativeFloatHex = Annotated[str, AfterValidator(_hex)]
SourcePinMap = Annotated[
    tuple[tuple[str, Hash], ...],
    BeforeValidator(_pin_map),
    AfterValidator(_source_pin_pairs),
    PlainSerializer(lambda value: dict(value), return_type=dict[str, str]),
]
CatalogID = Literal[
    "exact", "equivalent", "critical", "base_control", "panel_p1_75", "panel_sw_25", "panel_sw_50"
]
Family = Literal["p1", "sw", "normal_order"]
Task = Literal["p1", "sw", "normal_order", "hp_plus", "hp_minus"]
FailureReason = Literal[
    "invalid_spec_pin",
    "invalid_carrier",
    "inventory_mismatch",
    "original_binding_mismatch",
    "authority_invalid",
    "catalog_invalid",
    "catalog_unavailable",
    "identity_conflict",
    "projection_mismatch",
    "invalid_proof",
    "solver_checker_disagreement",
    "byte_limit",
    "depth_limit",
    "integer_limit",
    "container_limit",
    "wall_limit",
    "memory_limit",
    "operation_limit",
    "capture_overflow",
    "incomplete_delivery",
    "internal_error",
    "invalid_source_pin",
]
PreparationStage = Literal[
    "preflight",
    "inventory_capture",
    "authority",
    "catalog_validation",
    "projection",
    "solver_input_capture",
]


def expected_keys(task: str) -> tuple[tuple[int, int, int], ...]:
    if task == "p1":
        return tuple((o, 0, 0) for o in range(3))
    if task == "sw":
        return tuple((o, i, j) for o in range(3) for i in range(2) for j in range(2))
    return tuple(
        (e, p, q)
        for e in range(1 if task == "normal_order" else 2)
        for p in range(5)
        for q in range(5 - p)
    )


def validate_source_pins(value: object) -> tuple[tuple[str, str], ...]:
    require(type(value) is tuple and len(value) == 68, "invalid_source_pin")
    pairs = cast(tuple[Any, ...], value)
    for item in pairs:
        require(type(item) is tuple and len(item) == 2, "invalid_source_pin")
        name, pin = item
        require(
            type(name) is str
            and 1 <= len(name) <= 256
            and type(pin) is str
            and re.fullmatch(r"[a-f0-9]{64}", pin) is not None,
            "invalid_source_pin",
        )
    names = tuple(item[0] for item in pairs)
    baseline = _SPEC["accepted_baseline_source_sha256"]
    expected = set(baseline) | {
        "src/cmt_rl/fixture_adapter.py",
        "src/cmt_rl/fixture_adapter_contracts.py",
    }
    require(names == tuple(sorted(expected)), "invalid_source_pin")
    require(all(dict(pairs)[name] == pin for name, pin in baseline.items()), "invalid_source_pin")
    return tuple((name, pin) for name, pin in pairs)


class Record(StrictRecord):
    _evidence: tuple[tuple[PositiveFileRef, bytes], ...] = PrivateAttr(default=())
    DOMAIN: ClassVar[str | None] = None

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> Self:
        require(type(json_data) is bytes, "immutable_json_bytes")
        require(not kwargs or all(k in ("strict", "extra") for k in kwargs), "strict_options")
        require(
            kwargs.get("strict", True) is True and kwargs.get("extra", "forbid") == "forbid",
            "strict_options",
        )
        decode(cast(bytes, json_data))
        return super().model_validate_json(json_data, strict=True, extra="forbid")

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> Self:
        require(not kwargs or all(k in ("strict", "extra") for k in kwargs), "strict_options")
        require(
            kwargs.get("strict", True) is True and kwargs.get("extra", "forbid") == "forbid",
            "strict_options",
        )
        return super().model_validate(obj, strict=True, extra="forbid")

    @model_validator(mode="after")
    def coherent(self) -> Self:
        _coherence(type(self).__name__, json.loads(self.model_dump_json()))
        return self

    def wire(self) -> dict[str, Any]:
        checked = type(self).model_validate(self)
        return cast(dict[str, Any], json.loads(checked.model_dump_json()))

    def raw(self) -> bytes:
        result = canonical(self.wire())
        require(len(result) <= 8388608, "byte_limit")
        return result

    def content_sha256(self) -> str:
        require(self.DOMAIN is not None, "no_domain")
        return domain_hash(cast(str, self.DOMAIN), self.wire())

    @property
    def evidence(self) -> OwnedEvidenceBundle:
        return OwnedEvidenceBundle(self._evidence)


class AdapterOutcome(Record):
    DOMAIN = "fixture-s2d-software-outcome-v1"
    adapter_plan_sha256: Hash
    checker_state: (
        Literal[
            "software_graph_feasible",
            "quota_infeasible",
            "allocation_unavailable",
            "input_integrity_error",
        ]
        | None
    )
    execution_sha256: Hash
    failure: SolveFailure | None
    joint_pool_sha256: Hash
    proof_refs: Annotated[tuple[DeliveredProof, ...], Field(min_length=0, max_length=5)]
    protocol: Literal["fixture-s2d-software-outcome-v1"]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne
    selection: Annotated[tuple[SelectedRow, ...], Field(min_length=0, max_length=23)] | None
    solve_observation_ref: PositiveFileRef
    solver_input_ref: PositiveFileRef
    state: Literal[
        "software_graph_feasible",
        "quota_infeasible",
        "allocation_unavailable",
        "input_integrity_error",
    ]


class AdapterPlan(Record):
    DOMAIN = "fixture-s2d-software-plan-v1"
    adapter_spec_sha256: Hash
    joint_pool_sha256: Hash
    primary_groups: Annotated[tuple[PrimaryGroup, ...], Field(min_length=5, max_length=5)]
    protocol: Literal["fixture-s2d-software-plan-v1"]
    purpose: Literal["software_catalog_adapter"]
    quotas: Annotated[tuple[Quota, ...], Field(min_length=3, max_length=3)]
    role: Literal["software"]
    schema_version: VersionOne


class CatalogRef(Record):
    catalog_id: CatalogID
    pool_content_sha256: Hash


class CheckerObservation(Record):
    counters: Annotated[tuple[Counter, ...], Field(min_length=0, max_length=16)]
    early_failure_raw_ref: PositiveFileRef | None
    hard_CPU_or_AS_isolation_proven: FalseFlag
    operational_stop: SolverStop | None
    state: Literal[
        "software_graph_feasible",
        "quota_infeasible",
        "allocation_unavailable",
        "input_integrity_error",
    ]
    verified_input_sha256: Hash | None
    wall_seconds_hex: FiniteNonnegativeFloatHex


class Counter(Record):
    name: Annotated[str, Field(min_length=1, max_length=128), AfterValidator(_ascii)]
    value: Annotated[int, Field(ge=0, le=1000000000)]


class DeliveredProof(Record):
    domain_sha256: Hash
    kind: Literal["local", "family", "summary"]
    raw_ref: PositiveFileRef


class ExecutionBinding(Record):
    DOMAIN = "fixture-s2d-software-execution-v1"
    adapter_plan_sha256: Hash
    cases: Annotated[tuple[ExecutionCase, ...], Field(min_length=7, max_length=7)]
    joint_pool_sha256: Hash
    protocol: Literal["fixture-s2d-software-execution-v1"]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne
    solver_input_ref: PositiveFileRef
    source_sha256: SourcePinMap
    supplied_inventory_ref: PositiveFileRef
    validation_ref: PositiveFileRef


class ExecutionCase(Record):
    binding_sha256: Hash
    catalogs: Annotated[tuple[ExecutionCatalog, ...], Field(min_length=7, max_length=7)]
    original_problem_ref: PositiveFileRef
    proposed_final_ref: PositiveFileRef
    public_projection_ref: PositiveFileRef
    truth_certificate_ref: PositiveFileRef


class ExecutionCatalog(Record):
    catalog_id: CatalogID
    checked_pool_execution_sha256: Hash
    supplied_pool_execution_sha256: Hash
    supplied_pool_raw_ref: PositiveFileRef


class FileRef(Record):
    bytes: Annotated[int, Field(ge=0, le=67108864)]
    sha256: Hash


class GroupCommitment(Record):
    DOMAIN = "fixture-s2d-software-group-v1"
    answer_contract_ref: PositiveFileRef
    binding_sha256: Hash
    catalogs: Annotated[tuple[CatalogRef, ...], Field(min_length=7, max_length=7)]
    physical_key: Hash
    prompt_ref: PositiveFileRef
    protocol: Literal["fixture-s2d-software-group-v1"]
    public_problem_ref: PositiveFileRef
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne
    task: Task
    truth_map: FullMap


class JointPoolCommitment(Record):
    DOMAIN = "fixture-s2d-software-joint-v1"
    adapter_spec_sha256: Hash
    groups: Annotated[tuple[GroupCommitment, ...], Field(min_length=7, max_length=7)]
    hp_related_bindings: Annotated[tuple[Hash, ...], Field(min_length=2, max_length=2)]
    protocol: Literal["fixture-s2d-software-joint-v1"]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    rubric_sha256: Hash
    s2b_spec_sha256: Hash
    s2c_boundary_sha256: Hash
    s2c_spec_sha256: Hash
    schema_version: VersionOne


class PositiveFileRef(Record):
    bytes: Annotated[int, Field(ge=1, le=67108864)]
    sha256: Hash


class PreparationFailure(Record):
    adapter_plan_sha256: Hash | None
    diagnostic: Annotated[str, Field(min_length=0, max_length=4096), AfterValidator(_utf8)]
    joint_pool_sha256: Hash | None
    protocol: Literal["fixture-s2d-software-preparation-failure-v1"]
    purpose: Literal["software_catalog_adapter"]
    reason: FailureReason
    role: Literal["software"]
    schema_version: VersionOne
    solver_input_ref: PositiveFileRef | None
    stage: PreparationStage
    state: Literal["allocation_unavailable", "input_integrity_error"]
    supplied_inventory_ref: PositiveFileRef | None
    validation_ref: PositiveFileRef | None


class PrimaryGroup(Record):
    binding_sha256: Hash
    example_id: ID
    family: Family
    group_id: ID
    group_pool_sha256: Hash


class Quota(Record):
    algebraic_minimum: Minimum
    family: Family
    groups: Annotated[int, Field(ge=0, le=20)]
    panel_p1_75: Annotated[int, Field(ge=0, le=20)]
    panel_sw_25: Annotated[int, Field(ge=0, le=20)]
    panel_sw_50: Annotated[int, Field(ge=0, le=20)]


class SelectedRow(Record):
    admitted_final_ref: PositiveFileRef
    binding_sha256: Hash
    catalog_id: CatalogID
    critical_predicates: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=128), AfterValidator(_ascii)], ...],
        Field(min_length=0, max_length=30),
    ]
    descriptor_sha256: Hash
    full_map_resource_sha256: Hash
    group_id: ID
    position: Annotated[int, Field(ge=0, le=31)]
    slot: CatalogID
    ticks: Annotated[int, Field(ge=0, le=4)]


class SoftwareTaskProjection(Record):
    answer_contract_json: Annotated[
        str, Field(min_length=1, max_length=4096), AfterValidator(_utf8)
    ]
    binding_sha256: Hash
    example_id: ID
    physical_key: Hash
    prompt: Annotated[str, Field(min_length=1, max_length=32768), AfterValidator(_utf8)]
    protocol: Literal["fixture-s2d-software-task-v1"]
    public_problem_json: Annotated[
        str, Field(min_length=1, max_length=65536), AfterValidator(_utf8)
    ]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne
    task: Task


class SolveFailure(Record):
    diagnostic: Annotated[str, Field(min_length=0, max_length=4096), AfterValidator(_utf8)]
    reason: FailureReason
    stage: Literal[
        "handle_validation",
        "authority_recheck",
        "solver",
        "proof_capture",
        "checker",
        "selection_binding",
    ]


class SolveObservation(Record):
    checker: CheckerObservation | None
    checker_call_started: bool
    delivered_proofs: Annotated[tuple[DeliveredProof, ...], Field(min_length=0, max_length=5)]
    expected_input_domain_sha256: Hash
    input_ref: PositiveFileRef
    observed_delivery_count: Annotated[int, Field(ge=0, le=100000)] | None
    proof_capture_complete: bool
    protocol: Literal["fixture-s2d-software-solve-observation-v1"]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne
    solver: SolverObservation | None
    solver_call_started: bool


class SolverObservation(Record):
    counters: Annotated[tuple[Counter, ...], Field(min_length=0, max_length=16)]
    early_failure_raw_ref: PositiveFileRef | None
    hard_CPU_or_AS_isolation_proven: FalseFlag
    state: Literal[
        "software_graph_feasible",
        "quota_infeasible",
        "allocation_unavailable",
        "input_integrity_error",
    ]
    verified_input_sha256: Hash | None
    wall_seconds_hex: FiniteNonnegativeFloatHex


class SolverStop(Record):
    family: Family | None
    group_id: ID | None
    reason: Annotated[str, Field(min_length=1, max_length=128), AfterValidator(_ascii)]
    stage: Annotated[str, Field(min_length=1, max_length=128), AfterValidator(_ascii)]


class SuppliedCase(Record):
    binding_raw_ref: PositiveFileRef
    binding_sha256: Hash
    catalogs: Annotated[tuple[SuppliedCatalog, ...], Field(min_length=7, max_length=7)]
    original_problem_ref: PositiveFileRef
    proposed_final_ref: PositiveFileRef
    truth_certificate_ref: PositiveFileRef


class SuppliedCatalog(Record):
    catalog_id: CatalogID
    pool_raw_ref: PositiveFileRef


class SuppliedInventory(Record):
    DOMAIN = "fixture-s2d-software-supplied-inventory-v1"
    adapter_spec_sha256: Hash
    cases: Annotated[tuple[SuppliedCase, ...], Field(min_length=7, max_length=7)]
    protocol: Literal["fixture-s2d-software-supplied-inventory-v1"]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne


class ValidationEntry(Record):
    attempted: bool
    binding_sha256: Hash
    catalog_id: CatalogID
    diagnostic_ref: PositiveFileRef | None
    rebuilt_unavailable_raw_ref: PositiveFileRef | None
    state: Literal["checked", "unavailable", "not_checked"]
    supplied_pool_raw_ref: PositiveFileRef | None


class ValidationSnapshot(Record):
    entries: Annotated[tuple[ValidationEntry, ...], Field(min_length=49, max_length=49)]
    protocol: Literal["fixture-s2d-software-validation-v1"]
    purpose: Literal["software_catalog_adapter"]
    role: Literal["software"]
    schema_version: VersionOne


def _coherence(name: str, value: dict[str, Any]) -> None:
    # Enforce UTF8 byte bounds in addition to character admission/surrogate checks.
    for field_name, field_type in _SPEC["records"][name]["exact_fields"].items():
        if field_type.startswith("UTF8Text["):
            lo, hi = (int(n) for n in field_type[9:-1].split(","))
            require(lo <= len(value[field_name].encode("utf-8", "strict")) <= hi, "utf8_bound")
    # Cross-record raw/source/authority correlations are checked by the adapter.
    if name == "GroupCommitment":
        require(
            tuple(tuple(k) for k, _ in value["truth_map"]) == expected_keys(value["task"]),
            "map_domain",
        )
    if name in ("GroupCommitment", "ExecutionCase", "SuppliedCase"):
        require([r["catalog_id"] for r in value["catalogs"]] == _SPEC["SLOTS"], "catalog_order")
    if name in ("JointPoolCommitment", "ExecutionBinding", "SuppliedInventory"):
        rows = value["groups"] if name == "JointPoolCommitment" else value["cases"]
        require(
            [r["binding_sha256"] for r in rows]
            == sorted(r["binding_sha256"] for r in _SPEC["scope"]["allowed_inputs"]),
            "case_order",
        )
    if name == "JointPoolCommitment":
        require(value["adapter_spec_sha256"] == SPEC_SHA256, "invalid_spec_pin")
        require(
            value["hp_related_bindings"]
            == sorted(
                r["binding_sha256"]
                for r in _SPEC["scope"]["allowed_inputs"]
                if not r["solver_admitted"]
            ),
            "hp_relation",
        )
        require(all(value[k] == v for k, v in _SPEC["pins"].items()), "invalid_spec_pin")
    if name == "AdapterPlan":
        require(
            value["quotas"] == _SPEC["quotas"] and value["adapter_spec_sha256"] == SPEC_SHA256,
            "plan_scope",
        )
        rows = value["primary_groups"]
        require(
            [(r["family"], r["group_id"], r["example_id"]) for r in rows]
            == sorted(
                ((r["family"], r["group_id"], r["example_id"]) for r in rows),
                key=lambda r: (_SPEC["FAMILIES"].index(r[0]), r[1], r[2]),
            ),
            "group_order",
        )
        require(
            len({r["group_id"] for r in rows}) == 5 and len({r["example_id"] for r in rows}) == 5,
            "identity_conflict",
        )
    if name == "ExecutionBinding":
        validate_source_pins(tuple(sorted(value["source_sha256"].items())))
    if name in ("SolverObservation", "CheckerObservation"):
        names = [r["name"] for r in value["counters"]]
        require(names == sorted(set(names)), "counter_order")
    if name == "ValidationEntry":
        attempted, state = value["attempted"], value["state"]
        require(value["supplied_pool_raw_ref"] is not None, "missing_supplied_pool")
        if state == "checked":
            require(
                attempted
                and value["rebuilt_unavailable_raw_ref"] is None
                and value["diagnostic_ref"] is None,
                "validation_state",
            )
        elif state == "unavailable":
            require(
                attempted and value["rebuilt_unavailable_raw_ref"] is not None, "validation_state"
            )
        else:
            require(
                value["rebuilt_unavailable_raw_ref"] is None
                and (value["diagnostic_ref"] is not None) == attempted,
                "validation_state",
            )
    if name == "ValidationSnapshot":
        expected = [
            (r["binding_sha256"], s)
            for r in sorted(_SPEC["scope"]["allowed_inputs"], key=lambda r: r["binding_sha256"])
            for s in _SPEC["SLOTS"]
        ]
        require(
            [(r["binding_sha256"], r["catalog_id"]) for r in value["entries"]] == expected,
            "validation_order",
        )
        stopped = False
        for row in value["entries"]:
            require(
                not stopped or row["state"] == "not_checked" and not row["attempted"],
                "work_after_stop",
            )
            stopped |= row["state"] != "checked"
    if name == "SelectedRow":
        require(value["slot"] == value["catalog_id"], "selected_slot")
        require(
            value["critical_predicates"] == sorted(set(value["critical_predicates"])),
            "critical_order",
        )
    if name == "SolveObservation":
        s, c = value["solver"], value["checker"]
        if not value["solver_call_started"] or s is None:
            require(
                s is None
                and not value["checker_call_started"]
                and c is None
                and not value["delivered_proofs"]
                and not value["proof_capture_complete"]
                and value["observed_delivery_count"] is None,
                "call_state",
            )
        if not value["checker_call_started"]:
            require(c is None, "call_state")
        else:
            require(
                s is not None
                and value["proof_capture_complete"]
                and bool(value["delivered_proofs"]),
                "call_state",
            )
        if value["proof_capture_complete"] and not value["delivered_proofs"]:
            require(
                s is not None
                and s["state"] in ("allocation_unavailable", "input_integrity_error")
                and s["early_failure_raw_ref"] is not None
                and s["verified_input_sha256"] is None,
                "empty_proof_state",
            )
        if value["proof_capture_complete"]:
            require(
                value["observed_delivery_count"] == len(value["delivered_proofs"]), "capture_count"
            )
    if name == "AdapterOutcome":
        state = value["state"]
        if state == "software_graph_feasible":
            require(
                value["selection"] is not None
                and value["checker_state"] == state
                and value["failure"] is None
                and bool(value["proof_refs"]),
                "outcome_state",
            )
        elif state == "quota_infeasible":
            require(
                value["selection"] is None
                and value["failure"] is None
                and value["checker_state"] == state
                and bool(value["proof_refs"]),
                "outcome_state",
            )
        else:
            require(value["selection"] is None and value["failure"] is not None, "outcome_state")
    if name == "PreparationFailure":
        stage = value["stage"]
        if stage in ("authority", "catalog_validation", "projection", "solver_input_capture"):
            require(
                value["supplied_inventory_ref"] is not None and value["validation_ref"] is not None,
                "preparation_state",
            )
        if stage in ("authority", "catalog_validation"):
            require(
                all(
                    value[k] is None
                    for k in ("joint_pool_sha256", "adapter_plan_sha256", "solver_input_ref")
                ),
                "preparation_state",
            )
        if stage == "projection":
            require(
                value["adapter_plan_sha256"] is None and value["solver_input_ref"] is None,
                "preparation_state",
            )
        if stage == "solver_input_capture":
            require(value["joint_pool_sha256"] is not None, "preparation_state")
        if stage in ("preflight", "inventory_capture"):
            require(
                all(
                    value[k] is None
                    for k in (
                        "supplied_inventory_ref",
                        "validation_ref",
                        "joint_pool_sha256",
                        "adapter_plan_sha256",
                        "solver_input_ref",
                    )
                ),
                "preparation_state",
            )
        if value["adapter_plan_sha256"] is not None:
            require(value["joint_pool_sha256"] is not None, "preparation_state")
        if value["solver_input_ref"] is not None:
            require(value["adapter_plan_sha256"] is not None, "preparation_state")


@dataclass(frozen=True, slots=True)
class RawCatalogInput:
    catalog_id: CatalogID
    pool_raw: bytes

    def __post_init__(self) -> None:
        require(
            type(self.catalog_id) is str and self.catalog_id in _SPEC["SLOTS"], "invalid_carrier"
        )
        require(type(self.pool_raw) is bytes and bool(self.pool_raw), "invalid_carrier")


@dataclass(frozen=True, slots=True)
class SoftwareCaseInput:
    binding_raw: bytes
    original_problem_raw: bytes
    proposed_final_raw: bytes
    truth_certificate_raw: bytes
    original_truth: VerifiedTruth
    catalogs: tuple[RawCatalogInput, ...]

    def __post_init__(self) -> None:
        require(
            all(
                type(raw) is bytes and bool(raw)
                for raw in (
                    self.binding_raw,
                    self.original_problem_raw,
                    self.proposed_final_raw,
                    self.truth_certificate_raw,
                )
            ),
            "invalid_carrier",
        )
        require(type(self.original_truth) is VerifiedTruth, "invalid_carrier")
        require(type(self.catalogs) is tuple and len(self.catalogs) == 7, "invalid_carrier")
        for item in self.catalogs:
            require(type(item) is RawCatalogInput, "invalid_carrier")
            RawCatalogInput(item.catalog_id, item.pool_raw)
        require(len({r.catalog_id for r in self.catalogs}) == 7, "inventory_mismatch")


def owned_case(value: SoftwareCaseInput) -> SoftwareCaseInput:
    require(type(value) is SoftwareCaseInput, "invalid_carrier")
    # Validate ORIGINAL carriers before touching/iterating any nested item.
    SoftwareCaseInput(
        value.binding_raw,
        value.original_problem_raw,
        value.proposed_final_raw,
        value.truth_certificate_raw,
        value.original_truth,
        value.catalogs,
    )
    return SoftwareCaseInput(
        value.binding_raw,
        value.original_problem_raw,
        value.proposed_final_raw,
        value.truth_certificate_raw,
        value.original_truth,
        tuple(RawCatalogInput(r.catalog_id, r.pool_raw) for r in value.catalogs),
    )


@dataclass(frozen=True, slots=True)
class OwnedEvidenceBundle:
    items: tuple[tuple[PositiveFileRef, bytes], ...]

    def __post_init__(self) -> None:
        require(type(self.items) is tuple, "invalid_evidence")
        total = 0
        keys = []
        copied = []
        for item in self.items:
            require(type(item) is tuple and len(item) == 2, "invalid_evidence")
            reference, raw = item
            require(
                type(reference) is PositiveFileRef and type(raw) is bytes and bool(raw),
                "invalid_evidence",
            )
            checked = PositiveFileRef.model_validate(reference)
            total += len(raw)
            require(total <= 67108864, "capture_overflow")
            require(checked.bytes == len(raw) and checked.sha256 == sha(raw), "evidence_identity")
            keys.append((checked.sha256, checked.bytes))
            copied.append((PositiveFileRef(bytes=checked.bytes, sha256=checked.sha256), raw))
        require(keys == sorted(set(keys)), "evidence_order")
        object.__setattr__(self, "items", tuple(copied))

    def get(self, reference: PositiveFileRef) -> bytes:
        checked = PositiveFileRef.model_validate(reference)
        for ref, raw in self.items:
            if ref == checked:
                require(
                    sha(raw) == checked.sha256 and len(raw) == checked.bytes, "evidence_identity"
                )
                return raw
        raise AdapterContractError("missing_evidence")


# Resolve only explicit local forward types; no dynamic model or provider loading.
for _record in (
    AdapterOutcome,
    AdapterPlan,
    CatalogRef,
    CheckerObservation,
    Counter,
    DeliveredProof,
    ExecutionBinding,
    ExecutionCase,
    ExecutionCatalog,
    FileRef,
    GroupCommitment,
    JointPoolCommitment,
    PositiveFileRef,
    PreparationFailure,
    PrimaryGroup,
    Quota,
    SelectedRow,
    SoftwareTaskProjection,
    SolveFailure,
    SolveObservation,
    SolverObservation,
    SolverStop,
    SuppliedCase,
    SuppliedCatalog,
    SuppliedInventory,
    ValidationEntry,
    ValidationSnapshot,
):
    _record.model_rebuild()
