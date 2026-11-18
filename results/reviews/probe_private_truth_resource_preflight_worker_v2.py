"""Diagnostic only: certify one supplied existing software reference with accepted oracle."""
import time
started_wall=time.perf_counter();started_cpu=time.process_time()
import hashlib,json,os,resource,sys
from pathlib import Path
request=json.loads(sys.stdin.buffer.read(65537));assert len(json.dumps(request).encode())<65536
from pydantic import TypeAdapter
from cmt_verifier.contracts import Series,MatrixSeries,OperatorPolynomial
family=request['family'];problem=request['problem'];reference=request['reference']
if family=='p1':
 from cmt_verifier.p1_contracts import P1Problem
 from cmt_verifier.p1_oracle import check_energy_series as check
 model=P1Problem.model_validate_json(json.dumps(problem));assert model.digest()==reference['problem_digest']
 result=check(model,TypeAdapter(Series).validate_json(json.dumps(reference['coefficients'])))
 checks={'target_matches':result.target_matches,'simple_root':result.simple_root,'retained_residual_checks':3,'retained_residual_zero':result.residual_through_order2,'residual_coefficients_recorded':len(result.residual_coefficients)}
elif family=='sw':
 from cmt_verifier.sw_contracts import SWProblem
 from cmt_verifier.sw_oracle import check_sw_series as check
 model=SWProblem.model_validate_json(json.dumps(problem));assert model.digest()==reference['problem_digest']
 result=check(model,TypeAdapter(MatrixSeries).validate_json(json.dumps(reference['coefficients'])))
 checks={'coefficient_checks':len(result.coefficient_checks),'all_coefficients_match':all(result.coefficient_checks),'first_order_offblock_zero':result.first_order_offblock_zero,'second_order_offblock_zero':result.second_order_offblock_zero,'generators_skew_and_offblock':result.generators_skew_and_offblock,'coefficients_symmetric':result.coefficients_symmetric,'s1_only_projection_matches':result.s1_only_projection_matches}
else:
 assert family=='normal_order'
 from cmt_verifier.operator_contracts import OperatorProblem
 from cmt_verifier.operator_oracle import check_operator_polynomial as check
 model=OperatorProblem.model_validate_json(json.dumps(problem));assert model.digest()==reference['problem_digest']
 result=check(model,TypeAdapter(OperatorPolynomial).validate_json(json.dumps(reference['terms'])))
 checks={'amplitude_checks':len(result.amplitude_checks),'all_amplitudes_match':all(result.amplitude_checks),'headroom_checked':result.headroom_checked,'cutoff_stable':result.cutoff_stable,'occupations':result.occupations,'shifts':result.shifts,'cutoffs':result.cutoffs,'max_polynomial_degree':result.max_polynomial_degree,'max_action_bits':result.max_action_bits}
certificate=result.model_dump_json().encode();elapsed_wall=time.perf_counter()-started_wall;elapsed_cpu=time.process_time()-started_cpu
module=sys.modules[check.__module__];path=Path(module.__file__)
output={'accepted':result.accepted,'method':result.method,'certificate_json':certificate.decode(),'certificate_bytes':len(certificate),'certificate_sha256':hashlib.sha256(certificate).hexdigest(),'four_byte_framed_certificate_bytes':len(certificate)+4,'checks':checks,'import_compute_wall_seconds':elapsed_wall,'import_compute_cpu_seconds':elapsed_cpu,'self_cpu_total_seconds':resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'oracle_path':str(path),'oracle_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'pid':os.getpid(),'python':sys.version,'limits':{'cpu':resource.getrlimit(resource.RLIMIT_CPU),'address':resource.getrlimit(resource.RLIMIT_AS)},'environment':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},'cuda_or_training_imports':[n for n in sys.modules if n.split('.')[0] in ('torch','transformers','trl','peft')],'numpy_imported':'numpy' in sys.modules}
print(json.dumps(output,separators=(',',':')),flush=True)
