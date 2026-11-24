# SPDX-License-Identifier: MIT
"""Retain accepted compilation/tests; fix only Python discovery and finish gates."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-iq2-weight-address-qualifier-r583'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not(H/'resume-commands.json').exists()
old=read(H/'commands.json');assert [x['actual_exit_code']for x in old]==[0,0,8]
log=(H/'normal-and-reader-tests.log').read_text()
assert '6/7 Test #6: test-iq2-weight-address-review.py' in log
assert 'Passed   'in log and 'ModuleNotFoundError'in log and '1 tests failed out of 7'in log
import numpy
history=[]
def run(label,args,timeout=300):
    with(H/(label+'.log')).open('x')as stream:p=subprocess.run(args,cwd=R,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    history.append(dict(label=label,argv=list(map(str,args)),actual_exit_code=p.returncode))
    (H/'resume-commands.json').write_text(json.dumps(history,indent=2)+'\n')
    if p.returncode:raise SystemExit(p.returncode)
    print(json.dumps(dict(completed=label,actual_exit_code=p.returncode)),flush=True)
args=list(old[0]['argv'])+['-DPython3_EXECUTABLE='+sys.executable]
run('correct-interpreter-configure',args)
run('raw-reader-retest',['ctest','--test-dir',str(B/'fixture-build'),'-R','^test-iq2-weight-raw-review.py$','--output-on-failure'])
run('sanitized-tests',['ctest','--test-dir',str(B/'fixture-build'),'-R','sanitized','--output-on-failure'])
fixtures={}
for mode,name in [('global32','lie-iq2-weight-1-qualify'),('buffer32','lie-iq2-weight-2-qualify'),('raw','lie-iq2-weight-transport')]:
    path=B/'fixture-build'/name;run('masked-build-info-'+mode,[str(path),'--build-info'])
    fixtures[mode]=dict(path=str(path.relative_to(R)),sha256=sha(path))
objects={};symbols={}
for value in args:
    if value.startswith('-DLIE_IQ2_')and'='in value:
        key,text=value[len('-DLIE_IQ2_'):].split('=',1)
        if key.endswith('_OBJECT'):objects[key[:-7]]=dict(path=str(Path(text).relative_to(R)),sha256=sha(text))
        elif key.endswith('_SYMBOL'):symbols[key[:-7]]=text
prior=read(H.parent/'r582-iq2-weight-address-preparation/build-result.json')
for role,name in [('WIDE','control'),('GLOBAL32','global32'),('BUFFER32','buffer32')]:assert objects[role]['sha256']==prior['objects'][name]['sha256']
active=read(H.parent/'r580-ssm-q8-buffer-model256k/window-plan.json')
for name,d in active['source_sha256'].items():assert sha(R/name)==d,name
for name in ['qwen-control','qwen-candidate']:assert sha(R/active['local_inputs'][name])==active['staged_sha256'][name],name
source_files=[p for p in(R/'tools/qualification').glob('*iq2-weight*')if p.is_file()]
source_files.extend(R/'tools/qualification'/p for p in ['iq2-real-route-gpu.hpp','iq2-feature-wide-real-graph.hpp','review-iq2-feature-wide.py','iq2-same-feature-qualifier.cmake'])
source_files.extend([R/'tools/qualification/iq2_weight_address_component/CMakeLists.txt',H/'build.py',Path(__file__)])
header=R/'build/q2-iq2-feature-wide-qualifier-r388b/iq2-real-route-data.h'
routes=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'
result=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,performance_assessed=False,
    normal_default_changed=False,numerical_objects_recompiled=False,active_R580_unchanged=True,
    reused_numerical_objects=objects,numerical_symbols=symbols,fixtures=fixtures,
    route_header_sha256=sha(header),real_route_source_sha256=sha(routes),
    source_sha256={str(p.relative_to(R)):sha(p)for p in source_files},
    CPU_CTests_passed=9,accepted_initial_CTests_reused=6,only_failed_reader_retested=True,
    initial_build_and_test_exit_codes=[0,0,8],Python_executable=sys.executable,numpy_version=numpy.__version__,
    sanitizer_execution_pending=False,linked_image_audit_pending=True,actual_GPU_numerics_and_timing_pending=True,
    future_grant=False)
(H/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=9,numerical_objects_recompiled=False)),flush=True)
