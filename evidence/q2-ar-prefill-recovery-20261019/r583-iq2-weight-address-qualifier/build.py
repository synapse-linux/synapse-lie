# SPDX-License-Identifier: MIT
"""Link exact R582 numerical objects; compile raw transport and CPU controls only."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-iq2-weight-address-qualifier-r583'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not(H/'commands.json').exists();B.mkdir(exist_ok=False)
prior=read(H.parent/'r582-iq2-weight-address-preparation/build-result.json')
isa=read(H.parent/'r582-iq2-weight-address-preparation/ISA-result.json')
selected=read(H.parent/'CURRENT.json')['selected_normal_build']
archive=R/selected['build_root']/'libgufo_qwen38_flash_next.a'
old=read(H.parent/'r522-iq2-feature-wave-output-qualifier/build-result.json')
assert sha(archive)==old['selected_archive_sha256']
objects={}
with(B/'routed.hip.o').open('xb')as f:subprocess.run(['ar','p',str(archive),'routed.hip.o'],stdout=f,check=True)
objects['ROUTED']=B/'routed.hip.o'
assert sha(objects['ROUTED'])==old['reused_numerical_objects']['ROUTED']['sha256']
for role,name in [('WIDE','control'),('GLOBAL32','global32'),('BUFFER32','buffer32')]:
    objects[role]=R/prior['objects'][name]['path']
    assert sha(objects[role])==prior['objects'][name]['sha256']
symbols={'NATIVE64':old['numerical_symbols']['NATIVE64'],'CONTROL':isa['roles']['control']['symbol'],
    'GLOBAL32':isa['roles']['global32']['symbol'],'BUFFER32':isa['roles']['buffer32']['symbol']}
header=R/'build/q2-iq2-feature-wide-qualifier-r388b/iq2-real-route-data.h'
routes=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'
assert 'lie_real_route_data_sha256[]="'+sha(routes)+'"'in header.read_text()
history=[]
def run(label,args,timeout=300):
    with(H/(label+'.log')).open('x')as log:
        child=subprocess.run(args,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    history.append(dict(label=label,argv=list(map(str,args)),cwd=str(R),actual_exit_code=child.returncode))
    (H/'commands.json').write_text(json.dumps(history,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)
    print(json.dumps(dict(completed=label,actual_exit_code=child.returncode)),flush=True)
args=['cmake','-G','Ninja','-S',str(R/'tools/qualification/iq2_weight_address_component'),'-B',str(B/'fixture-build'),
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DPython3_EXECUTABLE='+sys.executable,
    '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DLIE_REAL_ROUTE_HEADER='+str(header)]
for role,path in objects.items():args+=['-DLIE_IQ2_'+role+'_OBJECT='+str(path),'-DLIE_IQ2_'+role+'_OBJECT_SHA256='+sha(path)]
for role,symbol in symbols.items():args+=['-DLIE_IQ2_'+role+'_SYMBOL='+symbol]
run('configure',args)
run('build',['cmake','--build',str(B/'fixture-build'),'--parallel','2'],900)
run('normal-and-reader-tests',['ctest','--test-dir',str(B/'fixture-build'),'-E','sanitized','--output-on-failure'],360)
fixtures={}
for mode,name in [('global32','lie-iq2-weight-1-qualify'),('buffer32','lie-iq2-weight-2-qualify'),('raw','lie-iq2-weight-transport')]:
    path=B/'fixture-build'/name
    run('masked-build-info-'+mode,[str(path),'--build-info'])
    fixtures[mode]=dict(path=str(path.relative_to(R)),sha256=sha(path))
active=read(H.parent/'r580-ssm-q8-buffer-model256k/window-plan.json')
for name,d in active['source_sha256'].items():assert sha(R/name)==d,name
for name in ['qwen-control','qwen-candidate']:assert sha(R/active['local_inputs'][name])==active['staged_sha256'][name],name
for role,name in [('WIDE','control'),('GLOBAL32','global32'),('BUFFER32','buffer32')]:assert sha(objects[role])==prior['objects'][name]['sha256']
source_files=[p for p in(R/'tools/qualification').glob('*iq2-weight*')if p.is_file()]
source_files.extend(R/'tools/qualification'/p for p in ['iq2-real-route-gpu.hpp','iq2-feature-wide-real-graph.hpp','review-iq2-feature-wide.py','iq2-same-feature-qualifier.cmake'])
source_files.extend([R/'tools/qualification/iq2_weight_address_component/CMakeLists.txt',Path(__file__)])
result=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,performance_assessed=False,
    normal_default_changed=False,numerical_objects_recompiled=False,active_R580_unchanged=True,
    reused_numerical_objects={k:dict(path=str(v.relative_to(R)),sha256=sha(v))for k,v in objects.items()},
    numerical_symbols=symbols,fixtures=fixtures,route_header_sha256=sha(header),real_route_source_sha256=sha(routes),
    source_sha256={str(p.relative_to(R)):sha(p)for p in source_files},
    selected_archive_sha256=sha(archive),sanitizer_execution_pending=True,linked_image_audit_pending=True,
    actual_GPU_numerics_and_timing_pending=True,future_grant=False)
(H/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,fixtures=fixtures,numerical_objects_recompiled=False)),flush=True)
