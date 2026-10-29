# SPDX-License-Identifier: MIT
"""Link the immutable native/row-coordinate/pack objects, GPU masked."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
R=H.parents[2]
A=H/'qualifier';B=R/'build/q2-panel-row-qualifier-r564'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
proof=read(H/'ISA-proof.json');assert proof['passed'] and not proof['GPU_used']
assert proof['source_and_build_receipt_sha256']==sha(H/'build-result.json')
source=read(H/'build-result.json')
for name,digest in source['source_sha256'].items():assert sha(R/name)==digest,name
A.mkdir(exist_ok=False);B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
objects=dict(CONTROL=proof['entries']['native']['object'],CANDIDATE=source['candidate'],
    PACK=read(H.parent/'r549-q2-weight-panel-preparation/ISA-proof.json')['objects']['candidate'])
commands=[]
def run(label,argv,expected=0):
    argv=list(map(str,argv))
    with (A/(label+'.log')).open('xb') as out:
        p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode,expected_exit_code=expected))
    (A/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,p.returncode,flush=True)
    if p.returncode!=expected:raise SystemExit(p.returncode or 1)
run('compose',[sys.executable,'-B',R/'tools/qualification/prepare-q2-panel-row-qualifier.py',B/'source'])
config=['cmake','-G','Ninja','-S',B/'source','-B',B/'linked',
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_C_COMPILER=/usr/bin/cc',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
for role,pin in objects.items():
    assert sha(R/pin['path'])==pin['sha256'],role
    config+=['-DLIE_Q2_'+role+'_OBJECT='+str(R/pin['path']),'-DLIE_Q2_'+role+'_SHA256='+pin['sha256']]
run('configure',config)
run('build',['cmake','--build',B/'linked','--parallel','2'])
run('CTest',['ctest','--test-dir',B/'linked','-V','--output-on-failure'])
run('reader',[sys.executable,'-B',R/'tools/qualification/test-q2-panel-native-review.py'])
exe=B/'linked/lie-q2-panel-native-qualify'
run('masked-preflight',[exe,'--build-info'])
expected=dict(operator='q2-native-panel',target='gfx1151',synthetic=True,model_inference=False,banks=48,stored_k=768,logical_k=640)
assert read(A/'masked-preflight.log')==expected
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images={role:extract_codeobjects(R/pin['path'],A/(role.lower()+'-images')) for role,pin in objects.items()}
assert all(len(v)==1 for v in images.values())
linked=extract_codeobjects(exe,A/'linked-images')
expected_images={sha(v[0]):v[0] for v in images.values()}
assert len(linked)==len(expected_images)==3 and {sha(p) for p in linked}==set(expected_images)
for p in linked:assert p.read_bytes()==expected_images[sha(p)].read_bytes()
for role,needle in (('CONTROL','native'),('CANDIDATE','candidate')):
    assert sha(images[role][0])==proof['entries'][needle]['image_sha256']
record=dict(passed=True,GPU_used=False,CPU_only=True,numerical_objects_recompiled=False,
    fixture=dict(path=str(exe.relative_to(R)),sha256=sha(exe)),objects=objects,
    images={role:dict(path=str(v[0].relative_to(R)),sha256=sha(v[0]),bytes=v[0].stat().st_size) for role,v in images.items()},
    complete_linked_images_exact=True,graph_CTests=2,graph_refusals_per_test=40,reader_tests=5,
    full_GPU_outputs_verified=False,GPU_graph_verified=False,performance_measured=False,
    masked_preflight=expected,commands=commands,source_composition=read(B/'source/source-proof.json'),
    image_role_purpose=dict(parent='original row-major scalar control',candidate='panel scalar row-coordinate consumer',carry='unchanged integer pack'),
    source_sha256={**source['source_sha256'],**source['retained_source_sha256'],
        'tools/qualification/prepare-q2-panel-row-qualifier.py':sha(R/'tools/qualification/prepare-q2-panel-row-qualifier.py')},
    future_grant=False)
(H/'qualifier-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,fixture=record['fixture'],complete_images=3)),flush=True)
