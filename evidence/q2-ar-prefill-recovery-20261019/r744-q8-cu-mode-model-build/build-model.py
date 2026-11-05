# SPDX-License-Identifier: MIT
"""Link the exact qualified CU module through one shared C17 owner in three clients."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

W=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
c=read(W/'contract.json');parent=read(W/'parent-build-receipt.json');B=W/'build/model';B.mkdir(parents=True)
for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256'],pin['path']
assert sha(W/'candidate.o')==c['candidate_object_sha256']
commands=[]
def run(label,argv,cwd=W):
    argv=list(map(str,argv))
    with (W/(label+'.stdout')).open('xb')as out,(W/(label+'.stderr')).open('xb')as err:
        child=subprocess.run(argv,cwd=cwd,stdout=out,stderr=err,timeout=600)
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=child.returncode))
    (W/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    assert child.returncode==0,label
    print(json.dumps(dict(label=label,actual_exit_code=child.returncode)),flush=True)
    return argv
bound=B/'q8-cu-mode-qualified.o'
run('bind-exact-host-key',['/usr/bin/objcopy','--redefine-sym',c['candidate_symbol']+'=lie_q8_cu_mode_host_key',
    '--globalize-symbol=lie_q8_cu_mode_host_key',W/'candidate.o',bound])
sys.path.insert(0,str(W/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images=extract_codeobjects(bound,W/'bound-images')
assert len(images)==1 and sha(images[0])==c['candidate_image_sha256']
run('configure-host',['/usr/bin/cmake','-S',W/'tools/qualification/q8_cu_mode_model','-B',B/'host','-G','Ninja',
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DLIE_Q8_CU_BOUND_OBJECT='+str(bound),
    '-DLIE_Q8_CU_BOUND_OBJECT_SHA256='+sha(bound)])
run('build-host',['/usr/bin/cmake','--build',B/'host','--parallel','2'])
run('ctest-host',['/usr/bin/ctest','--test-dir',B/'host','--output-on-failure','--output-junit',W/'ctest.xml'])
tests=ET.parse(W/'ctest.xml').getroot().findall('testcase')
assert len(tests)==13 and not any(x.find(tag)is not None for x in tests for tag in ('failure','error','skipped'))
submit=list((B/'host').rglob('q8-cu-mode-model-submit.c.o'))
submit=[p for p in submit if 'q8_cu_submit.dir' in str(p)]
residency=list((B/'host').rglob('q8-cu-mode-model-residency.hip.o'))
assert len(submit)==len(residency)==1
assert '.hip_fatbin' not in subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(residency[0])],text=True)
compiled=read(B/'host/compile_commands.json')
assert all(Path(x['file']).name in {'q8-cu-mode-model-submit.c','q8-cu-mode-model-residency.hip',
    'test-q8-cu-mode-model.c','test-q8-cu-mode-model-key.cpp','qwen_vector.c'} for x in compiled)
binaries={};links={};fatbins={}
original=c['parent_workspace']+'/build/attention-tagged-normal-r718'
for role,recipe in parent['link_commands'].items():
    argv=list(recipe['argv'])
    for i,item in enumerate(argv):
        if i==argv.index('-o')+1 or item.startswith(('-Wl,-Map=','-Wl,--dependency-file=')):
            argv[i]=item.replace(original,str(B))
    argv[1:1]=['-Wl,--wrap=lie_hip_qwen_q8_vector_k_cooperative',str(submit[0]),str(residency[0]),str(bound)]
    run('link-'+role,argv,cwd=recipe['cwd'])
    binary=Path(argv[argv.index('-o')+1]);mapfile=B/(role+'-link.map');mapped=mapfile.read_text()
    for needle in ('__wrap_lie_hip_qwen_q8_vector_k_cooperative','lie_qualify_q8_cu_mode',
                   'lie_q8_cu_mode_host_key','lie_q8_cu_mode_model_resident'):assert needle in mapped,needle
    codeobjects=extract_codeobjects(binary,W/('model-images-'+role))
    assert Counter(sha(p)for p in codeobjects)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
    raw=B/(role+'-fatbin.bin')
    run('fatbin-'+role,['/usr/bin/objcopy','-O','binary','--only-section=.hip_fatbin',binary,raw])
    fatbins[role]=sha(raw)
    run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
    binaries[role]=dict(path=str(binary.relative_to(W)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256'],pin['path']
receipt=dict(passed=True,GPU_used=False,model_inference=False,numerical_objects_recompiled=False,
    executor_object_unchanged=True,all_original_model_archives_unchanged=True,actual_CTests=13,
    actual_linked_host_key_intercepted=True,stored_key_value_refused=True,shared_C17_phase_owner=True,
    shared_bench_server_captured_composition=True,all38_selected_images_exact=True,
    qualified_candidate_image_exact=True,shared_fatbin_sha256=next(iter(fatbins.values())),
    binaries=binaries,link_commands=links,candidate_image_sha256=c['candidate_image_sha256'],
    candidate_object_sha256=c['candidate_object_sha256'],candidate_symbol=c['candidate_symbol'],
    parent_archives_unchanged=True,normal_default_changed=False,model_GPU_launch_verified=False,
    model_performance_measured=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_CTests=13,binaries=binaries,GPU_used=False)))
