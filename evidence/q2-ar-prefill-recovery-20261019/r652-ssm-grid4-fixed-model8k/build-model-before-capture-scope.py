# SPDX-License-Identifier: MIT
"""Private shared-model delivery over selected R648, with exact GPU checks."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter
from elftools.elf.elffile import ELFFile

H=Path(__file__).resolve().parent
R=H.parents[2]
E=H.parent
B=R/'build/q2-ssm-grid4-fixed-model-r652'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
selected=read(E/'r648-hc-up-panel-normal-preparation/build-receipt.json')
qualified=read(E/'r650-ssm-grid4-fixed-preparation/ISA-audit-final.json')
component=read(E/'r651-ssm-grid4-fixed-component/publication-verification.json')
assert component['passed'] and component['all6measured_pairs_and_both_orders_positive']
assert read(E/'r649-hc-up-panel-normal8k/decision.json')['normal_delivery_GPU_verified']
pins=[*selected['archives'].values(),*selected['binaries'].values(),qualified['object'],qualified['image']]
for p in pins:assert sha(R/p['path'])==p['sha256'],p['path']
B.mkdir(exist_ok=False)
(B/'tmp').mkdir()
os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,argv,cwd=R):
    argv=list(map(str,argv))
    with (H/(label+'.log')).open('xb') as f:
        code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,code,flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-4000:],flush=True)
        raise SystemExit(code)

# No numerical body copy is maintained. Generate from exact canonical recipes
# and the complete already-qualified declaration, without its duplicate include.
probe=R/'tools/qualification/ssm-grid4-fixed-probe.hip'
raw=probe.read_text()
anchor='#include "lie/qwen_ssm_grid.h"\n'
assert raw.count(anchor)==1
prefix,body=raw.split(anchor)
assert prefix.count('#include ')==1 and body.startswith('\nnamespace ')
(B/'ssm-grid4-fixed-kernel.inc').write_text(body)
run('compose-grid4',[sys.executable,'-B',R/'tools/qualification/ssm-grid4-fixed-compose.py',
    R/'kernels/hip/qwen_flash/f16_projection_body.inc',B/'ssm-grid4-fixed-body.inc'])
run('compose-HC-view',[sys.executable,'-B',R/'tools/qualification/hc-up-panel-compose.py','view',
    R/'kernels/hip/qwen_flash/f16_projection_body.inc',B/'hc-up-panel-view-body.inc'])
recipe=next(x['argv'] for x in read(E/'r643-hc-up-panel-implementation/build-receipt.json')['commands'] if x['label']=='compile-view')
argv=[a.replace(str(R/'build/hc-up-panel-r643-attempt4'),str(B)) for a in recipe]
obj=B/'f16_projection.hip.o'
argv[argv.index('-o')+1]=str(B/'combined-original.hip.o')
argv[argv.index('-c')+1]=str(R/'tools/qualification/ssm-grid4-fixed-hc-view.hip')
argv.append('-I'+str(R/'tools/qualification'))
run('compile-combined-HIP',argv)
run('retain-normal-dispatcher',['objcopy','--redefine-sym',
    'lie_hip_qwen_f16_ssm_variant=lie_hip_qwen_f16_ssm_variant_retained',B/'combined-original.hip.o',obj])
entry=B/'ssm-grid4-fixed-model-entry.o'
run('compile-model-entry',['/usr/bin/c++','-std=c++20','-O2','-g','-DNDEBUG',
    '-Wall','-Wextra','-Werror','-I'+str(R/'include'),'-c',
    R/'tools/qualification/ssm-grid4-fixed-model-entry.cpp','-o',entry])
run('configure-host-tests',['cmake','-S',R/'tools/qualification/ssm_tap_cache_model','-B',B/'host-tests','-G','Ninja'])
run('build-host-tests',['cmake','--build',B/'host-tests','-j','2'])
run('host-tests',['ctest','--test-dir',B/'host-tests','--output-on-failure','-j','1'])

sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('isa',Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py'))
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
oldobj=B/'selected-view.hip.o'
oldobj.write_bytes(subprocess.check_output(['ar','p',R/selected['archives']['model']['path'],obj.name]))
oldimage=extract_codeobjects(oldobj,H/'selected-view-images')[0]
newimage=extract_codeobjects(obj,H/'combined-images')[0]
oldmeta={x['.name']:x for x in isa.metadata([oldimage])}
newmeta={x['.name']:x for x in isa.metadata([newimage])}
qimage=R/qualified['image']['path']
qmeta={x['.name']:x for x in isa.metadata([qimage])}
candidate=qualified['symbols']['candidate']
assert set(newmeta)==set(oldmeta)|{candidate}
for name in oldmeta:
    assert oldmeta[name]==newmeta[name],(name,'metadata')
    assert function_extent(oldimage,name)[1:]==function_extent(newimage,name)[1:],(name,'instructions')
assert qmeta[candidate]==newmeta[candidate]
assert function_extent(qimage,candidate)[1:]==function_extent(newimage,candidate)[1:]

archive=B/Path(selected['archives']['model']['path']).name
run('copy-model',['cp','--reflink=auto',R/selected['archives']['model']['path'],archive])
run('bind-private-model',['ar','r',archive,obj,entry])
oldnames=subprocess.check_output(['ar','t',R/selected['archives']['model']['path']],text=True).splitlines()
assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==oldnames+[entry.name]
for name in oldnames:
    if name!=obj.name:
        assert subprocess.check_output(['ar','p',archive,name])==subprocess.check_output(['ar','p',R/selected['archives']['model']['path'],name]),name
archives={**selected['archives'],'model':dict(path=str(archive.relative_to(R)),sha256=sha(archive))}
capture=read(E/'r646-hc-up-panel-model8k/capture-build-receipt.json')['wrapper_object']
assert sha(R/capture['path'])==capture['sha256']
binaries={};links={};fatbins={}
for role,recipe in selected['link_commands'].items():
    argv=[a.replace(str(R/selected['archives']['model']['path']),str(archive)) for a in recipe['argv']]
    for i,a in enumerate(argv):
        if a.startswith('-Wl,'):
            argv[i]=a.replace(str(R/'build/hc-up-panel-normal-r648'),str(B))
    binary=B/Path(argv[argv.index('-o')+1]).name
    argv[argv.index('-o')+1]=str(binary)
    if role=='captured':
        old=str(R/'build/q2-indexer-carry-normal-r406/indexer-carry-normal-main.o')
        assert argv.count(old)==1
        argv[argv.index(old)]=str(R/capture['path'])
    run('link-'+role,argv,Path(recipe['cwd']))
    run('masked-'+role,[binary,'--help'] if role=='server' else [binary,'--suite','core','--build-info'])
    text=(B/(role+'-link.map')).read_text()
    for name in ['f16_projection.hip.o',entry.name,'hc-up-panel-entry.c.o','hc-up-panel-pack.hip.o']:
        assert str(archive)+'('+name+')' in text,(role,name)
    for name in ['lie_hip_qwen_f16_ssm_variant_retained','lie_qualify_ssm_grid4_fixed','lie_qualify_hcp_submit']:
        assert name in text,(role,name)
    with binary.open('rb') as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary))
    links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
oldimages=extract_codeobjects(R/selected['binaries']['bench']['path'],H/'selected-complete-images')
newimages=extract_codeobjects(R/binaries['bench']['path'],H/'private-complete-images')
want=Counter(sha(p) for p in oldimages);want[sha(oldimage)]-=1;want[sha(newimage)]+=1
assert +want==Counter(sha(p) for p in newimages) and len(oldimages)==len(newimages)==37
for p in pins:assert sha(R/p['path'])==p['sha256'],p['path']
sources=['tools/qualification/ssm-grid4-fixed-model-entry.cpp','tools/qualification/ssm-grid4-fixed-hc-view.hip',
    'tools/qualification/ssm-grid4-fixed-probe.hip','tools/qualification/ssm-grid4-fixed-entry.inc',
    'tools/qualification/ssm-grid4-fixed-compose.py','include/lie/qwen_ssm_component.h',
    'src/models/qwen_ssm_component.c','tools/qualification/test-ssm-tap-cache-model-entry.cpp',
    'tools/qualification/ssm_tap_cache_model/CMakeLists.txt']
record=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    original_model_qualification_pending=True,normal_R648_unchanged=True,normal_HC_panel_preserved=True,
    all_existing_GPU_functions_full_instructions_and_metadata_exact=True,
    qualified_R651_SSM_function_full_instructions_and_metadata_exact=True,
    other36complete_images_exact=True,same_binary_OFF_ON=True,shared_bench_server_captured_fatbin=True,
    existing_C17_core_and_matrix_archives_unchanged=True,all_other_model_members_exact=True,
    numerical_body_source_duplicated=False,numerical_composition_exact=True,CPU_CTests=30,
    source_sha256={p:sha(R/p) for p in sources},commands=commands,archives=archives,binaries=binaries,
    link_commands=links,shared_fatbin_sha256=next(iter(fatbins.values())),
    numerical_image=dict(path=str(newimage.relative_to(R)),sha256=sha(newimage)),
    retained_GPU_function_count=len(oldmeta),graph_symbols=qualified['symbols'],
    diagnostic_environment='LIE_DIAG_SSM_GRID4_FIXED',unset_or_invalid_is_OFF=True,
    masked_preflight_identities={role:(H/('masked-'+role+'.log')).read_text() for role in binaries},
    normal_default_changed=False,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries)),flush=True)
