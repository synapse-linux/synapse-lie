# SPDX-License-Identifier: MIT
"""Incremental normal shared delivery; no GPU execution or model access."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from elftools.elf.elffile import ELFFile

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/ssm-grid4-normal-r654'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
host=read(H/'host-checks.json');assert host['passed']
for name,want in host['source_sha256'].items():assert sha(R/name)==want,name
selected=read(E/'r648-hc-up-panel-normal-preparation/build-receipt.json')
accepted=read(E/'r653-ssm-grid4-fixed-model256k/decision.json')
assert accepted['retain_for_normal_delivery'] and accepted['selected']=='R648'
assert read(E/'r653-ssm-grid4-fixed-model256k/publication-verification.json')['passed']
qualified=read(E/'r650-ssm-grid4-fixed-preparation/ISA-audit-final.json')
pins=[*selected['archives'].values(),*selected['binaries'].values(),qualified['object'],qualified['image']]
for pin in pins:assert sha(R/pin['path'])==pin['sha256'],pin['path']
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,argv,cwd=R):
    argv=list(map(str,argv));cwd=Path(cwd)
    assert cwd.is_relative_to(R) and cwd.is_dir()
    with (H/(label+'.log')).open('xb') as f:
        code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=900).returncode
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-6000:],flush=True);raise SystemExit(code)

# These files and definitions come from the actual normal SSM+HC CMake binding.
normal=H/'binding-cases/normal/build'
rows=read(normal/'compile_commands.json')
owner=next(x for x in rows if x['file'].endswith('/hc-up-panel-view.hip'))
normal_definitions=[a for a in shlex.split(owner['command']) if a.startswith('-DLIE_QWEN_SSM_')]
assert set(normal_definitions)=={'-DLIE_QWEN_SSM_Q8_BUFFER_ENABLED=1',
    '-DLIE_QWEN_SSM_LDS_COLOUR_ENABLED=1','-DLIE_QWEN_SSM_GRID4_FIXED_ENABLED=1'}
generated={}
for directory,names in [('lie-ssm-grid4',['ssm-grid4-fixed-body.inc','ssm-grid4-fixed-kernel.inc']),
                        ('lie-hc-up-panel',['hc-up-panel-view-body.inc'])]:
    for name in names:
        source=normal/directory/name;target=B/name
        target.write_bytes(source.read_bytes());assert sha(source)==sha(target)
        generated[str(source.relative_to(R))]=sha(source)
recipe=next(x['argv'] for x in read(E/'r643-hc-up-panel-implementation/build-receipt.json')['commands'] if x['label']=='compile-view')
argv=[a.replace(str(R/'build/hc-up-panel-r643-attempt4'),str(B)) for a in recipe]
obj=B/'f16_projection.hip.o';argv[argv.index('-o')+1]=str(obj)
argv.append('-DLIE_QWEN_SSM_GRID4_FIXED_ENABLED=1')
assert all(x in argv for x in normal_definitions)
run('compile-normal-HIP',argv)

sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('isa',Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py'))
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
oldobj=B/'selected-view.hip.o'
oldobj.write_bytes(subprocess.check_output(['ar','p',R/selected['archives']['model']['path'],obj.name]))
oldimage=extract_codeobjects(oldobj,H/'selected-view-images')[0]
newimage=extract_codeobjects(obj,H/'normal-view-images')[0]
oldmeta={x['.name']:x for x in isa.metadata([oldimage])}
newmeta={x['.name']:x for x in isa.metadata([newimage])}
qimage=R/qualified['image']['path'];candidate=qualified['symbols']['candidate']
qmeta={x['.name']:x for x in isa.metadata([qimage])}
assert set(newmeta)==set(oldmeta)|{candidate}
for name in oldmeta:
    assert oldmeta[name]==newmeta[name],(name,'metadata')
    assert function_extent(oldimage,name)[1:]==function_extent(newimage,name)[1:],(name,'instructions')
assert qmeta[candidate]==newmeta[candidate]
assert function_extent(qimage,candidate)[1:]==function_extent(newimage,candidate)[1:]
(H/'GPU-function-identity.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
    all_existing_functions_and_metadata_exact=len(oldmeta),qualified_grid4_function_and_metadata_exact=True,
    old_image_sha256=sha(oldimage),new_image_sha256=sha(newimage),candidate=candidate),indent=2)+'\n')

archives={}
c17_recipes=read(E/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')['commands']
for role in ['core','matrix','model']:
    parent=R/selected['archives'][role]['path'];archive=B/parent.name
    run('copy-'+role,['cp','--reflink=auto',parent,archive])
    if role=='model':replacement=obj
    else:
        folder=B/role;folder.mkdir();replacement=folder/'qwen_ssm_component.c.o'
        recipe=next(x for x in c17_recipes if x['label']=='compile-C17-'+role)
        argv=list(recipe['argv']);argv[argv.index('-o')+1]=str(replacement)
        run('compile-C17-'+role,argv,Path(recipe['cwd']))
    run('bind-normal-'+role,['ar','r',archive,replacement])
    names=subprocess.check_output(['ar','t',parent],text=True).splitlines()
    actual=subprocess.check_output(['ar','t',archive],text=True).splitlines()
    assert actual==names and len(names)==len(set(names))
    for name in names:
        if name!=replacement.name:
            assert subprocess.check_output(['ar','p',archive,name])==subprocess.check_output(['ar','p',parent,name]),(role,name)
    archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members=[replacement.name])

replace={str(R/selected['archives'][role]['path']):str(R/archives[role]['path']) for role in archives}
binaries={};links={};fatbins={}
for role,recipe in selected['link_commands'].items():
    argv=[replace.get(a,a.replace(str(R/'build/hc-up-panel-normal-r648'),str(B))) for a in recipe['argv']]
    run('link-'+role,argv,Path(recipe['cwd']))
    binary=Path(argv[argv.index('-o')+1]);text=(B/(role+'-link.map')).read_text()
    for name in ['qwen_ssm_component.c.o','f16_projection.hip.o','hc-up-panel-entry.c.o','hc-up-panel-pack.hip.o']:
        a=archives['core' if name=='qwen_ssm_component.c.o' else 'model']['path']
        assert str(R/a)+'('+name+')' in text,(role,name)
    assert str(R/archives['matrix']['path'])+'(qwen_ssm_component.c.o)' not in text
    symbols=subprocess.check_output(['nm','--defined-only',binary],text=True)
    for name in ['lie_qwen_ssm_grid4_fixed_plan','lie_hip_qwen_f16_ssm_variant']:
        assert sum(x.split()[-1]==name for x in symbols.splitlines() if x.split())==1,(role,name)
    assert 'lie_hip_qwen_f16_ssm_variant_retained' not in symbols and 'lie_qualify_ssm_grid4_fixed' not in symbols
    assert b'LIE_DIAG_SSM_GRID4_FIXED' not in binary.read_bytes()
    with binary.open('rb') as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    run('masked-'+role,[binary,'--help'] if role=='server' else [binary,'--suite','core','--build-info'])
    binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
oldimages=extract_codeobjects(R/selected['binaries']['bench']['path'],H/'selected-complete-images')
newimages=extract_codeobjects(R/binaries['bench']['path'],H/'normal-complete-images')
expected=Counter(sha(x) for x in oldimages);expected[sha(oldimage)]-=1;expected[sha(newimage)]+=1
assert +expected==Counter(sha(x) for x in newimages) and len(oldimages)==len(newimages)==37
for pin in pins:assert sha(R/pin['path'])==pin['sha256'],pin['path']
for name,want in host['source_sha256'].items():assert sha(R/name)==want,name
out=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    incremental_normal_build=True,clean_full_product_build_claimed=False,
    source_automatic_prefill_enabled=True,normal_GPU_launch_verified=False,
    normal_GPU_model_comparison_pending=True,normal_R648_selected=True,
    no_private_comparison_entry_or_environment_in_normal=True,one_shared_C17_policy_owner=True,
    all_existing_GPU_functions_and_full_metadata_exact=True,qualified_R651_R653_grid4_function_and_metadata_exact=True,
    other36_complete_images_exact=True,all_other_archive_members_exact=True,
    normal_HC_panel_preserved=True,shared_bench_server_captured_fatbin=True,
    numerical_body_duplicated=False,precision_or_arithmetic_changed=False,
    measured_R653_AR_negative_guard_retained=True,MTP_paused=True,future_grant=False,goal_complete=False,
    host_checks_sha256=sha(H/'host-checks.json'),source_sha256=host['source_sha256'],generated_sha256=generated,
    commands=commands,archives=archives,binaries=binaries,link_commands=links,
    numerical_image=dict(path=str(newimage.relative_to(R)),sha256=sha(newimage)),
    shared_fatbin_sha256=next(iter(fatbins.values())),retained_GPU_functions=len(oldmeta))
(H/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries,normal_GPU_gate_pending=True)),flush=True)
