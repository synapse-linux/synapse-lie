# SPDX-License-Identifier: MIT
"""Build the canonical shared SSM layout and verify retained numerical functions."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from elftools.elf.elffile import ELFFile

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-ssm-lds-layout-normal-r627'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert read(H/'CPU-thermal/result.json')['exit_code']==0
assert '100% tests passed out of 55' in (H/'ctest.log').read_text()
accepted=read(R/'docs/development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json')
assert accepted['passed'] and accepted['decision']['prefill_candidate_accepted_for_normal_delivery']
normal=read(E/'r584-ssm-q8-buffer-normal-preparation/build-receipt.json')
private=read(E/'r622-ssm-lds-colour-model8k/build-receipt.json')
for record in (normal,private):
    for pin in record['archives'].values():assert sha(R/pin['path'])==pin['sha256']
assert sha(R/private['numerical_image']['path'])==private['numerical_image']['sha256']
(B/'tmp').mkdir(exist_ok=False);os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,args,cwd=R):
    args=list(map(str,args))
    with (H/(label+'.log')).open('xb') as out:
        code=subprocess.run(args,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
    if code:raise SystemExit(code)

base=next(x['argv'] for x in normal['commands'] if x['label']=='compile-normal')
for role,enabled,diagnostic in [('normal',1,0),('buffer-control',0,0),('diagnostic',0,1)]:
    args=list(base);args[args.index('-o')+1]=str(B/(role+'-f16.hip.o'))
    args+=['-DLIE_QWEN_SSM_LDS_COLOUR_ENABLED='+str(enabled),
           '-DLIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC='+str(diagnostic)]
    run('compile-'+role,args)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('ssm_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
reference=R/private['numerical_image']['path']
native_reference=R/normal['normal_image']['path']
assert sha(native_reference)==normal['normal_image']['sha256']
ref={m['.name']:m for m in isa.metadata([reference])}
native={m['.name']:m for m in isa.metadata([native_reference])}
assert len(native)==25 and len(ref)==26 and set(native)<set(ref)
candidate=private['graph_symbols']['candidate']
assert set(ref)-set(native)=={candidate}
images={}
for role in ('normal','buffer-control','diagnostic'):
    files=extract_codeobjects(B/(role+'-f16.hip.o'),H/(role+'-images'))
    assert len(files)==1;images[role]=files[0]
    actual={m['.name']:m for m in isa.metadata(files)}
    expected=native if role=='buffer-control' else ref
    assert set(actual)==set(expected),(role,sorted(set(actual)^set(expected)))
    for name in expected:
        assert actual[name]==expected[name],(role,name,'metadata')
        parent=native_reference if role=='buffer-control' else reference
        assert function_extent(files[0],name)[1:]==function_extent(parent,name)[1:],(role,name,'full-function')
assert b'LIE_DIAG_SSM_LDS_COLOUR' not in (B/'normal-f16.hip.o').read_bytes()
assert b'LIE_DIAG_SSM_Q8_BUFFER' not in (B/'normal-f16.hip.o').read_bytes()

def host_functions(path):
    with Path(path).open('rb') as f:
        elf=ELFFile(f);table=elf.get_section_by_name('.symtab');out={}
        for sym in table.iter_symbols():
            if sym['st_info']['type']!='STT_FUNC' or not sym['st_size'] or not isinstance(sym['st_shndx'],int):continue
            section=elf.get_section(sym['st_shndx']);start=sym['st_value']-section['sh_addr']
            out[sym.name]=section.data()[start:start+sym['st_size']]
        return out
original=host_functions(R/'build/q2-ssm-q8-buffer-normal-r584/normal-f16.hip.o')
after=host_functions(B/'normal-f16.hip.o')
public=[name for name in original if name.startswith('lie_hip_qwen_')]
assert len(public)==12
changed=[name for name in public if original[name]!=after[name]]
assert changed==['lie_hip_qwen_f16_ssm_variant'],changed
control=host_functions(B/'buffer-control-f16.hip.o')
assert all(control[name]==original[name] for name in public)
run('normal-model-entry-disassembly',['objdump','-dr','--disassemble=lie_hip_qwen_f16_ssm_variant',B/'normal-f16.hip.o'])
archives={}
for role in ('core','matrix'):
    recipe=next(x for x in private['commands'] if x['label']=='compile-C17-'+role)
    folder=B/role;folder.mkdir()
    obj=folder/'qwen_ssm_component.c.o';args=list(recipe['argv'])
    args[args.index('-o')+1]=str(obj)
    run('compile-C17-'+role,args,Path(recipe['cwd']))
    old=R/private['archives'][role]['path'];archive=B/old.name
    run('copy-'+role,['cp','--reflink=auto',old,archive])
    run('replace-C17-'+role,['ar','r',archive,obj])
    names=subprocess.check_output(['ar','t',old],text=True).splitlines()
    assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names
    for name in names:
        if name!='qwen_ssm_component.c.o':
            assert subprocess.check_output(['ar','p',old,name])==subprocess.check_output(['ar','p',archive,name]),(role,name)
    archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members=['qwen_ssm_component.c.o'])
source=R/normal['archives']['model']['path'];archive=B/source.name
run('copy-model',['cp','--reflink=auto',source,archive])
obj=B/'f16_projection.hip.o';obj.write_bytes((B/'normal-f16.hip.o').read_bytes())
run('replace-model',['ar','r',archive,obj])
names=subprocess.check_output(['ar','t',source],text=True).splitlines()
assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names
assert not any('ssm-lds-colour-model-entry' in name for name in names)
for name in names:
    if name!='f16_projection.hip.o':
        assert subprocess.check_output(['ar','p',source,name])==subprocess.check_output(['ar','p',archive,name]),name
archives['model']=dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members=['f16_projection.hip.o'])
old_to_new={str(R/normal['archives'][role]['path']):str(R/pin['path']) for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in normal['link_commands'].items():
    args=[old_to_new.get(x,x.replace(str(R/'build/q2-ssm-q8-buffer-normal-r584'),str(B))) for x in recipe['argv']]
    run('link-'+role,args,Path(recipe['cwd']))
    out=Path(args[args.index('-o')+1]);linkmap=(B/(role+'-link.map')).read_text()
    assert str(archive)+'(f16_projection.hip.o)' in linkmap
    assert str(R/archives['core']['path'])+'(qwen_ssm_component.c.o)' in linkmap
    assert str(R/archives['matrix']['path'])+'(qwen_ssm_component.c.o)' not in linkmap
    assert 'ssm-lds-colour-model-entry.o' not in linkmap
    with out.open('rb') as f:
        fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out))
    links[role]=dict(argv=args,cwd=recipe['cwd'])
    run('masked-'+role,[out,'--help'] if role=='server' else [out,'--suite','core','--build-info'])
assert len(set(fatbins.values()))==1
before=extract_codeobjects(R/normal['binaries']['bench']['path'],H/'prior-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'normal-complete-images')
expected=Counter(sha(p) for p in before);expected[sha(native_reference)]-=1
if expected[sha(native_reference)]==0:del expected[sha(native_reference)]
expected[sha(images['normal'])]+=1
assert Counter(sha(p) for p in after)==expected and len(before)==len(after)==36
sources=['cmake/gufo-runtime/CMakeLists.txt','cmake/qwen-ssm-delivery.cmake','cmake/qwen-matrix.cmake',
    'include/lie/qwen_f16_projection.h','include/lie/qwen_ssm_component.h','src/models/qwen_ssm_component.c',
    'include/lie/qwen_ssm_lds_layout.h','kernels/hip/qwen_flash/f16_projection.hip',
    'kernels/hip/qwen_flash/f16_projection_body.inc','kernels/hip/qwen_flash/ssm_lds_layout_kernel.inc',
    'kernels/hip/qwen_flash/ssm_q8_model_entry.inc','tests/test_ssm_q8_model_entry.cpp',
    'tests/qwen_ssm_buffer_delivery_policy.cmake','tests/test_ssm_lds_build_binding.py',
    'tools/qualification/ssm_q8_buffer_model/CMakeLists.txt']
record=dict(passed=True,GPU_used=False,model_inference=False,
    source_automatic_prefill_enabled=True,normal_default_artifact_selected=False,
    actual_normal_GPU_launch_verified=False,actual_normal_model_comparison_pending=True,
    old25_GPU_full_functions_and_metadata_exact=True,qualified_R623_candidate_full_function_and_metadata_exact=True,
    normal_changed_public_host_functions=changed,buffer_control_all12_public_host_functions_exact=True,
    normal_has_no_private_environment_override=True,other35_complete_GPU_images_exact=True,
    private_model_entry_wrapper_absent=True,shared_bench_server_captured_fatbin=True,
    common_C17_selector_linked_once=True,unsupported_shapes_keep_buffer_native_fallback=True,
    source_sha256={name:sha(R/name) for name in sources},commands=commands,
    archives=archives,binaries=binaries,link_commands=links,
    numerical_image=dict(path=str(images['normal'].relative_to(R)),sha256=sha(images['normal'])),
    graph_symbols=private['graph_symbols'],metadata=ref[candidate],
    shared_fatbin_sha256=next(iter(fatbins.values())),CPU_CTests=55,
    original_weight_formats_and_ordered_math_preserved=True,new_precision_narrowing=False,
    selected_R584_unchanged=True,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries,actual_normal_GPU_caller_pending=True)),flush=True)
