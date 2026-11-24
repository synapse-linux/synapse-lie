# SPDX-License-Identifier: MIT
"""Link one shared C17/model address-only comparison against the selected parent."""
import ast
from collections import Counter
import hashlib,importlib.util,json,os,shlex,struct,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/q2-ssm-q8-buffer-model-r579'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
resume=sys.argv[1:]==['--resume-host-audit']
assert not sys.argv[1:] or resume
if resume:
    first=read(H/'first-host-audit-failure.json')
    assert first['actual_exit_code']==1 and first['compiled_commands_exit_codes']==[0]*4
    for n,w in first['source_sha256'].items():assert sha(R/n)==w,n
    for n,w in first['object_sha256'].items():assert sha(R/n)==w,n
assert read(H/'CPU-thermal/result.json')['exit_code']==0
assert all(row['actual_exit_code']==0 for row in read(H/'host-commands.json'))
parent=read(E/'r509-hc-moe-normal-delivery-preparation/build-receipt.json')
qualified=read(R/'docs/development/validation/qwen-ssm-q8-native-address-preparation-2026-10-29.json')
component=read(R/'docs/development/validation/qwen-ssm-q8-address-component-2026-10-29.json')
assert component['passed'] and component['exact_independent_CPU_replay']
assert component['timing']['buffer32']['selected_for_model_followup']
for pin in [*parent['binaries'].values(),parent['model_archive'],parent['core_archive'],parent['matrix_archive']]:
    assert sha(R/pin['path'])==pin['sha256'],pin['path']
if not resume:
    for name in ('tmp','core','matrix'):(B/name).mkdir(exist_ok=False)
os.environ['TMPDIR']=str(B/'tmp');commands=read(H/'build-commands.json') if resume else []
def run(label,argv,cwd=R):
    argv=list(map(str,argv))
    saved=next((r for r in commands if r['label']==label),None) if resume else None
    if saved is not None:
        assert saved['argv']==argv and saved['cwd']==str(cwd) and saved['actual_exit_code']==0
        print(label,'reuse exact object',flush=True);return
    with (H/(label+'.log')).open('xb') as out:
        code=subprocess.run(argv,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,code,flush=True)
    if code:raise SystemExit(code)

rows=read(R/'build/q2-ssm-q8-native-address-r576/compile_commands.json')
base=shlex.split(next(row['command'] for row in rows if row['file'].endswith('attention_fixed_surface.hip')))
for role,value in [('normal',0),('candidate',1)]:
    argv=list(base);argv[argv.index('-o')+1]=str(B/('normal-f16.hip.o' if value==0 else 'f16_projection.hip.o'))
    argv.append('-DLIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC='+str(value));run('compile-'+role,argv)
previous=read(E/'r502-hc-moe-issue-fence-model/build-receipt.json')
recipes=dict(core=read(E/'r502-hc-moe-issue-fence-model/compile-core-owner.json'),
    matrix=next(row for row in previous['compiler_commands'] if row['label']=='compile-shared-C17-selector'))
for role,recipe in recipes.items():
    argv=list(recipe['argv']);argv[argv.index('-o')+1]=str(B/role/'qwen_f16_projection.c.o')
    argv[-1]=str(R/'src/models/qwen_f16_projection.c');run('compile-C17-'+role,argv,Path(recipe['cwd']))

sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('ssm_model_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
selected=H/'selected-f16_projection.hip.o'
selected_bytes=subprocess.check_output(['ar','p',str(R/parent['model_archive']['path']),'f16_projection.hip.o'])
if resume:assert selected.read_bytes()==selected_bytes
else:selected.write_bytes(selected_bytes)
images={}
for role,obj in [('selected',selected),('normal',B/'normal-f16.hip.o'),('candidate',B/'f16_projection.hip.o')]:
    found=sorted((H/(role+'-images')).glob('co*.hsaco')) if resume else extract_codeobjects(obj,H/(role+'-images'))
    assert len(found)==1;images[role]=found[0]
md={role:{m['.name']:m for m in isa.metadata([image])} for role,image in images.items()}
assert len(md['selected'])==len(md['normal'])==24 and len(md['candidate'])==25
for name in md['selected']:
    for role in ('normal','candidate'):
        assert md[role][name]==md['selected'][name],(role,name)
        assert function_extent(images[role],name)[1:]==function_extent(images['selected'],name)[1:],(role,name)
buffer=qualified['resources']['buffer32']['symbol'];assert set(md['candidate'])-set(md['selected'])=={buffer}
qualified_image=R/qualified['images']['candidate']['path']
assert sha(qualified_image)==qualified['images']['candidate']['sha256']
assert md['candidate'][buffer]==qualified['resources']['buffer32']['metadata']
assert function_extent(images['candidate'],buffer)[1:]==function_extent(qualified_image,buffer)[1:]
node=next(n for n in ast.parse((E/'r155-ssm-input-late/isa-compare.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='functions')
scope=dict(struct=struct);exec(compile(ast.Module(body=[node],type_ignores=[]),'<retained ELF reader>','exec'),scope);functions=scope['functions']
old_host=functions(selected);normal_host=functions(B/'normal-f16.hip.o');candidate_host=functions(B/'f16_projection.hip.o')
public=[n for n in old_host if n.startswith('lie_hip_qwen_')];assert len(public)==12
assert all(normal_host[n]==old_host[n] for n in public)
changed=[n for n in public if candidate_host[n]!=old_host[n]]
assert changed==['lie_hip_qwen_f16_ssm','lie_hip_qwen_f16_ssm_variant'],changed
wrapper=(H/'lie_hip_qwen_f16_ssm-host-ASM.log').read_text()
variant=(H/'lie_hip_qwen_f16_ssm_variant-host-ASM.log').read_text()
assert wrapper.count('lie_qwen_f16_ssm_buffer_select')==0
assert wrapper.count('R_X86_64_PLT32\tlie_hip_qwen_f16_ssm_variant-0x4')==1
assert variant.count('lie_qwen_f16_ssm_buffer_select')==1
assert b'LIE_DIAG_SSM_Q8_BUFFER' not in (B/'normal-f16.hip.o').read_bytes()
archives={}
for role,key,member,obj in [('model','model_archive','f16_projection.hip.o',B/'f16_projection.hip.o'),
    ('core','core_archive','qwen_f16_projection.c.o',B/'core/qwen_f16_projection.c.o'),
    ('matrix','matrix_archive','qwen_f16_projection.c.o',B/'matrix/qwen_f16_projection.c.o')]:
    source=R/parent[key]['path'];out=B/source.name
    run('copy-'+role,['cp','--reflink=auto',source,out]);run('replace-'+role,['ar','r',out,obj])
    members=subprocess.check_output(['ar','t',str(source)],text=True).splitlines()
    assert members==subprocess.check_output(['ar','t',str(out)],text=True).splitlines()
    changes=[n for n in members if subprocess.check_output(['ar','p',str(source),n])!=subprocess.check_output(['ar','p',str(out),n])]
    assert changes==[member],(role,changes)
    if role!='model':
        old_obj=H/('selected-'+role+'-'+member);old_obj.write_bytes(subprocess.check_output(['ar','p',str(source),member]))
        old,new=functions(old_obj),functions(obj)
        assert all(new[n]==bits for n,bits in old.items()),role
        added={'lie_qwen_f16_ssm_buffer_select','lie_qwen_f16_ssm_full_tokens_plan_make'}
        if role=='matrix':added.add('lie_ssm_q8_source_span')
        assert set(new)-set(old)==added,(role,sorted(set(new)-set(old)))
    archives[role]=dict(path=str(out.relative_to(R)),sha256=sha(out),changed_members=changes)
mapping={str(R/parent[key]['path']):str(R/archives[role]['path']) for role,key in [('model','model_archive'),('core','core_archive'),('matrix','matrix_archive')]}
parent_build=R/'build/q2-hc-moe-normal-candidate-r509';binaries={};links={};fatbins={};identities={}
for role,recipe in parent['link_commands'].items():
    argv=[mapping.get(a,a.replace(str(parent_build),str(B))) for a in recipe['argv']]
    run('link-'+role,argv,Path(recipe['cwd']));out=Path(argv[argv.index('-o')+1]);linkmap=(B/(role+'-link.map')).read_text()
    for needle in (str(R/archives['model']['path'])+'(f16_projection.hip.o)',
        str(R/archives['core']['path'])+'(qwen_f16_projection.c.o)','lie_qwen_f16_ssm_buffer_select'):
        assert needle in linkmap,needle
    assert str(R/archives['matrix']['path'])+'(qwen_f16_projection.c.o)' not in linkmap
    with out.open('rb') as stream:fatbins[role]=hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=argv,cwd=recipe['cwd'])
    run('masked-'+role,[out,'--help'] if role=='server' else [out,'--suite','core','--build-info'])
    identities[role]=(H/('masked-'+role+'.log')).read_text()
assert len(set(fatbins.values()))==1
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'selected-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'candidate-complete-images')
want=Counter(sha(p) for p in before);want[sha(images['selected'])]-=1
if want[sha(images['selected'])]==0:del want[sha(images['selected'])]
want[sha(images['candidate'])]+=1
assert Counter(sha(p) for p in after)==want and len(before)==len(after)==36
paths=['include/lie/qwen_f16_projection.h','src/models/qwen_f16_projection.c','include/lie/qwen_ssm_q8_address.h',
    'kernels/hip/qwen_flash/f16_projection.hip','kernels/hip/qwen_flash/ssm_q8_model_entry.inc',
    'kernels/hip/qwen_flash/ssm_q8_address_kernel.inc','kernels/hip/qwen_flash/ssm_q8_buffer.hpp',
    'kernels/hip/qwen_flash/f16_projection_body.inc','tools/qualification/ssm-q8-address.h',
    'tools/qualification/ssm-q8-native-offset.h','tools/qualification/ssm-q8-buffer-load.hpp',
    'tools/qualification/ssm-q8-native-address-probe.hip','tests/test_ssm_q8_model_entry.cpp',
    'tools/qualification/ssm_q8_buffer_model/CMakeLists.txt','cmake/gufo-runtime/CMakeLists.txt','cmake/qwen-matrix.cmake']
record=dict(passed=True,GPU_used=False,model_inference=False,normal_default_changed=False,
    actual_model_launch_verified=False,model_performance_measured=False,shared_bench_server_captured=True,
    old24_GPU_functions_and_full_metadata_exact=True,buffer_GPU_function_and_metadata_exact_to_R578=True,
    other35_complete_GPU_images_exact=True,old_C17_core_and_matrix_functions_exact=True,
    existing_R510_CPU_full_token_planner_retained_unselected=True,
    all12_normal_public_numerical_entries_exact=True,matched_public_entry_changes=changed,
    original_formats_preserved=True,new_precision_narrowing=False,
    source_sha256={n:sha(R/n) for n in paths},commands=commands,binaries=binaries,link_commands=links,archives=archives,
    candidate_image=dict(path=str(images['candidate'].relative_to(R)),sha256=sha(images['candidate']),bytes=images['candidate'].stat().st_size),
    buffer_kernel_symbol=buffer,qualified_R578_image_sha256=sha(qualified_image),shared_fatbin_sha256=next(iter(fatbins.values())),
    masked_preflight_identities=identities,inherited_build_info_is_not_new_source_identity=True,
    selected_normal_binaries_unchanged=True,MTP_optimization_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,shared_bench_server_captured=True,binaries=binaries,other35_images_exact=True)),flush=True)
