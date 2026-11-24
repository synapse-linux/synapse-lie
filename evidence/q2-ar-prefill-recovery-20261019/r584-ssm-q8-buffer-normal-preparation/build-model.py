# SPDX-License-Identifier: MIT
"""Build normal automatic delivery without changing the accepted numerical body."""
from pathlib import Path
from collections import Counter
import ast,hashlib,importlib.util,json,os,struct,subprocess,sys
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-ssm-q8-buffer-normal-r584'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
resume=sys.argv[1:]==['--resume-after-host-audit']
assert not sys.argv[1:]or resume
if resume:
    failure=read(H/'first-host-audit-failure.json');assert failure['actual_exit_code']==1
    for name,want in {**failure['source_sha256'],**failure['object_sha256']}.items():assert sha(R/name)==want,name
assert read(H/'CPU-thermal/result.json')['exit_code']==0
assert '100% tests passed out of 33'in(H/'CTest.log').read_text()
prior=read(E/'r579-ssm-q8-buffer-model-preparation/build-receipt.json')
accepted=read(R/'docs/development/validation/qwen-ssm-q8-buffer-model256k-2026-10-29.json')
assert accepted['passed']and accepted['accepted_for_normal_prefill_delivery']
assert not accepted['automatic_normal_delivery_accepted']
for pin in [*prior['binaries'].values(),*prior['archives'].values()]:assert sha(R/pin['path'])==pin['sha256']
if not resume:(B/'tmp').mkdir(exist_ok=False)
os.environ['TMPDIR']=str(B/'tmp')
commands=read(H/'build-commands.json')if resume else[]
def run(label,args,cwd=R):
    args=list(map(str,args))
    previous=next((x for x in commands if x['label']==label),None)if resume else None
    if previous is not None:
        assert previous==dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=0)
        print(json.dumps(dict(reused=label,exact_hash_verified=True)),flush=True);return
    with(H/(label+'.log')).open('xb')as out:code=subprocess.run(args,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
    if code:raise SystemExit(code)
base=next(x['argv']for x in prior['commands']if x['label']=='compile-normal')
for role,enabled,diagnostic in [('normal',1,0),('fallback',0,0),('diagnostic',0,1)]:
    args=[x for x in base if not x.startswith('-DLIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=')]
    args[args.index('-o')+1]=str(B/(role+'-f16.hip.o'))
    args+=['-DLIE_QWEN_SSM_Q8_BUFFER_ENABLED='+str(enabled),'-DLIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC='+str(diagnostic)]
    run('compile-'+role,args)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('normal_ssm_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
images={}
for role in ['normal','fallback','diagnostic']:
    files=sorted((H/(role+'-images')).glob('co*.hsaco'))if resume else extract_codeobjects(B/(role+'-f16.hip.o'),H/(role+'-images'))
    assert len(files)==1;images[role]=files[0]
reference=R/prior['candidate_image']['path'];assert sha(reference)==prior['candidate_image']['sha256']
ref={m['.name']:m for m in isa.metadata([reference])};buffer=prior['buffer_kernel_symbol']
assert len(ref)==25 and buffer in ref
for role,image in images.items():
    actual={m['.name']:m for m in isa.metadata([image])}
    names=set(ref)-({buffer}if role=='fallback'else set())
    assert set(actual)==names,(role,sorted(set(actual)^names))
    for name in names:
        assert actual[name]==ref[name],(role,name,'metadata')
        assert function_extent(image,name)[1:]==function_extent(reference,name)[1:],(role,name,'instructions')
assert b'LIE_DIAG_SSM_Q8_BUFFER'not in(B/'normal-f16.hip.o').read_bytes()
node=next(n for n in ast.parse((E/'r155-ssm-input-late/isa-compare.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='functions')
scope=dict(struct=struct);exec(compile(ast.Module(body=[node],type_ignores=[]),'<retained host ELF reader>','exec'),scope);functions=scope['functions']
old=functions(R/'build/q2-ssm-q8-buffer-model-r579/f16_projection.hip.o')
public=[n for n in old if n.startswith('lie_hip_qwen_')];assert len(public)==12
diagonal=functions(B/'diagnostic-f16.hip.o');assert all(diagonal[n]==old[n]for n in public)
native_reference=functions(R/'build/q2-ssm-q8-buffer-model-r579/normal-f16.hip.o')
fallback=functions(B/'fallback-f16.hip.o');assert all(fallback[n]==native_reference[n]for n in public)
normal=functions(B/'normal-f16.hip.o');changed=[n for n in public if normal[n]!=old[n]]
assert changed==['lie_hip_qwen_f16_ssm_variant'],changed
for name in ['lie_hip_qwen_f16_ssm','lie_hip_qwen_f16_ssm_variant']:
    run(name+'-host-disassembly',['objdump','-dr','--disassemble='+name,str(B/'normal-f16.hip.o')])
source=R/prior['archives']['model']['path'];archive=B/source.name
run('copy-model',['cp','--reflink=auto',source,archive])
renamed=B/'f16_projection.hip.o';renamed.write_bytes((B/'normal-f16.hip.o').read_bytes())
run('replace-model',['ar','r',archive,renamed])
# Preserve every original member position as well as its spelling.
members=subprocess.check_output(['ar','t',str(source)],text=True).splitlines()
final_members=subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()
assert final_members==members
for name in members:
    if name!='f16_projection.hip.o':assert subprocess.check_output(['ar','p',str(source),name])==subprocess.check_output(['ar','p',str(archive),name]),name
parent_build=R/'build/q2-ssm-q8-buffer-model-r579';protected={str(R/prior['archives'][role]['path'])for role in ['core','matrix']}
binaries={};links={};fatbins={};identities={}
for role,recipe in prior['link_commands'].items():
    args=[str(archive)if x==str(source)else x if x in protected else x.replace(str(parent_build),str(B))for x in recipe['argv']]
    run('link-'+role,args,Path(recipe['cwd']))
    out=Path(args[args.index('-o')+1]);linkmap=(B/(role+'-link.map')).read_text()
    assert str(archive)+'(f16_projection.hip.o)'in linkmap
    assert str(R/prior['archives']['core']['path'])+'(qwen_f16_projection.c.o)'in linkmap
    assert str(R/prior['archives']['matrix']['path'])+'(qwen_f16_projection.c.o)'not in linkmap
    with out.open('rb')as stream:fatbins[role]=hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=args,cwd=recipe['cwd'])
    run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
    identities[role]=(H/('masked-'+role+'.log')).read_text()
assert len(set(fatbins.values()))==1
before=extract_codeobjects(R/prior['binaries']['bench']['path'],H/'prior-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'normal-complete-images')
want=Counter(sha(p)for p in before);want[sha(reference)]-=1
if want[sha(reference)]==0:del want[sha(reference)]
want[sha(images['normal'])]+=1
assert Counter(sha(p)for p in after)==want and len(before)==len(after)==36
paths=['cmake/qwen-ssm-delivery.cmake','cmake/qwen-matrix.cmake','cmake/gufo-runtime/CMakeLists.txt',
    'kernels/hip/qwen_flash/f16_projection.hip','kernels/hip/qwen_flash/ssm_q8_model_entry.inc',
    'kernels/hip/qwen_flash/ssm_q8_address_kernel.inc','kernels/hip/qwen_flash/f16_projection_body.inc',
    'kernels/hip/qwen_flash/ssm_q8_buffer.hpp','src/models/qwen_f16_projection.c',
    'include/lie/qwen_f16_projection.h','include/lie/qwen_ssm_q8_address.h',
    'tests/test_ssm_q8_model_entry.cpp','tests/qwen_ssm_buffer_delivery_policy.cmake',
    'tools/qualification/ssm_q8_buffer_model/CMakeLists.txt']
record=dict(passed=True,GPU_used=False,model_inference=False,selected_normal_artifact_changed=False,
    source_automatic_prefill_enabled=True,actual_normal_GPU_caller_qualification_pending=True,
    original_numerical_body_unmodified=True,old24_functions_and_accepted_buffer_full_instructions_metadata_exact=True,
    diagnostic_public_host_functions_exact=True,normal_changed_public_host_functions=changed,
    normal_has_no_private_environment_override=True,other35_complete_GPU_images_exact=True,
    shared_bench_server_captured_fatbin=True,shared_C17_owner_archives_reused_exact=True,
    source_sha256={n:sha(R/n)for n in paths},commands=commands,binaries=binaries,link_commands=links,
    archives=dict(model=dict(path=str(archive.relative_to(R)),sha256=sha(archive)),core=prior['archives']['core'],matrix=prior['archives']['matrix']),
    normal_image=dict(path=str(images['normal'].relative_to(R)),sha256=sha(images['normal']),bytes=images['normal'].stat().st_size),
    shared_fatbin_sha256=next(iter(fatbins.values())),buffer_kernel_symbol=buffer,
    masked_preflight_identities=identities,inherited_build_info_is_not_new_source_identity=True,
    R580_receipt_sha256=sha(R/'docs/development/validation/qwen-ssm-q8-buffer-model256k-2026-10-29.json'),
    original_weight_formats_and_rounding_preserved=True,new_precision_narrowing=False,
    CPU_CTests=33,MTP_optimization_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,shared_binaries=binaries,actual_normal_GPU_caller_pending=True)),flush=True)
