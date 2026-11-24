# SPDX-License-Identifier: MIT
"""Bind actual public host/import targets over selected R654 and exact R713 code."""
from collections import Counter
import hashlib,json,os,resource,shlex,shutil,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/attention-tagged-model-r714'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
tests=read(H/'host-tests.json');assert tests['passed']and tests['CTests']==16
assert read(H/'host-r2-thermal/result.json')['exit_code']==0
for n,w in tests['source_sha256'].items():assert sha(R/n)==w,n
qualified=read(E/'r712-attention-qk-tagged-preparation/static-audit.json')
component=read(E/'r713-attention-qk-tagged-component/result.json')
assert component['passed']and component['actual_GPU_launch_verified']and component['exact_saved_CPU_replay']
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
prior=read(E/'r648-hc-up-panel-normal-preparation/build-receipt.json')
prior_executor=next(x['argv']for x in prior['commands']if x['label']=='compile-normal-executor')
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256'],pin['path']
obj=R/qualified['objects']['prune']['path'];assert sha(obj)==qualified['objects']['prune']['sha256']
T=R/'build/attention-tagged-model-contract-r714';native=T/'executor.cpp.native'
assert sha(native)=='61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7'
original=Path(prior_executor[prior_executor.index('-c')+1])
assert native.read_bytes()==original.read_bytes()
s=native.read_text();manifest=read(R/'adapters/gufo-state/qwen-attention-tagged-model-entry-edits.json')
for edit in manifest['edits']:
    assert s.count(edit['old'])==1;s=s.replace(edit['old'],edit['new'])
assert s==(T/'executor.cpp').read_text()
B.mkdir(exist_ok=True);(B/'tmp').mkdir(exist_ok=True);os.environ['TMPDIR']=str(B/'tmp')
if not(B/'source').exists():shutil.copytree(R/'build/iq2-header-reuse-binding-r674/source',B/'source')
# Retain every current normal HC-panel header/class/owner change, not the older R482 source.
for source in (R/'build/hc-up-panel-normal-r648/source').rglob('*'):
    if source.is_file():
        target=B/'source'/source.relative_to(R/'build/hc-up-panel-normal-r648/source');target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
assert subprocess.check_output(['ar','p',R/parent['archives']['model']['path'],'executor.cpp.o'])==subprocess.check_output(['ar','p',R/prior['archives']['model']['path'],'executor.cpp.o'])
executor=B/'source/src/models/qwen38_flash_next/kernels/rocm/executor.cpp';executor.write_text(s)
(H/'model-executor.cpp').write_text(s)
commands=read(H/'build-commands.json')if(H/'build-commands.json').exists()else[]
def run(label,argv,cwd=R,expected=0):
    argv=list(map(str,argv))
    previous=[x for x in commands if x['label']==label]
    if previous:
        assert len(previous)==1 and previous[0]['actual_exit_code']==expected and previous[0]['argv']==argv and previous[0]['cwd']==str(cwd)
        return
    with(H/(label+'.log')).open('xb')as log:code=subprocess.run(argv,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code,expected_exit_code=expected))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(label=label,actual_exit_code=code)),flush=True)
    if code!=expected:
        print((H/(label+'.log')).read_text()[-4000:],flush=True);raise SystemExit(code or 1)
runtime=B/'runtime'
run('configure-public-runtime',['cmake','-G','Ninja','-S',R/'cmake/gufo-runtime','-B',runtime,
 '-DGUFO_SOURCE='+str(B/'source'),'-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
 '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DLIE_HIP_ARCHITECTURE=gfx1151','-DENGINE_ENABLE_HIP=ON',
 '-DLIE_QWEN_Q2_OPTIMIZED=ON','-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
 '-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=ON',
 '-DLIE_QWEN_ATTENTION_QK_TAGGED_QUALIFIED_OBJECT='+str(obj),
 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
rows=read(runtime/'compile_commands.json');selected={}
for role,ending in [('submit','/qwen_attention_tagged_submit.c'),('residency','/attention_tagged_residency.hip'),('proxy','/attention-query-group-plan.c')]:
    row,=[x for x in rows if x['file'].endswith(ending)];argv=shlex.split(row['command'])
    if role=='residency':assert '--offload-host-only'in argv
    else:assert '-std=c17'in argv
    if role!='proxy':assert '-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=1'in argv
    selected[role]=dict(row,output=argv[argv.index('-o')+1])
for role in ['core']:
    matches=[x for x in rows if x['file'].endswith('/qwen_attention_model.c')and (('gufo_core.dir/'in x['command'])if role=='core'else('lie_qwen_matrix.dir/'in x['command']))]
    row,=matches;argv=shlex.split(row['command']);assert '-std=c17'in argv
    selected[role]=dict(row,output=argv[argv.index('-o')+1])
row,=[x for x in rows if x['file'].endswith('/qwen_attention_view.c')and 'gufo_core.dir/'in x['command']]
argv=shlex.split(row['command']);selected['view']=dict(row,output=argv[argv.index('-o')+1])
bound=runtime/'lie-attention-tagged/attention-qk-tagged-qualified.o'
run('build-public-host-imports-r2',['cmake','--build',runtime,'-j','1','--target',str(bound.relative_to(runtime)),*[v['output']for v in selected.values()]])
objects={role:runtime/x['output']for role,x in selected.items()}
for path in [bound,*objects.values()]:assert path.is_file(),path
with objects['residency'].open('rb')as stream:
    section=ELFFile(stream).get_section_by_name('.hip_fatbin');assert section is None or not section.data_size
handles=[]
for path,renamed in [(obj,False),(bound,True)]:
    with path.open('rb')as stream:
        elf=ELFFile(stream);syms=elf.get_section_by_name('.symtab')
        for phase in ['early','late']:
            name='lie_attn_qk_tagged_'+phase+'_handle'if renamed else qualified['symbols'][phase]['candidate']
            symbol,=[x for x in syms.iter_symbols()if x.name==name]
            assert symbol['st_info']['type']=='STT_OBJECT'and symbol['st_size']==8
            relocs=elf.get_section_by_name('.rela'+elf.get_section(symbol['st_shndx']).name)
            rel,=[x for x in relocs.iter_relocations()if x['r_offset']==symbol['st_value']]
            stub=syms.get_symbol(rel['r_info_sym']);assert rel['r_info_type']==1 and stub['st_info']['type']=='STT_FUNC'
            handles.append(dict(path=str(path.relative_to(R)),phase=phase,symbol=name,stub_symbol=stub.name,handle_bytes=8,relocation_type=1))
# Compile only the two canonical executor edits with the retained normal flags.
argv=[x.replace(str(R/'build/hc-up-panel-normal-r648/source'),str(B/'source'))for x in prior_executor]
for flag in ['-MT','-MF']:
    if flag in argv:i=argv.index(flag);del argv[i:i+2]
if '-MD'in argv:argv.remove('-MD')
argv[argv.index('-c')+1]=str(executor);argv[argv.index('-o')+1]=str(B/'executor.cpp.o')
argv.insert(1,'-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=1')
run('compile-retained-shared-executor',argv)
archives={}
for role in ['core','matrix','model']:
    old=R/parent['archives'][role]['path'];archive=B/old.name
    additions=[objects['core'],objects['view']]if role=='core'else[]if role=='matrix'else[B/'executor.cpp.o',bound,objects['submit'],objects['residency'],objects['proxy']]
    run('copy-'+role,['cp','--reflink=auto',old,archive]);run('bind-'+role+('-r2'if role=='core'else''),['ar','r',archive,*additions])
    before=subprocess.check_output(['ar','t',old],text=True).splitlines();after=subprocess.check_output(['ar','t',archive],text=True).splitlines()
    assert after==before+[x.name for x in additions if x.name not in before]
    for name in before:
        if role=='model'and name=='executor.cpp.o':continue
        assert subprocess.check_output(['ar','p',old,name])==subprocess.check_output(['ar','p',archive,name]),(role,name)
    archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members=['executor.cpp.o']if role=='model'else[],added_members=[x.name for x in additions if x.name not in before],other_existing_members_exact=True)
replace={str(R/parent['archives'][role]['path']):str(R/pin['path'])for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in parent['link_commands'].items():
    argv=[replace.get(x,x.replace(str(R/'build/ssm-grid4-normal-r654'),str(B)))for x in recipe['argv']]
    run('link-'+role+'-r2',argv,recipe['cwd']);binary=Path(argv[argv.index('-o')+1]);mapping=(B/(role+'-link.map')).read_text()
    for member in ['executor.cpp.o',bound.name,objects['submit'].name,objects['residency'].name,objects['proxy'].name]:assert str(R/archives['model']['path'])+'('+member+')'in mapping,(role,member)
    assert str(R/archives['core']['path'])+'('+objects['core'].name+')'in mapping
    with binary.open('rb')as stream:fatbins[role]=hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
    run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
    binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'normal-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'private-model-images')
private,=extract_codeobjects(bound,H/'retained-tagged-images')
assert len(before)==37 and len(after)==38
assert Counter(sha(x)for x in after)==Counter(sha(x)for x in before)+Counter([sha(private)])
assert sha(private)==component['candidate_image']['sha256']
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
record=dict(passed=True,GPU_used=False,performance_assessed=False,model_inference=False,normal_default_changed=False,selected_R654_unchanged=True,CPU_CTests=16,
 actual_public_runtime_host_and_import_targets_built=True,public_numerical_objects_recompiled=False,
 executor_flags_retained_from_selected_normal=True,exactly_two_canonical_executor_edits=True,
 shared_C17_phase_and_view_owner=True,shared_bench_server_captured_fatbin=True,all37_normal_images_exact=True,
 full_qualified_R713_image_exact=True,no_extra_residency_device_module=True,native_AR_MTP_tail_other_shapes_preserved=True,
 eligible_candidate_residency_in_both_arms=True,actual_model_GPU_launch_verified=False,
 source_sha256=tests['source_sha256']|{'src/models/qwen_attention_view.c':sha(R/'src/models/qwen_attention_view.c'),'include/lie/qwen_attention_view.h':sha(R/'include/lie/qwen_attention_view.h')},commands=commands,actual_public_compile_commands=selected,
 compiler_key_handle_proof=handles,archives=archives,binaries=binaries,link_commands=links,
 shared_fatbin_sha256=next(iter(fatbins.values())),qualified_object=qualified['objects']['prune'],
 qualified_image=dict(path=str(private.relative_to(R)),sha256=sha(private)),
 bound_qualified_object=dict(path=str(bound.relative_to(R)),sha256=sha(bound)),host_residency_object=dict(path=str(objects['residency'].relative_to(R)),sha256=sha(objects['residency'])),
 diagnostic_environment='LIE_DIAG_ATTENTION_QK_TAGGED',model_PP_TG_measured=False,MTP_optimization_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,binaries=binaries,images_exact=True,GPU_used=False)),flush=True)
