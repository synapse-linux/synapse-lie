# SPDX-License-Identifier: MIT
"""Link a private shared model caller over the exact qualified Q2 object."""
from collections import Counter
import hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-reuse4-model-r661';T=R/'build/q2-reuse4-model-contract-r661'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
tests=read(H/'integration-tests.json');assert tests['passed']and len(tests['tests'])==3
for name,want in tests['source_sha256'].items():assert sha(R/name)==want,name
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
oldhost=read(E/'r648-hc-up-panel-normal-preparation/build-receipt.json')
component=read(E/'r660-q2-reuse4-component/result.json')
assert component['passed']and read(E/'r660-q2-reuse4-component/publication-verification.json')['passed']
assert component['decision']['all_pairs_and_both_orders_favorable']==['skewed']
qualified=read(E/'r659-q2-reuse4-preparation/static-audit.json')
numerical=R/qualified['candidate_object']['path'];assert sha(numerical)==qualified['candidate_object']['sha256']
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
oldcmd=next(x['argv']for x in oldhost['commands']if x['label']=='compile-normal-executor')
oldsource=Path(oldcmd[oldcmd.index('-c')+1]);native=(T/'executor.cpp.native').read_text()
assert oldsource.read_text()==native,'Current normal source differs from retained R654 executor'
source=native
manifest=read(R/'adapters/gufo-state/qwen-q2-reuse4-model-entry-edits.json')
for edit in manifest['edits']:
    assert source.count(edit['old'])==1;source=source.replace(edit['old'],edit['new'],1)
assert source==(T/'executor.cpp').read_text()
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
(H/'model-executor.cpp').write_text(source)
commands=[]
def run(label,argv,cwd=R):
    argv=list(map(str,argv));cwd=Path(cwd);assert cwd.is_relative_to(R)
    with(H/(label+'.log')).open('xb')as f:
        code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=900).returncode
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-4500:],flush=True);raise SystemExit(code)
def clean(argv,src,out):
    argv=list(argv)
    for flag in ['-MT','-MF']:
        if flag in argv:i=argv.index(flag);del argv[i:i+2]
    if '-MD'in argv:argv.remove('-MD')
    argv[argv.index('-c')+1]=str(src);argv[argv.index('-o')+1]=str(out)
    return argv
argv=clean(oldcmd,H/'model-executor.cpp',B/'executor.cpp.o')
argv.insert(1,'-DLIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1');run('compile-shared-executor',argv)
c17=next(x for x in parent['commands']if x['label']=='compile-C17-core')
owner=B/'qwen_q2_reuse4_submit.c.o'
argv=clean(c17['argv'],R/'src/models/qwen_q2_reuse4_submit.c',owner)
argv.insert(1,'-DLIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1');run('compile-C17-submit',argv,c17['cwd'])
# Generate exactly the already-qualified declaration/body for host-only parsing.
spec=importlib.util.spec_from_file_location('reuse4_model_composer',R/'tools/qualification/q2-reuse4-compose.py')
composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
generated,composition=composer.compose((R/'kernels/hip/qwen_flash/routed.hpp').read_bytes())
assert generated==(R/'build/q2-reuse4-r659/q2-reuse4-generated.hpp').read_bytes()
(B/'q2-reuse4-generated.hpp').write_bytes(generated)
(H/'composition.json').write_text(json.dumps(composition,indent=2)+'\n')
compile_rows=read(R/'build/q2-reuse4-r659/compile_commands.json')
import shlex
recipe,=[x for x in compile_rows if x['file'].endswith('q2-reuse4-probe.hip')]
resident=B/'q2_reuse4_residency.hip.o'
argv=clean(shlex.split(recipe['command']),R/'kernels/hip/qwen_flash/q2_reuse4_residency.hip',resident)
argv.remove('-DLIE_Q2_REUSE4_PRIVATE_QUALIFIER=1')
argv[1:1]=['--offload-host-only','-DLIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1','-I'+str(B)]
run('compile-host-only-residency',argv)
with resident.open('rb')as f:
    section=ELFFile(f).get_section_by_name('.hip_fatbin')
    assert section is None or section.data_size==0,'Residency wrapper introduced another device module'
undefined=subprocess.check_output(['nm','--undefined-only',resident],text=True)
assert qualified['candidate_symbol']in undefined,'Residency wrapper does not reference the qualified specialization'
(H/'residency-undefined-symbols.txt').write_text(undefined)
retained=B/numerical.name;run('retain-qualified-Q2',['cp','--reflink=auto',numerical,retained])
assert sha(retained)==qualified['candidate_object']['sha256']
archive=B/Path(parent['archives']['model']['path']).name;oldarchive=R/parent['archives']['model']['path']
run('copy-model',['cp','--reflink=auto',oldarchive,archive])
extra=[owner,resident,retained]
run('add-private-caller',['ar','r',archive,B/'executor.cpp.o',*extra])
names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines()
assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names+[x.name for x in extra]
for name in names:
    if name!='executor.cpp.o':assert subprocess.check_output(['ar','p',oldarchive,name])==subprocess.check_output(['ar','p',archive,name]),name
archives={**parent['archives'],'model':dict(path=str(archive.relative_to(R)),sha256=sha(archive),
    changed_members=['executor.cpp.o'],added_members=[x.name for x in extra])}
mapping={str(R/parent['archives'][role]['path']):str(R/pin['path'])for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in parent['link_commands'].items():
    argv=[mapping.get(x,x.replace(str(R/'build/ssm-grid4-normal-r654'),str(B)))for x in recipe['argv']]
    run('link-'+role,argv,recipe['cwd']);binary=Path(argv[argv.index('-o')+1]);linkmap=(B/(role+'-link.map')).read_text()
    for name in ['executor.cpp.o',owner.name,resident.name,retained.name]:assert str(archive)+'('+name+')'in linkmap,(role,name)
    for symbol in ['lie_qwen_q2_reuse4_model_submit','lie_hip_qwen_q2_reuse4_resident','lie_qualify_q2_reuse4']:
        assert symbol in linkmap,(role,symbol)
    with binary.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
    binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'candidate-complete-images')
private,=extract_codeobjects(retained,H/'private-complete-images')
assert sha(private)==qualified['candidate_sha256']
assert Counter(sha(x)for x in after)==Counter(sha(x)for x in before)+Counter([sha(private)])
assert len(before)==37 and len(after)==38
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
for name,want in tests['source_sha256'].items():assert sha(R/name)==want,name
result=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    normal_default_changed=False,selected_R654_unchanged=True,
    private_C17_submit_owner=True,shared_bench_server_captured_fatbin=True,
    all37_current_GPU_images_exact=True,qualified_R660_candidate_full_image_exact=True,
    numerical_GPU_object_recompiled=False,no_extra_residency_device_module=True,
    native_AR_dispatch_unchanged=True,actual_model_launch_verified=False,
    residency_query_both_arms_source_verified=True,actual_loaded_module_residency_verified=False,
    source_delta_is_three_shared_executor_edits=True,borrowed_bindings_unchanged=True,
    source_sha256=tests['source_sha256'],commands=commands,archives=archives,binaries=binaries,
    link_commands=links,hip_fatbin_sha256=next(iter(fatbins.values())),
    candidate_image=dict(path=str(private.relative_to(R)),sha256=sha(private)),
    qualified_object=dict(path=str(retained.relative_to(R)),sha256=sha(retained)),
    normal_source_parent_sha256=sha(oldsource),CPU_CTests=3,MTP_paused=True,future_grant=False,goal_complete=False)
(H/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries,model_GPU_gate='pending')),flush=True)
