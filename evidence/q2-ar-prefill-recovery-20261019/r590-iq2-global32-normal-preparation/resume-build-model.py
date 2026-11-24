# SPDX-License-Identifier: MIT
"""Prepare automatic qualified IQ2 global32 delivery; local GPU masked."""
from pathlib import Path
from collections import Counter
import ast,hashlib,importlib.util,json,os,struct,subprocess,sys
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-iq2-global32-normal-r590'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
host=read(H/'host-final-checks.json');assert host['passed'] and host['unique_CTests_passed']==38
assert read(H/'build-thermal/result.json')['exit_code']==1
parent=read(E/'r588-iq2-global32-model-preparation/build-receipt.json')
selected=read(E/'CURRENT.json')['selected_normal_build']
assert selected['build_root']=='build/q2-ssm-q8-buffer-normal-r584'
decision=read(R/'docs/development/validation/qwen-iq2-global32-model8k-2026-10-30.json')
assert decision['passed'] and decision['accepted_for_normal_prefill_delivery']
assert not decision['automatic_normal_delivery_accepted']
pins=[*parent['binaries'].values(),*parent['archives'].values(),*parent['objects'].values(),*parent['images'].values()]
for pin in pins:assert sha(R/pin['path'])==pin['sha256'],pin
assert (B/'tmp').is_dir();os.environ['TMPDIR']=str(B/'tmp')
commands=read(H/'build-commands.json')
def run(label,args,cwd=R):
    args=list(map(str,args))
    previous=[x for x in commands if x['label']==label and x['actual_exit_code']==0]
    if previous:
        assert len(previous)==1 and previous[0]['argv']==args and previous[0]['cwd']==str(cwd)
        print(json.dumps(dict(reused_verified_command=label)),flush=True)
        return
    with(H/(label+'.log')).open('xb')as out:
        code=subprocess.run(args,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(commands[-1]),flush=True)
    if code:raise SystemExit(code)
import shlex
canonical_cases=[('normal',True,'gfx1151',{},True,False),
 ('diagnostic',True,'gfx1151',{'LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC':'ON'},True,True),
 ('unoptimized',False,'gfx1151',{},False,False),
 ('other-supported-device',True,'gfx1150',{},False,False),
 ('private-wide64',True,'gfx1151',{'LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC':'ON','LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS':'64'},False,False),
 ('private-context',True,'gfx1151',{'LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC':'ON'},False,False)]
binding=[]
for name,optimized,arch,options,expected,diagnostic in canonical_cases:
    folder=B/('canonical-'+name)
    run('configure-canonical-'+name,['cmake','-G','Ninja','-S',R/'cmake/gufo-runtime',
      '-B',folder,'-DGUFO_SOURCE='+str(R/'.deps/gufo-state-access-q2-hc-recovery-r372b'),
      '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
      '-DCMAKE_CXX_FLAGS=-include chrono','-DCMAKE_HIP_FLAGS=-include chrono',
      '-DLIE_HIP_ARCHITECTURE='+arch,'-DCMAKE_HIP_ARCHITECTURES='+arch,
      '-DLIE_QWEN_Q2_FORMATS=ON','-DLIE_QWEN_Q2_OPTIMIZED='+('ON'if optimized else'OFF'),
      '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF','-DENGINE_ENABLE_HIP=ON',
      *['-D'+key+'='+value for key,value in options.items()]])
    rows=read(folder/'compile_commands.json')
    global_rows=[x for x in rows if x['file'].endswith('/iq2_weight_global32.hip')]
    assert bool(global_rows)==expected,(name,'wrong global32 source binding')
    for row in [x for x in rows if x['file'].endswith(('/iq2_feature_wide.hip','/iq2_weight_global32.hip'))]:
        flags=shlex.split(row['command'])
        if expected:
            for required in ['-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED='+('0'if diagnostic else'1'),
                '-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC='+str(int(diagnostic)),
                '-DLIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1',
                '-DLIE_IQ2_FEATURE_WIDE_TILE_ROWS=128','-O3','-ffast-math',
                '-fno-finite-math-only','-std=c++20','--offload-arch=gfx1151']:
                assert required in flags,(name,required)
        else:
            assert not any('LIE_QWEN_IQ2_WEIGHT_GLOBAL32_'in x for x in flags),name
    (H/('canonical-'+name+'-compile-commands.json')).write_text(json.dumps(
      [x for x in rows if x['file'].endswith(('/iq2_feature_wide.hip','/iq2_weight_global32.hip'))],indent=2)+'\n')
    binding.append(dict(case=name,GPU_used=False,configured=True,global32_source_present=expected,
      normal_default=expected and not diagnostic,diagnostic=diagnostic))
(H/'canonical-binding.json').write_text(json.dumps(dict(passed=True,cases=binding),indent=2)+'\n')
old=read(E/'r582-iq2-weight-address-preparation/commands.json')
recipe=next(x['argv']for x in old if x['label']=='compile-control')
args=[];i=1
while i<len(recipe):
    if recipe[i]in ['-o','-c']:i+=2;continue
    args.append(recipe[i]);i+=1
objects={}
for role,source,extra in [
    ('fallback','iq2_feature_wide.hip',[]),
    ('diagnostic','iq2_feature_wide.hip',['-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=0','-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=1']),
    ('normal','iq2_feature_wide.hip',['-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=1','-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=0']),
    ('global32','iq2_weight_global32.hip',['-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=1','-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=0']),
    ('diagnostic-global32','iq2_weight_global32.hip',['-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=0','-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=1'])]:
    obj=B/(role+'.o');objects[role]=obj
    run('compile-'+role,[recipe[0],*args,*extra,'-o',obj,'-c',R/'kernels/hip/qwen_flash'/source])
source=R/parent['archives']['model']['path']
member='iq2_feature_wide.hip.o'
native=H/'selected-iq2_feature_wide.hip.o'
native.write_bytes(subprocess.check_output(['ar','p',str(source),member]))
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('model_iq2_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
images={}
for role,obj in [('selected',native),*objects.items()]:
    found=extract_codeobjects(obj,H/(role+'-images'));assert len(found)==1,(role,len(found))
    images[role]=found[0]
metadata={role:{m['.name']:m for m in isa.metadata([image])}for role,image in images.items()}
reference=read(E/'r582-iq2-weight-address-preparation/ISA-result.json')['roles']
for role in ['fallback','diagnostic','normal']:
    assert metadata[role]==metadata['selected'],(role,'native metadata')
    for name in metadata['selected']:
        assert function_extent(images[role],name)[1:]==function_extent(images['selected'],name)[1:],(role,name)
qualified=reference['global32'];symbol=qualified['symbol']
reference_image=R/qualified['image'];assert sha(reference_image)==qualified['image_sha256']
assert metadata['global32']=={symbol:qualified['metadata']}
assert function_extent(images['global32'],symbol)[1:]==function_extent(reference_image,symbol)[1:]
table_ast=ast.parse((E/'r521-iq2-feature-wave-output-preparation/audit.py').read_text())
node=next(n for n in table_ast.body if isinstance(n,ast.FunctionDef)and n.name=='tables')
scope=dict(ELFFile=ELFFile,hashlib=hashlib)
exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-IQ2-table-oracle','exec'),scope)
assert scope['tables'](images['global32'])==scope['tables'](reference_image)
for role in ['fallback','diagnostic','normal']:
    assert scope['tables'](images[role])==scope['tables'](images['selected'])
assert metadata['diagnostic-global32']==metadata['global32']
assert function_extent(images['diagnostic-global32'],symbol)[1:]==function_extent(images['global32'],symbol)[1:]
assert scope['tables'](images['diagnostic-global32'])==scope['tables'](images['global32'])
assert b'LIE_DIAG_IQ2_WEIGHT_GLOBAL32'not in objects['normal'].read_bytes()
assert b'LIE_DIAG_IQ2_WEIGHT_GLOBAL32'not in objects['fallback'].read_bytes()
assert b'LIE_DIAG_IQ2_WEIGHT_GLOBAL32'in objects['diagnostic'].read_bytes()
assert b'LIE_DIAG_IQ2_WEIGHT_GLOBAL32'not in objects['global32'].read_bytes()
host_ast=ast.parse((E/'r155-ssm-input-late/isa-compare.py').read_text())
node=next(n for n in host_ast.body if isinstance(n,ast.FunctionDef)and n.name=='functions')
host_scope=dict(struct=struct)
exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-host-ELF-reader','exec'),host_scope)
host_functions=host_scope['functions']
selected_host=host_functions(R/parent['objects']['fallback']['path']);fallback_host=host_functions(objects['fallback'])
public=[name for name in selected_host if name.startswith('lie_hip_qwen_')]
assert public==['lie_hip_qwen_iq2_feature_wide128'],public
assert all(fallback_host[name]==selected_host[name]for name in public)
assert host_functions(objects['diagnostic'])['lie_hip_qwen_iq2_feature_wide128']==host_functions(native)['lie_hip_qwen_iq2_feature_wide128']
for role,obj in [('selected',native),*objects.items()]:
    entry='lie_hip_qwen_iq2_weight_global32'if 'global32'in role else'lie_hip_qwen_iq2_feature_wide128'
    run(role+'-host-disassembly',['objdump','-dr','--disassemble='+entry,obj])
diag=(H/'diagnostic-host-disassembly.log').read_text()
assert diag.count('R_X86_64_PLT32\tlie_hip_qwen_iq2_weight_global32-0x4')==1
assert 'lie_qwen_iq2_feature_wide_plan'in diag and 'lie_qwen_iq2_commit_enabled'in diag
normal=(H/'normal-host-disassembly.log').read_text()
assert normal.count('R_X86_64_PLT32\tlie_hip_qwen_iq2_weight_global32-0x4')==1
assert 'lie_qwen_iq2_commit_enabled'in normal and 'getenv'not in normal
assert 'mov    $0x1,%edi'in normal and 'xor    %esi,%esi'in normal
run('selected-caller-symbols',['nm','-A','-u',source])
caller=(H/'selected-caller-symbols.log').read_text()
for name in ['lie_hip_qwen_iq2_feature_wide128','lie_qwen_iq2_feature_wide_select',
             'lie_qwen_iq2_feature_wide_normal_scope_allowed']:
    assert any('executor.cpp.o:'in line and name in line for line in caller.splitlines()),name
archive=B/source.name;run('copy-model',['cp','--reflink=auto',source,archive])
replacement=B/member;replacement.write_bytes(objects['normal'].read_bytes())
addition=B/'iq2_weight_global32.hip.o';addition.write_bytes(objects['global32'].read_bytes())
run('replace-model',['ar','r',archive,replacement,addition])
members=subprocess.check_output(['ar','t',str(source)],text=True).splitlines()
assert subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==members
for name in members:
    if name not in [member,addition.name]:
        assert subprocess.check_output(['ar','p',str(source),name])==subprocess.check_output(['ar','p',str(archive),name]),name
parent_build=R/'build/q2-iq2-global32-model-r588';binaries={};links={};fatbins={};identities={}
for role,link in parent['link_commands'].items():
    argv=[str(archive)if x==str(source)else x.replace(str(parent_build),str(B))for x in link['argv']]
    run('link-'+role,argv,Path(link['cwd']))
    out=Path(argv[argv.index('-o')+1]);linkmap=(B/(role+'-link.map')).read_text()
    for needle in [str(archive)+'('+member+')',str(archive)+'('+addition.name+')',
                   str(R/parent['archives']['core']['path'])+'(qwen_iq2_commit.c.o)']:
        assert needle in linkmap,needle
    with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=argv,cwd=link['cwd'])
    run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
    identities[role]=(H/('masked-'+role+'.log')).read_text()
assert len(set(fatbins.values()))==1
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'normal-complete-images')
want=Counter(sha(p)for p in before)
for old_role,new_role in [('diagnostic','normal'),('global32','global32')]:
    old_hash=parent['images'][old_role]['sha256']
    assert want[old_hash]==1
    want[old_hash]-=1
    if want[old_hash]==0:del want[old_hash]
    want[sha(images[new_role])]+=1
assert Counter(sha(p)for p in after)==want and len(before)==37 and len(after)==37
for pin in pins:assert sha(R/pin['path'])==pin['sha256'],pin
paths=['CMakeLists.txt','cmake/qwen-iq2-weight-delivery.cmake','cmake/provider/Source.cmake',
 'cmake/provider/Build.cmake','cmake/gufo-runtime/CMakeLists.txt',
 'kernels/hip/qwen_flash/iq2_feature_wide.hip','kernels/hip/qwen_flash/iq2_feature_wide_entry.inc',
 'kernels/hip/qwen_flash/iq2_weight_global32.hip','kernels/hip/qwen_flash/iq2_paired_owner.inc',
 'include/lie/qwen_iq2_commit.h','src/models/qwen_iq2_commit.c',
 'adapters/gufo-state/qwen-iq2-feature-wide-candidate-edits.json',
 'tests/test_iq2_global32_model_entry.cpp','tests/qwen_iq2_weight_global32_recipe.cmake',
 'tools/qualification/iq2_global32_model/CMakeLists.txt','tests/qwen_iq2_global32_delivery_policy.cmake']
record=dict(passed=True,GPU_used=False,model_inference=False,automatic_normal_source_prepared=True,selected_normal_changed=False,
 actual_model_launch_verified=False,model_performance_measured=False,
 exact_R587_global32_function_and_full_metadata=True,exact_original_codebook_and_sign_tables=True,
 native_model_functions_and_full_metadata_exact=True,other35_complete_GPU_images_exact=True,
 normal_fallback_public_HIP_host_entry_exact=True,diagnostic_public_host_entry_exact=True,
 shared_bench_server_captured_fatbin=True,shared_C17_owner_archives_and_executor_exact=True,
 normal_early_context_scope_unchanged=True,native_BN64_tail_AR_fallbacks_unchanged=True,
 original_formats_and_rounding_preserved=True,new_precision_narrowing=False,
 normal_environment_override_present=False,normal_actual_caller_and_performance_gate_pending=True,
 inherited_build_info_is_not_new_source_identity=True,
 source_sha256={p:sha(R/p)for p in paths},commands=commands,binaries=binaries,link_commands=links,
 archives=dict(model=dict(path=str(archive.relative_to(R)),sha256=sha(archive)),
   core=parent['archives']['core'],matrix=parent['archives']['matrix']),
 objects={role:dict(path=str(obj.relative_to(R)),sha256=sha(obj))for role,obj in objects.items()},
 images={role:dict(path=str(image.relative_to(R)),sha256=sha(image))for role,image in images.items()},
 metadata=metadata,global32_symbol=symbol,shared_fatbin_sha256=next(iter(fatbins.values())),
 masked_preflight_identities=identities,CPU_CTests=38,selected_normal_R584_unchanged=True,
 MTP_optimization_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries,model_gate_pending=True)),flush=True)
