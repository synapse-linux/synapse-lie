# SPDX-License-Identifier: MIT
"""Link normal shared HC selection with unchanged qualified numerical objects."""
from collections import Counter
import hashlib,json,os,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
P=R/'build/hc-fixed-surface-model-r461';B=R/'build/hc-fixed-surface-normal-r467'
CPU=R/'build/hc-fixed-surface-normal-tests-r467'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert load(H/'cpu-sanitizer-outside-ptrace/result.json')['exit_code']==0
assert load(H/'source-equivalence.json')['passed']
assessment=load(R/'docs/development/validation/qwen-sustained-ar-assessment-2026-10-27.json')
assert assessment['passed']and assessment['HC_prefill_only_normal_delivery_recommended']
parent=load(E/'r461-hc-fixed-surface-model-preparation/build-receipt.json');assert parent['passed']and parent['actual_host_call_chain_verified']
for path in ['src/models/qwen_hc.c','include/lie/qwen_hc.h','kernels/hip/qwen_flash/hc_down_f16_body.inc']:
 assert sha(R/path)==parent['source_sha256'][path],path
assert(CPU/'native-executor.cpp').read_bytes()==(E/'r461-hc-fixed-surface-model-preparation/native-executor.cpp').read_bytes()
assert(CPU/'executor.hpp').read_bytes()==(E/'r461-hc-fixed-surface-model-preparation/executor.hpp').read_bytes()
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,argv,cwd=R):
 argv=[str(x)for x in argv]
 with(H/(label+'.log')).open('x')as f:result=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600)
 commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=result.returncode));(H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(json.dumps(commands[-1]),flush=True)
 if result.returncode:raise SystemExit(result.returncode)
inputs={str((Path(row['cwd'])/x).resolve())for row in parent['link_commands'].values()for x in row['argv']if not x.startswith('-')and(x.endswith(('.a','.o'))or'.so'in x)}
before={x:sha(x)for x in sorted(inputs)}
selected=load(E/'CURRENT.json')['selected_normal_build']['binaries']
for pin in selected.values():assert sha(R/pin['path'])==pin['sha256']
argv=parent['compiler_commands']['executor'].copy()
argv=[x.replace('LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC=1','LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC=0').replace('LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC=1','LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC=0')for x in argv]
argv.insert(1,'-DLIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED=1')
argv[argv.index('-c')+1]=str(CPU/'executor.cpp');argv[argv.index('-o')+1]=str(B/'executor.cpp.o')
run('compile-normal-shared-executor',argv,R/'build/q2-indexer-carry-normal-r406/provider-build')
model=B/'libgufo_qwen38_flash_next.a';core=B/'libgufo_core.a'
run('copy-model',['cp','--reflink=auto',P/model.name,model]);run('replace-executor',['ar','r',model,B/'executor.cpp.o'])
run('copy-core',['cp','--reflink=auto',P/core.name,core]);assert sha(core)==sha(P/core.name)
members=subprocess.check_output(['ar','t',P/model.name],text=True).splitlines();assert members==subprocess.check_output(['ar','t',model],text=True).splitlines()
changed={}
for name in members:
 a=subprocess.check_output(['ar','p',P/model.name,name]);b=subprocess.check_output(['ar','p',model,name])
 if a!=b:changed[name]=dict(parent_sha256=hashlib.sha256(a).hexdigest(),normal_sha256=hashlib.sha256(b).hexdigest())
assert set(changed)=={'executor.cpp.o'}
binaries={};links={};fatbins={};identities={}
for role,row in parent['link_commands'].items():
 args=[x.replace(str(P),str(B))for x in row['argv']]
 run('link-'+role,args,Path(row['cwd']));out=Path(args[args.index('-o')+1]);mapping=(B/(role+'-link.map')).read_text()
 for needle in [str(model)+'(executor.cpp.o)',str(model)+'(hc_down_fixed_surface.hip.o)',str(core)+'(qwen_hc.c.o)','lie_hip_qwen_hc_down_fixed_surface','lie_qwen_hc_down_fixed_surface_plan_make']:
  assert needle in mapping,needle
 assert str(P/model.name)+'('not in mapping and str(P/core.name)+'('not in mapping
 assert b'LIE_DIAG_HC_DOWN_FIXED_SURFACE'not in out.read_bytes()
 with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
 links[role]=dict(argv=args,cwd=row['cwd']);binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out))
 run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
 if role!='server':
  identities[role]=load(H/('masked-'+role+'.log'));assert identities[role]==parent['masked_preflight_identities'][role]
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
old=extract_codeobjects(P/'synapse-lie-bench',H/'parent-images');new=extract_codeobjects(B/'synapse-lie-bench',H/'normal-images')
assert len(old)==len(new)==36 and Counter(sha(x)for x in old)==Counter(sha(x)for x in new)
# Validate the actual linked HcMixPrepared call graph, not just the recipe.
with(B/'executor.cpp.o').open('rb')as f:
 elf=ELFFile(f);syms=elf.get_section_by_name('.symtab')
 matches=[s for s in syms.iter_symbols()if s['st_info']['type']=='STT_FUNC'and'HcMixPrepared'in s.name and not s.name.endswith('.cold')]
 assert len(matches)==1;symbol=matches[0];relocations=[]
 for section in elf.iter_sections():
  if section['sh_type']!='SHT_RELA'or section['sh_info']!=symbol['st_shndx']:continue
  table=elf.get_section(section['sh_link'])
  for rel in section.iter_relocations():
   if symbol['st_value']<=rel['r_offset']<symbol['st_value']+symbol['st_size']:relocations.append(table.get_symbol(rel['r_info_sym']).name)
assert 'lie_hip_qwen_hc_down_fixed_surface'in relocations
assert 'lie_qwen_hc_down_chain_eligible'in relocations
assert 'lie_hip_qwen_hc_down_silu_half'not in relocations
for role,pin in binaries.items():
 asm=subprocess.check_output(['objdump','-d','--disassemble='+symbol.name,str(R/pin['path'])],text=True)
 assert '<lie_hip_qwen_hc_down_fixed_surface>'in asm and '<lie_qwen_hc_down_chain_eligible>'in asm
 assert '<lie_hip_qwen_hc_down_silu_half>'not in asm
 (H/('linked-'+role+'-hc-caller.asm')).write_text(asm)
assert before=={x:sha(x)for x in before}
for pin in selected.values():assert sha(R/pin['path'])==pin['sha256']
sources=['adapters/gufo-state/qwen-hc-down-fixed-surface-candidate-edits.json','cmake/provider/Source.cmake','cmake/gufo-runtime/CMakeLists.txt','CMakeLists.txt','include/lie/hip_qwen_matrix.h','include/lie/qwen_hc.h','src/models/qwen_hc.c','kernels/hip/qwen_flash/hc_down_fixed_surface.hip','kernels/hip/qwen_flash/hc_down_f16_body.inc','tests/qwen_hc_fixed_surface_recipe.cmake','tests/qwen_hc_fixed_surface_selection.cmake','tools/qualification/hc_fixed_surface_selection/CMakeLists.txt']
record=dict(passed=True,GPU_used=False,model_inference=False,new_numerical_GPU_compilations=0,
 shared_normal_bench_server_captured=True,binaries=binaries,link_commands=links,
 compiler_commands=dict(executor=argv),hip_fatbin_sha256=fatbins['bench'],
 parent_and_normal_numerical_images_exact=36,all_35_native_and_qualified_private_images_exact=True,
 model_archive=dict(path=str(model.relative_to(R)),sha256=sha(model),changed_members=changed),
 C17_archive=dict(path=str(core.relative_to(R)),sha256=sha(core),exact_parent_R461=True),
 private_object_reused=True,actual_host_call_chain_verified=True,actual_HcMixPrepared_relocations=relocations,
 normal_fixed_entry_switch_absent=True,ordinary_C17_phase_shape_gate_unchanged=True,
 native_unsupported_phase_shape_target_fallback_preserved=True,
 masked_preflight_identities=identities,old_selected_binaries_unchanged=selected,
 before_link_inputs_sha256=before,normal_default_delivery_not_yet_qualified=True,
 original_weight_and_arithmetic_formats_preserved=True,MTP_optimization_paused=True,
 source_sha256={n:sha(R/n)for n in sources},normal_executor_sha256=sha(CPU/'executor.cpp'),
 qualification_assessment_sha256=sha(R/'docs/development/validation/qwen-sustained-ar-assessment-2026-10-27.json'),future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,numerical_GPU_compiles=0,binaries=binaries)))
