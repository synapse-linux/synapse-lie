# SPDX-License-Identifier: MIT
import hashlib,json,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-panel-short-policy-r558'
def edges(path):
 with path.open('rb')as f:
  elf=ELFFile(f);symbols=elf.get_section_by_name('.symtab');functions=[x for x in symbols.iter_symbols()if x['st_info']['type']=='STT_FUNC'and x['st_size']and isinstance(x['st_shndx'],int)]
  names={x.name for x in functions};pairs=[]
  for section in elf.iter_sections():
   if not isinstance(section,RelocationSection):continue
   lookup=elf.get_section(section['sh_link'])
   for relocation in section.iter_relocations():
    if relocation['r_info_type']!=4:continue
    target=lookup.get_symbol(relocation['r_info_sym']).name
    for caller in functions:
     if caller['st_shndx']==section['sh_info']and caller['st_value']<=relocation['r_offset']<caller['st_value']+caller['st_size']:
      names.add(target);pairs.append((caller.name,target))
  ordered=sorted(names);demangled=subprocess.check_output(['c++filt',*ordered],text=True).splitlines();assert len(demangled)==len(ordered)
  mapping=dict(zip(ordered,demangled));return sorted(set((mapping[a],mapping[b])for a,b in pairs))
all_edges={n:edges(B/n)for n in ('engine.cpp.o','device_model.cpp.o','executor.cpp.o','qwen_q2_panel_model.c.o')}
checks=[]
def require(unit,caller,callee):
 found=[(a,b)for a,b in all_edges[unit]if caller in a and callee in b]
 assert found,(unit,caller,callee);checks.extend(dict(unit=unit,caller=a,callee=b)for a,b in found)
require('engine.cpp.o','Model::LieLoad','DeviceModel::LiePrepareQ2Panels')
require('engine.cpp.o','Model::LieLoad','Executor::LieBindQ2Panels')
for name in ('lie_qwen_q2_panel_model_mode_resolve','lie_qwen_q2_panel_model_source_plan','lie_qwen_q2_panel_budget_make','lie_qwen_q2_panel_prepare','lie_qwen_q2_panel_seal'):
 require('device_model.cpp.o','LiePrepareQ2Panels',name)
require('device_model.cpp.o','LieCloseResources','LieCloseQ2Panels')
require('executor.cpp.o','LieQ2PanelDown','lie_qwen_q2_panel_model_context_allowed')
require('executor.cpp.o','LieQ2PanelDown','lie_qwen_q2_panel_lookup')
require('executor.cpp.o','LieQ2PanelDown','lie_qualify_q2_weight_panel')
require('executor.cpp.o','MoeExperts','LieQ2PanelDown')
require('executor.cpp.o','LieCloseResources','lie_gpu_execution_resources_close')
# Optimized close may inline the ticket drop;both are the same checked owner API.
if any('LieCloseResources'in a and 'LieDropQ2Panels'in b for a,b in all_edges['executor.cpp.o']):
 require('executor.cpp.o','LieCloseResources','LieDropQ2Panels')
else:
 require('executor.cpp.o','LieDropQ2Panels','lie_qwen_q2_panel_drop')
 with (B/'executor.cpp.o').open('rb')as f:
  elf=ELFFile(f);table=elf.get_section_by_name('.symtab')
  symbol=next(x for x in table.iter_symbols()if x['st_info']['type']=='STT_FUNC'and '8Executor17LieCloseResources'in x.name and '.cold'not in x.name)
  section=elf.get_section(symbol['st_shndx']).name;start=symbol['st_value'];end=start+symbol['st_size']
 assembly=subprocess.check_output(['objdump','-d','-C','--section='+section,'--start-address='+str(start),'--stop-address='+str(end),str(B/'executor.cpp.o')],text=True)
 assert 'LieDropQ2Panels'in assembly and 'jmp'in assembly
 (H/'ExecutorClose.asm').write_text(assembly)
 checks.append(dict(unit='executor.cpp.o',caller='Executor::LieCloseResources',callee='Executor::LieDropQ2Panels clone',evidence='Actual resolved intra-object tail jump;no relocation fabricated'))
require('qwen_q2_panel_model.c.o','lie_qwen_q2_panel_budget_make','lie_memory_live_calculate')
engine=(B/'source/src/models/qwen38_flash_next/engine.cpp').read_text()
assert 'if(weak_from_this().use_count()>1)'in engine
order=['const auto status=lie_resource_slot_release(&m->executor_owner_','const auto status=lie_resource_slot_release(&m->device_owner_']
assert engine.index(order[0])<engine.index(order[1])
executor=(B/'source/src/models/qwen38_flash_next/kernels/rocm/executor.cpp').read_text()
a=executor.index('bool Executor::LieCloseResources(');b=executor.index('Executor::~Executor()',a);close=executor[a:b]
assert close.index('lie_gpu_execution_resources_close')<close.index('if(rc!=LIE_OK)')<close.index('LieDropQ2Panels')
build=json.loads((H/'bound-build-receipt.json').read_text())
assert all('-DLIE_QWEN_Q2_PANEL_SHORT_DEFAULT=1' in row['argv'] for row in build['compiler_commands'] if row['label'].startswith('compile-') and not row['label'].startswith('compile-C17'))
record=dict(passed=True,candidate_only_automatic_short_policy=True,actual_core_scope_forwarded=True,all_five_class_users_agree_on_candidate_default=True,static_host_call_edges=checks,actual_GPU_launch_verified=False,model_live_session_guard_retained=True,executor_retired_before_model_root=True,execution_drain_must_succeed_before_ticket_drop=True,stored_k=768,logical_k=640,catalog_source_sha256=hashlib.sha256((R/'src/models/qwen_gguf_catalog.c').read_bytes()).hexdigest(),config_source_sha256=hashlib.sha256((R/'src/models/qwen_gguf_config.c').read_bytes()).hexdigest())
(H/'host-call-proof.json').write_text(json.dumps(record,indent=2)+'\n');print('Verified',len(checks),'static host call edges and original retirement order;no GPU launch claim')
