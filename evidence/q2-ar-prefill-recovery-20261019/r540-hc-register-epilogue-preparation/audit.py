# SPDX-License-Identifier: MIT
"""Complete selected-function/metadata and original host-entry invariant gate."""
from pathlib import Path
import hashlib,importlib.util,json,os,subprocess,sys
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-hc-register-epilogue-r540'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
os.environ['TMPDIR']=str(B/'tmp')
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
spec=importlib.util.spec_from_file_location('isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py');audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def functions(p,host=False):
 with Path(p).open('rb')as f:
  elf=ELFFile(f);out={}
  for s in elf.get_section_by_name('.symtab').iter_symbols():
   if s['st_info']['type']!='STT_FUNC'or not s['st_size']:continue
   if host:
    section=elf.get_section(s['st_shndx']);begin=s['st_value']-section['sh_addr'];out[s.name]=section.data()[begin:begin+s['st_size']]
   else:out[s.name]=function_extent(p,s.name)[2]
  return out
parent=read(H.parent/'r528-hc-deferred-surface-preparation/selected-ISA.json')['functions']['HcMixDeferredNormKernel']
paths={'selected':R/parent['module']};assert sha(paths['selected'])==parent['module_sha256']
for role in ['native','candidate']:
 images=extract_codeobjects(B/(role+'.o'),H/(role+'-images'));assert len(images)==1;paths[role]=images[0]
bodies={r:functions(p)for r,p in paths.items()};md={r:{x['.name']:x for x in audit.metadata([p])}for r,p in paths.items()}
assert len(bodies['selected'])==24
assert bodies['selected']==bodies['native'] and md['selected']==md['native']
for n,v in bodies['selected'].items():assert bodies['candidate'][n]==v and md['candidate'][n]==md['selected'][n],n
added=set(bodies['candidate'])-set(bodies['selected']);assert len(added)==1;candidate=added.pop();assert 'HcMixRegisterEpilogueKernel'in candidate
public={n:v for n,v in functions(R/'build/q2-hc-moe-normal-candidate-r509/hc.hip.o',True).items()if n.startswith('lie_hip_qwen_')};assert len(public)==20
for role in ['native','candidate']:
 host=functions(B/(role+'.o'),True)
 assert all(host[n]==v for n,v in public.items()),role
rows={}
for role,key,name in [('parent','selected',parent['symbol']),('candidate','candidate',candidate)]:
 image=paths[key];meta=md[key][name];args=[a for a in meta['.args']if not a['.value_kind'].startswith('hidden_')]
 assert len(args)==11 and meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==512
 result=subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+name,str(image)],capture_output=True,text=True,check=True,timeout=60)
 asm=H/(role+'.asm');asm.write_text(result.stdout);isa=count_function(image,name,result.stdout)
 assert any(n.startswith('v_wmma_')for n in isa['instructions'])
 rows[role]=dict(symbol=name,module=str(image.relative_to(R)),module_sha256=sha(image),metadata=meta,ISA=isa,explicit_args=len(args),assembly_sha256=sha(asm))
# ABI layout remains full11 even when the private null-Q8 argument is unused.
for field in ['.kernarg_segment_size','.wavefront_size','.max_flat_workgroup_size']:
 assert rows['parent']['metadata'][field]==rows['candidate']['metadata'][field],field
for a,b in zip(rows['parent']['metadata']['.args'],rows['candidate']['metadata']['.args'],strict=True):
 for field in ['.offset','.size','.value_kind','.address_space']:
  assert a.get(field)==b.get(field),(field,a,b)
assert rows['parent']['metadata']['.group_segment_fixed_size']==rows['candidate']['metadata']['.group_segment_fixed_size']==24576
assert rows['candidate']['ISA']['instructions'].get('s_barrier')==18
# Remove only private preprocessor branches and recover exactly the prior body.
previous=read(H/'hypothesis.json')['parent_commit'];p='kernels/hip/qwen_flash/hc_mix_deferred_body.inc'
old=subprocess.check_output(['git','show',previous+':'+p],cwd=R,text=True)
new=(R/p).read_text()
guard='''#if defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#if LIE_QUALIFY_HC_REGISTER_EPILOGUE != 1 || defined(LIE_QUALIFY_HC_DEFERRED_BM128)
#error "Unsupported private HC register epilogue qualification"
#endif
#endif
'''
branch='''#if defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#include "hc_register_epilogue.inc"
#else
'''
assert new.count(guard)==new.count(branch)==1
assert new.replace(guard,'').replace(branch,'').replace('    return;\n#endif\n  }','    return;\n  }')==old
q='kernels/hip/qwen_flash/hc_deferred.hpp';guard2='''#if defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#error "Private HC register epilogue must not alter the native translation unit"
#endif
'''
assert (R/q).read_text().replace(guard2,'')==subprocess.check_output(['git','show',previous+':'+q],cwd=R,text=True)
proof=dict(passed=True,CPU_only=True,GPU_used=False,full_native_functions_and_metadata_exact=24,public_native_host_bodies_exact=20,
 original_body_restored_byte_exact=True,full11argument_ABI_layout_exact=True,original_body_sha256=hashlib.sha256(old.encode()).hexdigest(),
 rows=rows,objects={r:dict(path=str((B/(r+'.o')).relative_to(R)),sha256=sha(B/(r+'.o')))for r in ['native','candidate']},
 source_logical_LDS_gate_bytes_per_CTA=[524288,262144],source_CTA_barriers_per_CTA=[44,36],
 static_only=True,occupancy_measured=False,physical_DRAM_traffic_measured=False,operator_performance_assessed=False,model_inference=False,normal_default_changed=False)
(H/'ISA-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(dict(passed=True,resources={r:dict(VGPR=x['metadata']['.vgpr_count'],SGPR=x['metadata']['.sgpr_count'],LDS=x['metadata']['.group_segment_fixed_size'],scratch=x['metadata']['.private_segment_fixed_size'],VGPR_spills=x['metadata']['.vgpr_spill_count'],packets=x['ISA']['instruction_packets'],barriers=x['ISA']['instructions'].get('s_barrier',0),WMMA=sum(v for n,v in x['ISA']['instructions'].items()if n.startswith('v_wmma_')))for r,x in rows.items()})))
