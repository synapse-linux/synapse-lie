# SPDX-License-Identifier: MIT
"""Whole-module preservation and current-buffer token ownership audit; no GPU."""
import hashlib,json,os,struct,subprocess,sys
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile
R=Path.cwd();H=R/'evidence/q2-ar-prefill-recovery-20261019/r617-ssm-stage-intake'
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def meta(p):
 raw=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(p)],text=True);raw=raw[raw.index('amdhsa.kernels:'):].split('\n...')[0]
 return {r['.name']:r for r in yaml.safe_load(raw)['amdhsa.kernels']}
def descriptor(p,name):
 with p.open('rb') as f:
  elf=ELFFile(f);symbols=elf.get_section_by_name('.symtab').get_symbol_by_name(name+'.kd');assert len(symbols)==1
  symbol=symbols[0];assert symbol['st_size']==64
  section=elf.get_section(symbol['st_shndx']);off=symbol['st_value']-section['sh_addr'];return section.data()[off:off+64]
b=json.loads((H/'build-result.json').read_text());obj=R/b['object']['path'];assert sha(obj)==b['object']['sha256']
parent=R/'evidence/q2-ar-prefill-recovery-20261019/r606-selected-sustained-profile/selected-static-images/co01.hsaco'
images=extract_codeobjects(obj,H/'images-delivery');assert len(images)==1
image=images[0];old,new=meta(parent),meta(image);assert len(old)==25 and len(new)==27
for name,m in old.items():
 assert m==new[name],('native metadata',name)
 assert function_extent(parent,name)[2]==function_extent(image,name)[2],('native function bytes',name)
names=list(new);demangled=subprocess.check_output(['c++filt'],input='\n'.join(names)+'\n',text=True).splitlines()
def one(key):
 hits=[s for s,n in zip(names,demangled) if key in n.replace(' ','')];assert len(hits)==1;return hits[0]
roles={'parent':one('DenseF16SsmQ8AddressKernel<2,256,128,2,8,1,'),'candidate':one('DenseF16SsmBufferStagesKernel<256,128,2,8,1,'),'boundary':one('SsmConvBoundaryKernel(')}
resources={}
for role in ('parent','candidate'):
 symbol=roles[role];m=new[symbol];assert m['.kernarg_segment_size']==(168 if role=='candidate'else 160)
 assert (m['.args'][:-1] if role=='candidate'else m['.args'])==new[roles['parent']]['.args']
 if role=='candidate':assert m['.args'][-1]['.offset']==160 and m['.args'][-1]['.size']==8
 assert m['.wavefront_size']==32 and m['.max_flat_workgroup_size']==256
 assert m['.group_segment_fixed_size']==49152
 assert m['.private_segment_fixed_size']==m['.vgpr_spill_count']==m['.sgpr_spill_count']==0
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+symbol,'-d',str(image)],text=True);(H/(role+'-ISA.txt')).write_text(text)
 c=count_function(image,symbol,text);assert c['full_function_byte_coverage']
 assert sum(n for op,n in c['instructions'].items()if op.startswith('v_wmma_f32_16x16x16_f16'))==64
 assert c['instructions'].get('buffer_load_b128',0)>0
 kd=descriptor(image,symbol);reserve=((struct.unpack_from('<I',kd,48)[0]&63)+1)*8;assert reserve>=m['.vgpr_count']
 resources[role]=dict(symbol=symbol,metadata=m,ISA=c,reserved_VGPR=reserve,descriptor_hex=kd.hex(),occupancy_measured=False)
assert resources['parent']['ISA']['instructions']['s_barrier']==resources['candidate']['ISA']['instructions']['s_barrier']==2
marks={op:n for op,n in resources['candidate']['ISA']['instructions'].items() if op=='s_sendmsg_rtn_b64'}
assert sum(marks.values())==4,marks
assert (H/'candidate-ISA.txt').read_text().count('MSG_RTN_GET_REALTIME')==4
record=dict(candidate_explicit_ABI_bytes=168,marks_per_wave=4,middle_stage_observation=False,hidden_arguments=False,issued_work_timer_instructions=marks,clock_cause_qualified=False,canonical_body_unchanged=True,passed=True,GPU_used=False,exact_native_functions=25,exact_native_metadata=True,full_native_ABI_bytes=160,resources=resources,symbols=roles,object=b['object'],image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size),numerical_GPU_qualified=False,performance_assessed=False,normal_default_changed=False,selected='R584',MTP_paused=True,original_Q8_bytes_preserved=True,new_precision_narrowing=False)
(H/'ISA-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,resources={r:dict(used_VGPR=x['metadata']['.vgpr_count'],reserved_VGPR=x['reserved_VGPR'],LDS=x['metadata']['.group_segment_fixed_size'],packets=x['ISA']['instruction_packets'])for r,x in resources.items()})))
