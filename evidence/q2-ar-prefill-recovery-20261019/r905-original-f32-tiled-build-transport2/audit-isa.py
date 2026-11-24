# SPDX-License-Identifier: MIT
"""Exact function-byte ISA audit of the newly compiled F32-only module."""
import hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R/'tools/qualification'))
import amdgpu_function_isa as fn
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');v=read(H/'verification.json');root=H/p['label'];b=read(root/'build-result.json')
assert v['passed']and v['external_passed']and b['passed']
images=list((root/'build/new-images').glob('*.hsaco'));assert len(images)==1
image=images[0];assert sha(image)==b['new_image_sha256']
notes=subprocess.run(['llvm-readelf','--notes',str(image)],capture_output=True,text=True,check=True).stdout
(H/'isa-notes.txt').write_text(notes);assert re.search(r'amdhsa.target:\s+amdgcn-amd-amdhsa--gfx1151\s',notes)
blocks=notes.split('  - .args:')[1:];assert len(blocks)==2
records=[]
for i,block in enumerate(blocks):
 def field(name):
  values=re.findall(r'^    \.'+re.escape(name)+r':\s*(\S+)',block,re.M)
  assert len(values)==1,name
  return values[0]
 symbol=field('name');assert 'F32StackTile32K32Kernel'in symbol
 extent=fn.function_extent(image,symbol);fn.kernel_descriptor(image,symbol)
 result=subprocess.run(['llvm-objdump','--disassemble-symbols='+symbol,str(image)],capture_output=True,text=True,check=True)
 (H/f'isa-{i}.txt').write_text(result.stdout)
 counts=fn.count_function(image,symbol,result.stdout)
 numeric={name:int(field(name))for name in ('vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','max_flat_workgroup_size','wavefront_size','kernarg_segment_size')}
 assert numeric['vgpr_count']>0 and numeric['sgpr_count']>0
 assert numeric['group_segment_fixed_size']==8448 and numeric['max_flat_workgroup_size']==256
 assert numeric['wavefront_size']==32 and numeric['kernarg_segment_size']==24
 assert all(numeric[name]==0 for name in ('private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count'))
 ops=counts['instructions'];fma=sum(n for name,n in ops.items()if name.startswith('v_fma')and'f32'in name)
 # A VOPD packet has two operations. Count both validated-byte statements;
 # the packet inventory intentionally records only its first mnemonic.
 operation_counts={}
 for match in fn._INSTRUCTION.finditer(result.stdout):
  if not extent[0]<=int(match.group(2),16)<extent[0]+extent[1]:continue
  statement=match.group(0).split('//',1)[0].strip()
  parts=statement.split('::');assert len(parts)in(1,2)
  if len(parts)==2:assert all(x.strip().startswith('v_dual_')for x in parts)
  for part in parts:
   opcode=part.strip().split()[0];operation_counts[opcode]=operation_counts.get(opcode,0)+1
 fma_operations=sum(n for name,n in operation_counts.items()if re.fullmatch(r'v_(?:dual_)?fmac?_f32(?:_e(?:32|64))?',name))
 assert fma_operations==128
 assert not any('f16'in name or'bf16'in name for name in operation_counts)
 wide=sum(n for name,n in ops.items()if name.startswith(('global_load_b128','global_load_dwordx4')))
 assert fma>0 and wide>0 and not any('f16'in name or'bf16'in name for name in ops)
 assert not any(name.startswith(('scratch_','flat_scratch'))for name in ops)
 records.append(dict(metadata=numeric,F32_single_FMA_packets=fma,F32_FMA_operations_including_VOPD=fma_operations,operation_counts_including_both_VOPD_slots=operation_counts,wide128_global_load_packets=wide,
  static_barrier_packets=sum(n for name,n in ops.items()if name.startswith('s_barrier')),**counts))
result=dict(passed=True,source_sha256=sha(Path(__file__)),module_sha256=sha(image),module_bytes=image.stat().st_size,
 exact_ELF_function_and_descriptor_bytes_checked=True,kernels=records,actual_GPU_launch=False,
 runtime_register_pressure_or_occupancy_measured=False,numerical_GPU_qualified=False,speed_measured=False,
 tooling_sha256={str(x):sha(x)for x in (R/'tools/qualification/amdgpu_function_isa.py',R/'tools/qualification/hip_codeobjects.py',Path('/usr/bin/llvm-objdump'),Path('/usr/bin/llvm-readelf'))},future_grant=False)
(H/'isa-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,module_bytes=result['module_bytes'],kernels=[{k:x[k]for k in ('metadata','F32_single_FMA_packets','F32_FMA_operations_including_VOPD','wide128_global_load_packets','static_barrier_packets','byte_size','instruction_packets')}for x in records],actual_GPU_launch=False)))
