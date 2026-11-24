# SPDX-License-Identifier: MIT
"""Bind the current selected output function and audit both exact-shape bodies."""
import collections,hashlib,json,os,re,struct,subprocess,sys
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def md(p):
 s=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(p)],text=True)
 return{x['.name']:x for x in yaml.safe_load(s[s.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}
def descriptor(p,symbol):
 with p.open('rb')as f:
  e=ELFFile(f);s,=e.get_section_by_name('.symtab').get_symbol_by_name(symbol+'.kd');sec=e.get_section(s['st_shndx']);off=s['st_value']-sec['sh_addr'];raw=sec.data()[off:off+64]
  entry,=e.get_section_by_name('.symtab').get_symbol_by_name(symbol)
  assert s['st_size']==64 and s['st_value']+struct.unpack_from('<q',raw,16)[0]==entry['st_value']
  return raw
build=read(H/'build-result.json');obj=R/build['object']['path'];assert sha(obj)==build['object']['sha256']
images=extract_codeobjects(obj,H/'images-final');assert len(images)==1
image=images[0];new=md(image)
oldrecord=read(E/'r595-dominant-fixed-path-intake/analysis.json')['priced_operator'];native=oldrecord['metadata']['.name']
hits=[p for p in (E/'r654-ssm-grid4-normal-preparation/normal-complete-images').glob('*.hsaco')if native.encode()in p.read_bytes()]
assert len(hits)==1;normal=hits[0];old=md(normal)
assert native in new and new[native]==old[native]
assert function_extent(normal,native)[2]==function_extent(image,native)[2]
a,b=descriptor(normal,native),descriptor(image,native);assert a[:16]+a[24:]==b[:16]+b[24:]
roles={'native':native}
for role,name in [('shape','OutputFixedShapeKernel'),('full','OutputFullTileKernel')]:
 names=[n for n in new if name in n];assert len(names)==1;roles[role]=names[0]
resources={}
for role,symbol in roles.items():
 m=new[symbol];raw=descriptor(image,symbol)
 assert m['.wavefront_size']==32 and m['.max_flat_workgroup_size']==256
 assert m['.private_segment_fixed_size']==m['.vgpr_spill_count']==m['.sgpr_spill_count']==0
 assert m['.group_segment_fixed_size']==49152
 assert m['.kernarg_segment_size']==(160 if role=='native'else 24)
 assert len(m['.args'])==(12 if role=='native'else 3)
 for i in range(3):assert m['.args'][i]==new[native]['.args'][i]
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','-d','--disassemble-symbols='+symbol,str(image)],text=True)
 path=H/(role+'-ISA.txt');path.write_text(text);isa=count_function(image,symbol,text);assert isa['full_function_byte_coverage']
 ops=isa['instructions'];assert ops['v_wmma_f32_16x16x16_f16']==64
 assert ops['s_barrier']==2 and ops.get('global_load_b128',0)>0 and ops.get('global_load_u16',0)>0
 assert ops.get('global_store_b128',0)>0 and not any('buffer_load' in op for op in ops)
 resources[role]=dict(symbol=symbol,metadata=m,ISA=isa,descriptor_hex=raw.hex(),
  descriptor_reserved_VGPR=((struct.unpack_from('<I',raw,48)[0]&63)+1)*8,
  disassembly=str(path.relative_to(R)),disassembly_sha256=sha(path),runtime_launch_verified=False,occupancy_measured=False)
composition=read(R/'build/output-fixed-r682-r3/output-fixed-body.composition.json')
assert composition['reverse_projection_exact']and composition['reversible_guard_and_register_edits']==6
assert '100% tests passed out of 4'in(H/'CTest.log').read_text()
command,=[x['command']for x in read(R/'build/output-fixed-r682-r3/compile_commands.json')if x['file'].endswith('/output-fixed-probe.hip')]
for flag in ('-O3','-ffast-math','-fno-finite-math-only','--offload-arch=gfx1151','-std=c++20'):assert flag in command
r=dict(passed=True,GPU_used=False,object=build['object'],image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size),
 current_normal_output_function_and_full_metadata_exact=True,normal_module=dict(path=str(normal.relative_to(R)),sha256=sha(normal)),
 native_descriptor_resource_bytes_exact=True,resources=resources,composition=composition,resolved_HIP_command=command,
 original_Q8_0_F16_F32_values_and_K16_order=True,new_weight_or_input_format=False,
 whole_normal_module_equality_claimed=False,other_normal_functions_not_selected_by_qualifier=True,
 normal_default_changed=False,numerical_GPU_qualified=False,performance_assessed=False,model_PP_TG_measured=False)
(H/'ISA-audit.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,resources={k:dict(VGPR=v['metadata']['.vgpr_count'],reserved_VGPR=v['descriptor_reserved_VGPR'],SGPR=v['metadata']['.sgpr_count'],LDS=v['metadata']['.group_segment_fixed_size'],kernarg=v['metadata']['.kernarg_segment_size'],packets=v['ISA']['instruction_packets'])for k,v in resources.items()})))
