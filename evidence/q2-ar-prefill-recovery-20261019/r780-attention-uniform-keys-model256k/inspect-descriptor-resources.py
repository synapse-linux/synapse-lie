# SPDX-License-Identifier: MIT
"""Compare saved actual AMDGPU descriptor requests; never infer measured occupancy."""
import hashlib,json,os,struct,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
out=H/'descriptor-resource-check';out.mkdir(exist_ok=False);commands=[]
def run(label,argv):
 p=subprocess.run(argv,capture_output=True,timeout=60)
 (out/(label+'.stdout')).write_bytes(p.stdout);(out/(label+'.stderr')).write_bytes(p.stderr)
 commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode))
 (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert p.returncode==0,(label,p.stderr.decode(errors='replace'))
 return p.stdout
run('compile-ABI-probe',['c++','-std=c++20','-O2','-Wall','-Wextra','-Werror',str(H/'kernel-descriptor-layout.cpp'),'-o',str(out/'layout-probe')])
layout=json.loads(run('execute-ABI-probe',[str(out/'layout-probe')]))
assert layout['descriptor_bytes']==64
B=E/'r776-attention-uniform-keys-build-r2';bp=read(B/'masked-build-plan.json');w=B/bp['label']/'workspace';receipt=read(w/'build-receipt.json');audit=receipt['static_audit'];assert receipt['passed']and audit['passed']
proof=read(H/'actual-model-launch-proof.json');assert proof['passed']and proof['whole_loaded_target_images_verified']
plan=read(H/'window-plan.json');objects={}
for role in ['parent','candidate']:
 image=w/'numerical-images'/role/'co00.hsaco';image_sha=sha(image)
 assert image_sha==audit['objects'][role]['image_sha256']==plan['expected_image'][role]['sha256']
 raw=image.read_bytes();elf,=json.loads(run(role+'-ELF-symbols',['llvm-readelf','--elf-output-style=JSON','--symbols','--sections',str(image)]))
 assert elf['FileSummary']['Format']=='elf64-amdgpu'
 functions={}
 for phase in ['early','late']:
  fn=audit['objects'][role]['functions'][phase];md=fn['full_metadata'];name=md['.symbol']
  entries=[s['Symbol']for s in elf['Symbols']if s['Symbol']['Name']['Name']==name];assert len(entries)==1;sym=entries[0]
  assert sym['Type']['Name']=='Object'and sym['Size']==64
  section,=[s['Section']for s in elf['Sections']if s['Section']['Index']==sym['Section']['Value']]
  assert section['Type']['Name']=='SHT_PROGBITS'and section['Flags']['Value']&2 and not section['Flags']['Value']&1
  start=section['Offset']+sym['Value']-section['Address'];end=start+64
  assert section['Offset']<=start<end<=section['Offset']+section['Size']<=len(raw)
  descriptor=raw[start:end];u32=lambda key:struct.unpack_from('<I',descriptor,layout[key])[0]
  entry=sym['Value']+struct.unpack_from('<q',descriptor,layout['entry_offset'])[0];assert entry==fn['address']
  assert u32('group_offset')==md['.group_segment_fixed_size']==29744
  assert u32('private_offset')==md['.private_segment_fixed_size']==0
  assert u32('kernarg_offset')==md['.kernarg_segment_size']
  props=struct.unpack_from('<H',descriptor,layout['properties_offset'])[0];assert props&layout['wave32_mask']and md['.wavefront_size']==32
  r1=u32('rsrc1_offset')
  functions[phase]=dict(symbol=name,descriptor_address=sym['Value'],descriptor_sha256=hashlib.sha256(descriptor).hexdigest(),entry_points_to_exact_function=True,
   used_VGPR=md['.vgpr_count'],used_SGPR=md['.sgpr_count'],rsrc1=r1,rsrc2=u32('rsrc2_offset'),rsrc3=u32('rsrc3_offset'),
   granulated_VGPR_request=(r1&layout['vgpr_mask'])>>layout['vgpr_shift'],granulated_SGPR_request=(r1&layout['sgpr_mask'])>>layout['sgpr_shift'],
   LDS_bytes=u32('group_offset'),scratch_bytes=u32('private_offset'),wave32=True)
 objects[role]=dict(path=str(image.relative_to(R)),sha256=image_sha,functions=functions)
comparison={}
for phase in ['early','late']:
 a,b=[objects[role]['functions'][phase]for role in ['parent','candidate']]
 comparison[phase]=dict(used_VGPR_before=a['used_VGPR'],used_VGPR_after=b['used_VGPR'],granulated_VGPR_request_before=a['granulated_VGPR_request'],granulated_VGPR_request_after=b['granulated_VGPR_request'],
  VGPR_request_encoding_equal=a['granulated_VGPR_request']==b['granulated_VGPR_request'],all_resource_words_equal=all(a[k]==b[k]for k in ['rsrc1','rsrc2','rsrc3']),LDS_and_scratch_equal=all(a[k]==b[k]for k in ['LDS_bytes','scratch_bytes']))
headers={str(p):sha(p)for p in [Path('/usr/include/llvm/Support/AMDHSAKernelDescriptor.h'),Path('/usr/include/llvm/Config/llvm-config.h')]}
result=dict(passed=True,CPU_only=True,GPU_used=False,new_GPU_work=False,model_inference=False,layout=layout,installed_primary_header_sha256=headers,objects=objects,comparison=comparison,
 reduction_in_used_VGPR_is_not_measured_occupancy=True,actual_occupancy_measured=False,actual_physical_bandwidth_measured=False,timing_cause_proven=False,workload_or_kernel_changed=False,
 code_object_bytes_unchanged=True,model_launch_proof_sha256=sha(H/'actual-model-launch-proof.json'),plan_sha256=sha(H/'window-plan.json'),reader_source_sha256=sha(Path(__file__)),probe_source_sha256=sha(H/'kernel-descriptor-layout.cpp'))
for role,obj in objects.items():assert sha(R/obj['path'])==obj['sha256']
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,comparison=comparison,actual_occupancy_measured=False,GPU_used=False)))
