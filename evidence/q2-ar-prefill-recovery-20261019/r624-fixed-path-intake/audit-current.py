# SPDX-License-Identifier: MIT
"""Closed R622 prefill budget and byte-complete HC function/resource intake."""
import collections,csv,hashlib,importlib.util,json,math,re,struct,subprocess,sys
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
Q=E/'r622-ssm-lds-colour-model8k';F=E/'r606-selected-sustained-profile'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(Q/'window-plan.json');root=Q/p['label'];v=read(Q/'verification.json');strong=read(root/'strong-closure.json')
assert v['passed']and v['external_passed']and read(Q/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
q=read(root/'independent-review.json');assert q['passed']and q['actual_lds_colour_launches_verified']
frozen=read(F/'window-plan.json');helper=F/'stage-helpers.py'
assert sha(helper)==frozen['staged_sha256']['stage-helpers.py']
spec=importlib.util.spec_from_file_location('retained_full_family_rules',helper);rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
# The new exact symbol maps to its already-qualified native family, not a new
# regex that could hide other dispatches. Keep its actual name in kernel rows.
family=lambda name:rules.family(p['native_kernel']if name==p['candidate_kernel']else name)
try:family('deliberately unknown reached kernel')
except ValueError:pass
else:raise AssertionError('Unknown classification accepted')
families=[];kernels=[];selected_resources={};trace_inputs=[]
for profile in q['profiles']:
 trace=root/profile['path'];assert sha(trace)==profile['sha256']==strong['artifact_hashes'][profile['path']]
 with trace.open()as stream:events=list(csv.DictReader(stream))
 events.sort(key=lambda x:(int(x['Start_Timestamp']),int(x['End_Timestamp'])))
 rows=[];phase=None;chunks=0;decodes=0;seen=set()
 for row in events:
  key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
  if '::EmbedKernel('in row['Kernel_Name']:
   n=int(row['Grid_Size_X'])//256;assert n in (2048,1)
   if n==2048:assert phase!='decode';phase='prefill';chunks+=1
   else:assert chunks==4;phase='decode';decodes+=1
  if phase=='prefill':rows.append(row)
 assert chunks==4 and decodes==1
 spans=[(int(x['Start_Timestamp']),int(x['End_Timestamp']),x)for x in rows]
 assert rules.totals(spans)==profile['prefill']
 times=collections.Counter();calls=collections.Counter();ft=collections.Counter();fc=collections.Counter()
 family_samples=collections.defaultdict(list);kernel_samples=collections.defaultdict(list)
 for row in rows:
  name=row['Kernel_Name'];duration=int(row['End_Timestamp'])-int(row['Start_Timestamp']);assert duration>0
  tag=family(name);times[name]+=duration;calls[name]+=1;ft[tag]+=duration;fc[tag]+=1
  family_samples[tag].append(duration);kernel_samples[name].append(duration)
  if not profile['candidate']and any(key in name for key in ('HcDownFixedSurfaceKernel','HcMoeHalfIssueFenceKernel')):
   values=tuple(int(row[k])for k in ('VGPR_Count','SGPR_Count','LDS_Block_Size','Scratch_Size','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z'))
   selected_resources.setdefault(name,set()).add(values)
 assert dict(times)==profile['prefill_durations_ns']and dict(calls)==profile['prefill_counts']
 assert sum(ft.values())==profile['prefill']['kernel_ns']
 for name,value in sorted(ft.items(),key=lambda x:-x[1]):
  families.append(dict(arm='candidate'if profile['candidate']else'control',family=name,ms_per_2048_chunk=value/4e6,share_percent=value/profile['prefill']['kernel_ns']*100,dispatches_per_chunk=fc[name]/4,mean_dispatch_us=value/fc[name]/1e3,p95_dispatch_us=sorted(family_samples[name])[math.ceil(.95*fc[name])-1]/1e3))
 for name,value in sorted(times.items(),key=lambda x:-x[1]):
  kernels.append(dict(arm='candidate'if profile['candidate']else'control',family=family(name),name=name,ms_per_2048_chunk=value/4e6,share_percent=value/profile['prefill']['kernel_ns']*100,calls=calls[name],ms_per_call=value/calls[name]/1e6,p95_dispatch_us=sorted(kernel_samples[name])[math.ceil(.95*calls[name])-1]/1e3))
 trace_inputs.append(dict(path=str(trace.relative_to(R)),sha256=sha(trace),prefill_chunks=4,unclassified_ns=0,diagnostic_decode_steps_excluded=1,phase_totals=profile['prefill'],trace_interval_covered_percent=100*profile['prefill']['union_ns']/profile['prefill']['span_ns'],hardware_busy_percent=None))
# Static function identity is bound to the actual R622 control executable, not
# an assumed loaded HC image. Only the SSM image was captured in that run.
sys.path.insert(0,str(R/'tools/qualification'))
from amdgpu_function_isa import count_function
build=read(Q/'build-receipt.json');assert sha(R/build['binaries']['captured']['path'])==build['binaries']['captured']['sha256']
assert build['other35_complete_GPU_images_exact']and build['old25_GPU_functions_and_full_metadata_exact']
model_archive=R/build['archives']['model']['path']
assert sha(model_archive)==build['archives']['model']['sha256']
caller_dump=subprocess.check_output(['nm','-A','-u',str(model_archive)],text=True)
callers=[line for line in caller_dump.splitlines()if line.endswith(' lie_hip_qwen_hc_down_fixed_surface')]
assert len(callers)==1 and ':executor.cpp.o:'in callers[0]
(H/'actual-model-HC-caller.txt').write_text('\n'.join(callers)+'\n')
targets=list(selected_resources);assert len(targets)==2
found={name:[]for name in targets}
for image in sorted((Q/'selected-complete-images').glob('*.hsaco')):
 names=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-nm','--defined-only',str(image)],text=True)
 if not any(key in names for key in ('HcDownFixedSurfaceKernel','HcMoeHalfIssueFenceKernel')):continue
 raw=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
 body=raw[raw.index('amdhsa.kernels:'):]
 if '\n...'in body:body=body[:body.index('\n...')]
 md={x['.name']:x for x in yaml.safe_load(body)['amdhsa.kernels']}
 demangled=subprocess.check_output(['c++filt'],input='\n'.join(md)+'\n',text=True).splitlines()
 for symbol,name in zip(md,demangled,strict=True):
  if name in found:found[name].append((image,symbol,md[symbol]))
resources=[]
for index,name in enumerate(targets):
 assert len(found[name])==1,(name,len(found[name]));image,symbol,md=found[name][0]
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+symbol,str(image)],text=True)
 path=H/('hc-resource-'+str(index)+'.isa.txt');path.write_text(text);isa=count_function(image,symbol,text)
 assert isa['full_function_byte_coverage']and md['.wavefront_size']==32
 with image.open('rb')as f:
  elf=ELFFile(f);syms=elf.get_section_by_name('.symtab').get_symbol_by_name(md['.symbol']);assert len(syms)==1
  sym=syms[0];section=elf.get_section(sym['st_shndx']);at=sym['st_value']-section['sh_addr'];data=section.data()[at:at+64]
  reserved=((struct.unpack_from('<I',data,48)[0]&63)+1)*8
 assert len(selected_resources[name])==1
 observed=next(iter(selected_resources[name]))
 assert observed[0]==reserved and observed[2]==md['.group_segment_fixed_size']and observed[3]==md['.private_segment_fixed_size']
 assert md['.vgpr_count']<=reserved
 resources.append(dict(reached_name=name,module=str(image.relative_to(R)),module_sha256=sha(image),symbol=symbol,
  metadata=md,descriptor_reserved_VGPR=reserved,profiled_resources_geometry=list(observed),ISA=isa,
  disassembly=str(path.relative_to(R)),disassembly_sha256=sha(path),runtime_HC_module_capture=False))
for name,rows in (('families.csv',families),('kernels.csv',kernels)):
 with(H/name).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['kernels/hip/qwen_flash/hc_down_fixed_surface.hip','kernels/hip/qwen_flash/hc_down_f16.hip','kernels/hip/qwen_flash/hc_down_f16_body.inc','src/models/qwen_hc.c','kernels/hip/qwen_flash/hc_moe_model_entry.inc','kernels/hip/qwen_flash/hc_moe_issue_fence.hpp','adapters/gufo-state/qwen-hc-down-fixed-surface-candidate-edits.json']
out=dict(schema='lie.qwen.fixed-path-intake.v1',passed=True,GPU_used=False,new_model_inference=False,new_kernel=False,
 source_run=p['label'],source_plan_sha256=sha(Q/'window-plan.json'),profiled_control_binary=build['binaries']['captured'],
 model_archive=dict(path=str(model_archive.relative_to(R)),sha256=sha(model_archive)),actual_model_HC_callers=callers,
 traces=trace_inputs,all_prefill_rows_classified=True,unknown_family_negative_control=True,
 family_rule_source=str(helper.relative_to(R)),family_rule_sha256=sha(helper),families=families,
 target_resources=resources,source_sha256={s:sha(R/s)for s in sources},
 original_HC_down_shape=dict(M=320,K=10240,T=2048,BM=64,BN=32,WTM=16,WTN=16,BK=256,NBUF=1),
 original_HC_down_values='Original F16 weights/input;two ordered K16 FP32 chains,scale0.25,SiLU,F32 publication and RN-half publication preserved.',
 actual_model_performance_compared=False,physical_bandwidth_measured=False,occupancy_measured=False,
 descriptor_reservation_is_not_occupancy=True,normal_default_changed=False,
 active_GPU_scope_untouched='R623 existing driver48992;no additional GPU work',audit_source_sha256=sha(Path(__file__)),future_grant=False)
(H/'intake.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,families=[x for x in families if x['arm']=='control'],resources=[dict(name=x['reached_name'].split('(')[0],used_VGPR=x['metadata']['.vgpr_count'],reserved_VGPR=x['descriptor_reserved_VGPR'],LDS=x['metadata']['.group_segment_fixed_size'],scratch=x['metadata']['.private_segment_fixed_size'],packets=x['ISA']['instruction_packets'])for x in resources])))
