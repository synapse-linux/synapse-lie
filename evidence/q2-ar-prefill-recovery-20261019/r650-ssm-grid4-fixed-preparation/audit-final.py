# SPDX-License-Identifier: MIT
"""Current-parent complete native preservation and fixed-grid ISA/ABI proof."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
build=read(H/'attempt2/build-result.json');assert build['passed']and build['CPU_CTests']==5
assert read(H/'attempt2-thermal/result.json')['exit_code']==0
obj=R/build['object']['path'];assert sha(obj)==build['object']['sha256']
base=read(H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')['numerical_image']
parent=R/base['path'];assert sha(parent)==base['sha256']
images=extract_codeobjects(obj,H/'images-final');assert len(images)==1
image=images[0]
def metadata(f):
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(f)],text=True)
 text=text[text.index('amdhsa.kernels:'):].split('\n...')[0]
 return {x['.name']:x for x in yaml.safe_load(text)['amdhsa.kernels']}
old,new=metadata(parent),metadata(image);assert len(new)==len(old)+1
preserved=[]
for name,meta in old.items():
 assert meta==new[name],('native metadata changed',name)
 _,size,code=function_extent(parent,name);_,other,actual=function_extent(image,name)
 assert size==other and code==actual,('native code changed',name)
 preserved.append(dict(symbol=name,bytes=size,sha256=hashlib.sha256(code).hexdigest()))
names=list(new);demangled=subprocess.check_output(['c++filt'],input='\n'.join(names)+'\n',text=True).splitlines()
def one(key):
 hits=[s for s,n in zip(names,demangled)if key in n.replace(' ','')];assert len(hits)==1,(key,hits);return hits[0]
symbols=dict(parent=one('DenseF16SsmLdsColourKernel<256,128,2,8,1,'),candidate=one('DenseF16SsmGrid4FixedKernel<256,128,2,8,1,'),boundary=one('SsmConvBoundaryKernel('))
resources={}
for role in ['parent','candidate']:
 name=symbols[role];meta=new[name]
 assert meta['.kernarg_segment_size']==160 and len(meta['.args'])==12
 assert meta['.args']==new[symbols['parent']]['.args']
 assert meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==256
 assert meta['.group_segment_fixed_size']==49152
 assert meta['.private_segment_fixed_size']==meta['.vgpr_spill_count']==meta['.sgpr_spill_count']==0
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+name,'-d',str(image)],text=True)
 (H/(role+'-ISA.txt')).write_text(text)
 ins=count_function(image,name,text);assert ins['full_function_byte_coverage']
 assert ins['instructions'].get('v_wmma_f32_16x16x16_f16',0)==64
 assert ins['instructions'].get('buffer_load_b128',0)>0 and ins['instructions'].get('s_barrier',0)==2
 resources[role]=dict(symbol=name,metadata=meta,ISA=ins,occupancy_measured=False)
assert resources['parent']['ISA']['code_sha256']!=resources['candidate']['ISA']['code_sha256']
for op in ['buffer_load_u16','buffer_load_b128','global_load_b128','ds_store_b128','ds_load_b128','v_wmma_f32_16x16x16_f16','v_pk_add_f16','v_pk_fma_f16']:
 assert resources['parent']['ISA']['instructions'].get(op,0)==resources['candidate']['ISA']['instructions'].get(op,0),op
prior=H.parent/'r649-hc-up-panel-normal8k';p=read(prior/'window-plan.json');root=prior/p['label'];v=read(prior/'verification.json');strong=read(root/'strong-closure.json')
assert v['passed']and read(prior/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
profile=read(root/'independent-review.json')['profiles'][1]
target=next(n for n in profile['prefill_counts']if'DenseF16SsmLdsColourKernel<'in n)
chunks=profile['actual_prefill_chunks'];assert chunks==4 and profile['prefill_counts'][target]==144
source_files=['include/lie/qwen_ssm_grid.h','tools/qualification/ssm-grid4-fixed-compose.py','tools/qualification/ssm-grid4-fixed-entry.inc','tools/qualification/ssm-grid4-fixed-probe.hip','tools/qualification/ssm_grid4_fixed/CMakeLists.txt','tools/qualification/test-ssm-grid4-fixed-entry.cpp','tools/qualification/test-ssm-grid4-fixed-map.c','tools/qualification/test-ssm-grid4-fixed-compose.py','kernels/hip/qwen_flash/f16_projection_body.inc','kernels/hip/qwen_flash/ssm_lds_layout_kernel.inc','kernels/hip/qwen_flash/ssm_q8_model_entry.inc','kernels/hip/qwen_flash/ssm_q8_buffer.hpp','src/models/qwen_ssm_component.c','src/models/qwen_f16_projection.c']
result=dict(passed=True,CPU_only=True,GPU_work=False,new_model_requests=0,
 object=build['object'],image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size),
 symbols=symbols,resources=resources,exact_native_function_count=len(preserved),native_functions=preserved,
 complete_native_metadata_preserved=True,explicit_ABI_bytes=160,no_hidden_arguments=True,
 current_profile=dict(run=p['label'],trace_sha256=profile['sha256'],normal_binary_sha256=p['candidate_binary_sha256'],SSM_calls_per_chunk=36,SSM_ms_per_chunk=profile['prefill_durations_ns'][target]/chunks/1e6,SSM_kernel_time_share=profile['prefill_durations_ns'][target]/profile['prefill']['kernel_ns']),
 logical_bytes=dict(Q8_weights=44564480,weight_source_requests=713031680,activation_footprint=10485760,activation_source_requests=671088640),
 measured_DRAM_bytes=False,bandwidth_ceiling_claimed=False,
 allocation_launch_and_arithmetic_order_changed=False,numerical_GPU_qualified=False,performance_assessed=False,
 private_variant_only=True,actual_model_caller_qualification_pending=True,normal_selected='R648',MTP_paused=True,future_grant=False,
 source_sha256={f:sha(R/f)for f in source_files})
(H/'ISA-audit-final.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,native_functions_exact=len(preserved),ABI_bytes=160,resources={k:dict(VGPR=z['metadata']['.vgpr_count'],LDS=z['metadata']['.group_segment_fixed_size'],bytes=z['ISA']['byte_size'])for k,z in resources.items()})))
