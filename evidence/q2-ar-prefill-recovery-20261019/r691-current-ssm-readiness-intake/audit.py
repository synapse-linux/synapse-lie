# SPDX-License-Identifier: MIT
"""Bind active source and static load readiness to the selected SSM image."""
import hashlib,json,os,re,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
sys.path.insert(0,str(R/'tools/qualification'))
from amdgpu_function_isa import function_extent,count_function,_INSTRUCTION
normal=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
image=R/normal['numerical_image']['path'];assert sha(image)==normal['numerical_image']['sha256']
identity=read(E/'r654-ssm-grid4-normal-preparation/GPU-function-identity.json')
symbol=identity['candidate'];isa=count_function(image,symbol,subprocess.check_output([
 '/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+symbol,'-d',str(image)],text=True))
old=read(E/'r650-ssm-grid4-fixed-preparation/ISA-audit-final.json')['resources']['candidate']['ISA']
assert isa['code_sha256']==old['code_sha256'] and isa['instructions']==old['instructions']
command=next(x['argv']for x in normal['commands']if x['label']=='compile-normal-HIP')[:]
at=command.index('-o');command[at+1]=str(R/'build/ssm-b-lookahead-r692/selected-parent-preprocessed.ii')
command[command.index('-c')]='-E';command+=['--offload-device-only']
run=subprocess.run(command,capture_output=True,text=True,cwd=R)
(H/'preprocess-command.json').write_text(json.dumps(dict(argv=command,actual_exit_code=run.returncode,stderr=run.stderr),indent=2)+'\n')
assert run.returncode==0,run.stderr
raw=Path(command[at+1]).read_bytes();text=raw.decode()
anchor='void DenseF16SsmGrid4FixedKernel('
assert text.count(anchor)==1
selected=text.split(anchor,1)[1].split('extern "C"',1)[0]
assert 'constexpr bool kFullTokenTile = false;'in selected
assert 'constexpr bool kFullTokenTile = true;'not in selected
assert '!kRegisterB && !kFullTokenTile'in selected
assert re.search(r'constexpr\s+int\s+AddressMode\s*=\s*2\s*;',selected)
# The token/full branch still occurs lexically inside if-constexpr. Binding
# the selected constexpr value is necessary; mere string presence proves nothing.
assert 'asm volatile("" : "+v"(full_b0.x)'in selected
bound=dict(active_full_token_tile=False,active_Q8_buffer_mode=2,
 inactive_named_full_b_value_consumer_present_lexically=True,
 removal_of_that_inactive_asm_is_not_a_selected_SSM_optimization=True,
 preprocessed_source_sha256=hashlib.sha256(raw).hexdigest(),selected_expansion_sha256=hashlib.sha256(selected.encode()).hexdigest())
prior=E/'r677-iq2-header-reuse-model8k';plan=read(prior/'window-plan.json')
root=prior/plan['label'];review=read(root/'independent-review.json');strong=read(root/'strong-closure.json')
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
profile=review['profiles'][0];name=next(n for n in profile['prefill_counts']if 'DenseF16SsmGrid4FixedKernel<'in n)
assert profile['prefill_counts'][name]==144 and profile['actual_prefill_chunks']==4
result=dict(passed=True,CPU_only=True,GPU_used=False,source_binding=bound,
 selected_image=normal['numerical_image'],selected_symbol=symbol,ISA=isa,
 active_projection_ms_per2048_chunk=profile['prefill_durations_ns'][name]/4e6,
 original_trace_sha256=profile['sha256'],original_model_calls_per_chunk=36,
 derived_source_bytes=dict(Q8_weight_footprint=16384*2560//32*34,
  per_operator_weight_requests=16384*2560//32*34*16,
  input_footprint=2048*2560*2,input_requests=2048*2560*2*64),
 source_bytes_are_not_measured_DRAM=True,physical_bandwidth_or_occupancy_measured=False,
 new_PP_TG=False,new_GPU_request=False,normal_default_changed=False,
 next='Test distinct LDS B-fragment lookahead over the exact current parent; keep all old source/fixture negatives.',
 source_sha256={n:sha(R/n)for n in ['kernels/hip/qwen_flash/f16_projection_body.inc','kernels/hip/qwen_flash/ssm_q8_buffer.hpp','tools/qualification/ssm-grid4-fixed-probe.hip','tools/qualification/ssm-grid4-fixed-compose.py']})
(H/'intake.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,active_full_token_tile=False,source_asm_hypothesis_rejected_for_selected_path=True,
 actual_current_SSM_ms_per_chunk=result['active_projection_ms_per2048_chunk'],GPU_used=False)))
