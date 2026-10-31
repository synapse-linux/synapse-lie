# SPDX-License-Identifier: MIT
"""Price current selected HC down source requests, not physical bandwidth."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent;E=H.parent;R=H.parents[2]
j=json.loads((H/'intake.json').read_text());audit=json.loads((E/'r679-hc-down-packed-preparation/ISA-audit.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[x for x in j['kernels']if x['arm']=='OFF'and x['short_name']=='HcDownFixedSurfaceKernel']
assert len(rows)==1 and rows[0]['phase']=='prefill' and audit['normal_R654_function_and_full_metadata_exact']
pp=rows[0];assert pp['calls_per_unit']==96
W=320*10240*2;X=2048*10240*2
p=dict(passed=True,GPU_used=False,new_model_requests=0,CPU_only=True,
 source_intake_sha256=sha(H/'intake.json'),source_current_module=audit['normal_module'],
 current_function=audit['resources']['native']['symbol'],current_function_code_sha256=audit['resources']['native']['ISA']['code_sha256'],
 source_shape=dict(weights=[320,10240],input=[2048,10240],original_dtype='F16',output_F32_and_RN_half=[2048,320],streams=4,scale=0.25),
 full_prefill_operator=dict(calls_per_chunk=96,ms_per_chunk=pp['ms_per_unit'],share_percent=pp['share_percent'],ms_per_operator=pp['ms_per_unit']/96),
 unique_weight_bytes=W,unique_input_bytes=X,current_grid=[5,64],current_source_weight_requests=W*64,
 current_source_input_requests=X*5,current_source_operand_bytes=W*64+X*5,
 proposed_grid=[5,32],proposed_source_weight_requests=W*32,proposed_source_input_requests=X*5,
 proposed_source_operand_bytes=W*32+X*5,physical_DRAM_transactions_measured=False,
 bandwidth_ceiling_measured=False,source_request_reduction_percent=100/3,
 unchanged_K_stages=40,unchanged_barriers_per_CTA=81,arithmetic_operations_unchanged=True,
 historical_rejected=dict(r405='64x64/BK128;49%slower;do not repeat',r497='160x64/BK128;negative;preserve'),
 distinct_candidate='Packed LDS keepsBK256,unlike both historical wider-output instances;generalities-matchedpacked32control separates current token reuse.',
 unsupported_claims=['No measured occupancy','No physical DRAM throughput verdict','No conversion of diagnostic ms to model tok/s'],
 next_action='Actual R680 complete original-format GPU arrays,FP64,graph/module gates and operator comparisons before model integration.',
 other_stage_byte_pricing_complete=False)
assert p['current_source_operand_bytes']==629145600 and p['proposed_source_operand_bytes']==419430400
(H/'hc-down-byte-price.json').write_text(json.dumps(p,indent=2)+'\n')
print(json.dumps({k:p[k]for k in ('passed','GPU_used','current_source_operand_bytes','proposed_source_operand_bytes','source_request_reduction_percent')}))
