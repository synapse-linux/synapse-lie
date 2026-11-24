# SPDX-License-Identifier: MIT
"""Current reached Q8 decode shapes and source-priced traffic; CPU evidence only."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
parent=E/'r663-current-phase-intake/intake.json'
a=read(parent);assert a['passed']and a['unclassified_ns']==0
assert read(E/'r663-current-phase-intake/verification.json')['passed']
items=[x for x in a['kernels']if x['arm']=='OFF'and x['phase']=='decode']
target=next(x for x in items if x['short_name']=='mul_mat_vec_q8_k_cooperative')
assert target['calls']==48
shapes=[]
for g in target['geometry']:
    bx,by,bz,gx,gy,gz,*resource=g['values']
    assert (bx,by,bz,gy,gz)==(64,1,1,1,1)and gx%64==0
    m=gx//64;assert m in (13312,16384)
    shapes.append(dict(M=m,K=2560,rows=1,prefill=False,calls=g['calls'],
        original_weight_bytes=m*80*34,unique_input_bytes=80*36,output_bytes=m*4,
        logical_weight_code_requests=m*2560,
        logical_weight_scale_requests=m*80*4*2,
        logical_input_code_requests=m*2560,
        logical_input_scale_requests=m*80*4*2,
        LDS_allocation_per_CTA=2560,source_LDS_write_bytes_per_CTA=2560,
        source_LDS_read_bytes_per_CTA=2560,original_F32_product_scale_pairs_per_CTA=320))
assert {x['M']:x['calls']for x in shapes}=={16384:36,13312:12}
weights=sum(x['original_weight_bytes']*x['calls']for x in shapes)
assert weights==2038824960
vocab=next(x for x in items if x['short_name']=='Q8PlanarVocabularyKernel')
assert vocab['calls']==1
vocab_bytes=248320*80*34
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
history=['Q8-K-ROW-PAIRS-COMPONENT.md','Q8-K-PARALLEL-PAIRS-COMPONENT.md',
    'Q8-COMPACT-SCALES-R438.md','Q8-SCALE-PUBLICATION-R440.md',
    'Q8-LOCAL-OWNER-R485.md','Q8-AR-WEIGHT-ADDRESS-R605.md']
sources=['kernels/hip/qwen_flash/vector.hip','kernels/hip/qwen_flash/q8_k_cooperative_body.inc',
    'src/models/qwen_vector.c','include/lie/qwen_vector.h',
    'adapters/gufo-state/qwen-q8-k-cooperative-candidate-edits.json']
out=dict(passed=True,CPU_only=True,GPU_used=False,previous_goal_turn='progress:R663-R665 GPU result and source committed827b29c8d',
    trace_intake_sha256=sha(parent),diagnostic_decode_steps=1,router_and_combine_calls_each=48,
    target=target,shapes=shapes,total_unique_logical_weight_bytes=weights,
    requested_unique_weight_GB_per_s=weights/(target['ms_per_unit']/1000)/1e9,
    vocabulary=dict(weight_bytes=vocab_bytes,ms=vocab['ms_per_unit'],
        requested_unique_weight_GB_per_s=vocab_bytes/(vocab['ms_per_unit']/1000)/1e9),
    requested_bytes_are_not_DRAM_counters=True,measured_physical_bandwidth_ceiling=False,
    bandwidth_bound_verdict='UNVERIFIED',source_sha256={s:sha(R/s)for s in sources},
    historical_counterevidence={n:sha(D/n)for n in history},
    distinct_hypothesis='Interleave the original F32 product/scale pair in an aligned float2 LDS slot; inspect actual write/read64 before any GPU qualification',
    unchanged_axes=['AoS Q8_0/Q8_1','original global reads','two-wave ownership','64threads',
        'oneCTA/output','2560LDSbytes','oneCTAbarrier','ordered ten FMA updates','native wave butterfly'],
    old_negative_variants_not_retested=True,normal_R654_unchanged=True,MTP_paused=True,future_grant=False)
(H/'intake.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,shapes=shapes,ms_per_diagnostic_step=target['ms_per_unit'],
    measured_DRAM_ceiling=False,new_GPU_work=False)))
