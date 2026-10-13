# SPDX-License-Identifier: MIT
"""One-read operand footprint, not a DRAM counter or measured bandwidth."""
import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
src=p.parent/'qwen38-ds4-corrected-profile2048-20261013-r1/analysis.json'
a=json.loads(src.read_text());phase=a['phases']['steady_decode'];items=phase['kernels'];intervals=phase['intervals']
q8=lambda n,k:n*(k//32)*34
rows=[]
def add(label,match,grid,per_call,notes):
 matches=[x for x in items if match in x['name'] and x['grid']==grid]
 assert len(matches)==1,(label,matches)
 x=matches[0];assert x['calls']%intervals==0
 calls=x['calls']//intervals;total=per_call*calls
 rows.append(dict(section=label,calls_per_token=calls,one_read_weight_bytes_per_token=total,kernel_ms_per_token=x['ms'],payload_GB_per_s=total/x['ms']/1e6,notes=notes))
add('Q8 joined GDN input','lie_qwen4exp_q8_decode::kernel',[256,1,1],q8(16384,2560),'Full original codes plus native F16 scales; joined shape from resolved profile.')
add('Q8 joined attention input','lie_qwen4exp_q8_decode::kernel',[218,1,1],q8(13952,2560),'Full codes and scale footprint, excluding activation traffic.')
add('Q8 vocabulary head','lie_qwen4exp_q8_decode::kernel',[3880,1,1],q8(248320,2560),'One full vocabulary weight scan.')
add('Q8 GDN output','lie_ds4_spark::matvec_q8<(unsigned int)1, (bool)0, (bool)0, (bool)0>',[640,1,1],q8(2560,6144),'Selected raw DS4 path.')
add('F16 HC up/mix','lie_ds4_spark::hc_mix',[640,1,1],10240*320*2,'Native F16 weights; excludes normalized residual and activation reads.')
add('F16 HC down','lie_ds4_spark::native_f16_split',[320,1,1],320*10240*2,'Native F16 weights; excludes normed activation reads.')
add('IQ2 routed plus shared gate/up','moe_mv<(bool)1, (bool)1',[160,11,1],10*2*640*(2560//256)*66+2*q8(640,2560),'10 routed experts plus one shared slot (src/cuda_qwen4exp_moe.c); SP02 is byte-preserving. Excludes codebook and activation reads.')
add('Q2 routed plus shared down','moe_mv<(bool)0, (bool)0',[640,11,1],10*2560*(768//256)*84+q8(2560,640),'Conservative complete physical K768 blocks for routed K640: padded bytes need not all be fetched. Excludes input and output traffic.')
r=dict(scope='Analytical one-read weight footprint divided by instrumented kernel time. Not actual DRAM traffic, hardware counters, a peak-bandwidth limit or a new performance test.',source_profile_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),source_binary=a['binary_sha256'],trace_sha256=a['trace_sha256'],sections=rows)
(p/'weight-footprint.json').write_text(json.dumps(r,indent=2)+'\n')
for x in rows:print(f"{x['section']}: {x['one_read_weight_bytes_per_token']/1e9:.3f} GB/token, {x['kernel_ms_per_token']:.3f} ms/token, payload proxy {x['payload_GB_per_s']:.1f} GB/s")
