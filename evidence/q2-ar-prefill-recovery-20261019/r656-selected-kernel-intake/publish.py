# SPDX-License-Identifier: MIT
"""Price the real Q2 envelope and publish a current, fully covered stage table."""
from collections import Counter
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
costs=read(H/'costs.json');audit=read(H/'q2-current.json')
assert costs['passed'] and audit['passed']
selected=[x for x in costs['kernels'] if x['arm']=='candidate']
q=max(selected,key=lambda x:x['ms_per_2048_chunk'])
assert q['short_name']=='RoutedQ2HalfStorageKernel' and q['name']==audit['reached_name']
assert q['calls_per_chunk']==48
geoms=q['observed_resource_geometries']
assert all(g['values'][3]==20*256 and g['values'][4]>0 for g in geoms)
assert sum(g['calls'] for g in geoms)==192
current={k:sha(R/k) for k in audit['source_sha256']}
assert current==audit['source_sha256']
source=R/'kernels/hip/qwen_flash/routed.hpp';s=source.read_text()
assert 'kType == WeightType::kQ2_K  ? ((k + 255) / 256) * 84' in s
assert 'const std::int32_t tile = tiles[blockIdx.y];' in s
assert 'const int r_block = static_cast<int>(blockIdx.x) * kRows;' in s
price=dict(M=2560,K=640,BM=128,BN=48,BK=2,feature_tiles=20,
    logical_row_elements=640,padded_row_elements=768,Q2_superblock_elements=256,
    Q2_superblock_bytes=84,source_row_bytes=252,source_expert_bytes=645120,
    feature_panel_storage_bytes=32256,full512_expert_layer_bytes=330301440,
    activation_48row_extent_bytes=61440,
    derivation='ceil(640/256)*84 bytes/row; multiply by actual 2560 output rows, or 128 feature rows. These are source extents, not measured DRAM traffic.',
    no_new_mirror_or_packing=True,physical_traffic_measured=False)
histfile=D/'IQ2-REAL-ROUTE-ENVELOPE.json';old=read(histfile)
assert len(old['routes'])==48
stats=Counter();per_layer=[]
for route in old['routes']:
    c=route['counts'];assert len(c)==512 and sum(c)==20480 and route['performance_valid'] is False
    seq=[e|(i<<16) for e,n in enumerate(c) for i in range((((n+15)//16*16)+47)//48)]
    assert seq==route['map'][:len(seq)] and len(seq)==route['state']['down_tiles']
    st=Counter()
    for i in range(0,len(seq),4):
        group=seq[i:i+4];experts={v&65535 for v in group}
        st['descriptors']+=len(group);st['distinct_expert_per_group4']+=len(experts)
        st['groups']+=1;st['groups_one_expert']+=len(experts)==1
    stats.update(st);per_layer.append(dict(sequence=route['sequence'],**st))
reuse=dict(source=str(histfile.relative_to(R)),source_sha256=sha(histfile),
    capture_scope=old['scope'],historical_not_current_R655_routes=True,
    counts=dict(stats),per_layer=per_layer,
    repeated_expert_descriptor_opportunities=stats['descriptors']-stats['distinct_expert_per_group4'],
    repeated_opportunity_percent=100*(1-stats['distinct_expert_per_group4']/stats['descriptors']),
    measured_cache_hits_or_DRAM_saving=False,predicted_speedup=None,
    caution='A static working-set opportunity, not eliminated loads: activations for up to four descriptors are interleaved instead of one. Current route values were not captured.')
out=dict(passed=True,schema='lie.qwen.r656-current-operator-intake.v1',
    GPU_used=False,new_GPU_requests=0,selected_build='build/ssm-grid4-normal-r654',
    cost_receipt_sha256=sha(H/'costs.json'),static_audit_sha256=sha(H/'q2-current.json'),
    source_price=price,historical_group4_opportunity=reuse,
    largest_reached_kernel={k:q[k] for k in ['short_name','name','ms_per_2048_chunk','share_percent','calls_per_chunk']},
    hypothesis='Permute the same 20-feature-by-descriptor grid in groups of at most four descriptors; keep the descriptor list/order/payload and numerical body unchanged. Test whether the changed temporal operand reuse improves complete operator latency.',
    axis='L7 grouping/traversal; no reconstruction, tile width, precision or epilogue change',
    required_invariants=['bijection over every original (feature,descriptor) coordinate, including 1/2/3-descriptor last groups','arbitrary descriptor ordering and original tails remain valid','same complete output bits and input/guard preservation','same original12-argument prefix and grid/LDS; explicit uint32 descriptor count for partial groups, without implicit HSA grid arguments or spill regression','complete operator timings before model-rate claims'],
    bandwidth_ceiling_verdict='unclassified: no current physical DRAM counter or matched machine-ceiling measurement',
    no_unchanged_retry=True,prior_negative_scopes_retained=['R434 temporal raw-code retention','R573 BN32','R455 fixed parameter surface','R636 global32 transport','R626 HC raw-buffer'],
    new_kernel=False,normal_default_changed=False,MTP_paused=True,future_grant=False,goal_complete=False)
(H/'intake.json').write_text(json.dumps(out,indent=2)+'\n')
rows=['| Family | Selected ms/chunk2048 | Share | Calls/chunk |','|---|---:|---:|---:|']
for x in costs['families']:
    if x['arm']=='candidate':rows.append(f"| {x['family']} | {x['ms_per_2048_chunk']:.6f} | {x['share_percent']:.4f}% | {x['dispatches_per_chunk']:.2f} |")
tops=['| Reached kernel | ms/chunk | Share | Calls/chunk |','|---|---:|---:|---:|']
for x in selected[:12]:tops.append(f"| {x['short_name']} | {x['ms_per_2048_chunk']:.6f} | {x['share_percent']:.4f}% | {x['calls_per_chunk']:.2f} |")
text='''<!-- SPDX-License-Identifier: MIT -->
# R656: current selected-build stage attribution

CPU-only analysis of the closed R655 traces; no new GPU request or rate test.
The selected normal binary is R654, qualified by R655. All raw trace rows,
phase counts and signed interval totals reproduce the frozen saved review.
Both profiles cover four 2048-token prefill chunks; the single diagnostic
decode step is excluded. All 55 names per arm classify into 13 families,
with zero dropped duration. These instrumented sums are not PP/TG rates.

'''+ '\n'.join(rows)+'\n\n'+ '\n'.join(tops)+'''

## Next distinct original-Q2 axis

The largest reached single kernel is the original Q2 down projection, with
20 feature blocks, BN48/BK2, M2560/K640 and 48 calls per chunk. Its unique
function is rebound to the current normal model archive and statically
embedded image: 96 used/reserved VGPR, 18,560 static / 18,944 allocated LDS
bytes, zero scratch, 12 user arguments and a 96-byte kernarg frame. Complete
function ISA coverage passes. This is not a runtime Q2 module capture,
achieved occupancy or measured bandwidth claim.

The original source row stores ceil(640/256)*84 = 252 bytes, including its
quantized tail. A 128-feature source panel spans 32,256 bytes; a complete
expert spans 645,120 bytes. The 48-row F16 activation extent is 61,440 bytes.
These exact source extents price the working-set tradeoff, not DRAM traffic.

The distinct hypothesis permutes the existing feature/descriptor grid in
groups of at most four descriptors. It preserves every original coordinate,
descriptor payload, Q2 reconstruction, F32 accumulation, inverse product and
F16 storage rounding; no new mirror, packing or model conversion. It trades
the temporal reuse of one descriptor's activation rows for nearer reuse of
an expert's weight panel. Neither fewer loads nor a speedup is assumed.

The separately retained historical 48-layer route census contains 28,956
descriptors and 15,859 distinct expert occurrences within groups of four:
13,097 repeated-expert opportunities (45.230695%). This is not the current
R655 route sequence, a cache-hit rate or eliminated physical traffic.
The mapping must remain correct for arbitrary descriptor order, including
groups crossing expert boundaries and last groups of one, two or three.

Prior temporal-code, BN32, fixed-surface and global32 negatives remain valid
in their recorded scopes. This proposal changes none of those mechanisms.
Numerical/graph/module checks and complete operator timing are required
before any model comparison or normal admission. R654 stays selected; MTP
optimization remains paused, and the larger PP/ordinary-AR goals stay open.

[All families](SELECTED-KERNEL-COSTS-R656-FAMILIES.csv).
[All 110 reached kernel rows](SELECTED-KERNEL-COSTS-R656-KERNELS.csv).
[Source and audit receipt](../../../../../development/validation/qwen-selected-kernel-intake-r656-2026-10-31.json).
[Actual latest model rates](SSM-GRID4-NORMAL8K-R655.md).
'''
(D/'SELECTED-KERNEL-COSTS-R656.md').write_text(text)
for oldname,newname in [('families.csv','SELECTED-KERNEL-COSTS-R656-FAMILIES.csv'),('kernels.csv','SELECTED-KERNEL-COSTS-R656-KERNELS.csv')]:
    (D/newname).write_bytes((H/oldname).read_bytes())
(R/'docs/development/validation/qwen-selected-kernel-intake-r656-2026-10-31.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,top=q['short_name'],ms_per_chunk=q['ms_per_2048_chunk'],logical_reuse_opportunity_percent=reuse['repeated_opportunity_percent'],GPU_used=False)))
