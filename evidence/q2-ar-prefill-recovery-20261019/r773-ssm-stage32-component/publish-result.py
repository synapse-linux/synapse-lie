# SPDX-License-Identifier: MIT
"""Publish executed SSM GPU gates and all timing samples; never infer model t/s."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');v=read(H/'verification.json');x=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json');run=H/p['label']
review=read(run/'independent-review.json');q=review['case_results']['numerical'];t=q['timing'];release=read(run/'release.json');strong=read(run/'strong-closure.json')
assert v['passed']and v['external_passed']and x['passed']and replay['passed']and review['passed']
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert v['artifact_hashes_verified']==len(strong['artifact_hashes'])==31
assert all(sha(run/n)==want for n,want in strong['artifact_hashes'].items()if Path(n).name!='arrays.bin.gz')
assert sha(run/'release.json')==v['release_sha256']==x['release_sha256']
assert sha(run/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert len(x['scans'])==2 and all(not r['kfd']and not r['owned_pids']and not any(r['groups'].values())for r in x['scans'])
assert q['exact_bits']and q['full_array_pairs']==22 and q['fp64_witness_pairs']==44 and q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
orders={}
for first in (0,1):
 rows=[r for r in t['pairs']if not r['warmup']and r['first']==first]
 assert len(rows)==3
 a=sum(r['native_ms']for r in rows);b=sum(r['candidate_ms']for r in rows)
 orders[str(first)]=dict(native_ms_per_call=a/9,candidate_ms_per_call=b/9,latency_delta_pct=(b/a-1)*100)
assert t['latency_delta_pct']>0 and t['improving_pairs']==0 and all(r['latency_delta_pct']>0 for r in orders.values())
result=dict(passed=True,scope='Complete synthetic SSM projection and fused convolution plus boundary launch; not original-model PP/TG',
 GPU_numerical_qualified=True,model_inference=False,quality_assessed=False,operator_performance_assessed=True,
 full_array_pairs=22,private_full_array_pairs=10,native_tail_controls=6,FP64_witness_pairs=44,changed_graph_replays=3,
 timing=t,order_strata=orders,decision='private_OFF',normal_default_changed=False,selected_normal_build='R757',
 unchanged_negative_model_retry=False,plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 artifact_hashes_verified=31,exact_saved_CPU_replay=True,two_external_retirement_scans_passed=True,
 owned_GPU_work_remaining=False,raw_arrays_retained_remote=True,future_grant=False)
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
with (D/'SSM-STAGE32-COMPONENT-R773.csv').open('w',newline='')as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['round','warmup','first','calls_per_arm','native_ms_total','candidate_ms_total','native_ms_per_call','candidate_ms_per_call','latency_delta_pct'])
 for r in t['pairs']:w.writerow([r['timing_round'],str(r['warmup']).lower(),'native'if r['first']==0 else'candidate',r['calls'],r['native_ms'],r['candidate_ms'],r['native_ms']/r['calls'],r['candidate_ms']/r['calls'],(r['candidate_ms']/r['native_ms']-1)*100])
a=t['native_ms_per_call'];b=t['candidate_ms_per_call'];delta=t['latency_delta_pct']
text=f'''<!-- SPDX-License-Identifier: MIT -->
# SSM native output tile, K32 stage: actual GPU comparison R773

The candidate is numerically correct and slower. Complete operator latency is
**{a:.9f} to {b:.9f} ms/call (+{delta:.6f}%)**. All six measured pairs and both
order strata lose. Keep the private candidate OFF. No unchanged model benchmark
or normal default change follows. R757 remains selected; MTP optimization stays
paused. This report supplies operator milliseconds, not model tok/s.

## Hypothesis and unchanged contracts

R759's current selected-candidate trace attributes 156.545871 ms per 2048-token
chunk to 36 SSM projection/convolution calls (10.260% of traced prefill).
This is prior instrumented attribution, not this fixture's speed measurement.
The single axis is two original Q8 K32 blocks per LDS panel versus one. Keep the
native BM256/BN128/8x1-wave/256-thread output tile, fixed4 grid, original Q8_0
weights and scales, original F16 input/reconstruction, ordered 160 K16 F32
updates, convolution/history/boundary and full 160-byte/12-argument ABI.

Source accounting keeps logical global operand requests at 713,031,680 weight
bytes and 671,088,640 input bytes per operator. These are reuse-counted requests,
not measured physical DRAM traffic. No bandwidth ceiling is inferred. Panel
stages change 40 to 80; source block barriers change 80 to 160. The proposed
benefit was a smaller panel/resource footprint. The doubled barriers and actual
register increase are costs, not an established hardware cause for the loss.

| Actual static property | Native | K32 stage |
|---|---:|---:|
| Used VGPR / SGPR | 211 / 23 | 255 / 22 |
| LDS bytes | 49152 | 36864 |
| Scratch / spilled VGPR | 0 / 0 | 0 / 0 |
| Full function instruction packets | 3551 | 3485 |
| WMMA packets in repeated matrix loop | 64 | 32 |
| Additional peeled-final-panel WMMA packets | 0 | 32 |
| Full-function static barrier packets | 2 | 4 |

The pinned compiler peels the final BK1 panel. R771's frozen audit expected 32
WMMA packets in the *whole function* and failed after successful HIP compilation
and 6/6 actual CTests. That failure remains failed, with 201 verified artifacts
and verified external retirement. The corrected audit separately checks the
byte-complete ELF function, its sole matrix-stage backedge, repeated-loop and
peeled-final-panel packets, exit compare and panel advance. Four CPU audit tests,
including parser controls, reject altered counts, coverage, loop targets and control fields;
no numerical tolerance was weakened. R772's candidate function hash is exactly
the original R771 function hash: `3bbd052775be9d76c47ee924efa254412bbe660305feb29d1b3b0824984a310b`.

## Tests actually executed

- R770: actual C17/C++20 host entry and exhaustive 1,310,720 original-Q8-block
  coordinates, ordered K16 updates, binding/neighbor refusals; normal and
  ASan/UBSan/LSan programs pass. CPU composition/metadata/reader controls pass.
  Earlier local composition/checker failures remain retained.
- R772: one HIP numerical translation unit, all **8/8 CTests**, full native and
  private projection/boundary metadata, byte-complete ISA, unchanged native
  archive/function, full ABI and exact linked pair images pass. 274 collected
  hashes and external retirement pass. No GPU inference under this build scope.
- R773: actual GPU workload and frozen independent review exit0. **22 full array
  pairs**, 44 FP64 witnesses, guards/history/boundary/tails, 22 numerical reader
  negatives, three changed-input graphs and 48 timed full-array checks pass.
  Only five 2048-row cases use the private candidate (10 array pairs); six
  neighboring row-count cases are native controls, not candidate qualification.
  Both actual loaded HSA modules match the frozen expected images.
- All **31/31** artifact hashes, exact saved-array CPU replay and two external
  retirement scans pass. Raw compressed full arrays stay remote, outside Git.

## Every timing pair

Events include both projection/convolution and boundary launches. Each arm has
three complete calls. Two warmups are retained and excluded from the result;
then six measured pairs alternate first arm. All rounds are in the
[CSV](SSM-STAGE32-COMPONENT-R773.csv).

| Round | Warmup | First | Native ms/call | Candidate ms/call | Latency change |
|---:|:---:|---|---:|---:|---:|
'''
for r in t['pairs']:
 text+=f"| {r['timing_round']} | {'yes'if r['warmup']else'no'} | {'native'if r['first']==0 else'candidate'} | {r['native_ms']/3:.6f} | {r['candidate_ms']/3:.6f} | {(r['candidate_ms']/r['native_ms']-1)*100:+.4f}% |\n"
text+=f'''
Native-first stratum: {orders['0']['latency_delta_pct']:+.6f}%. Candidate-first:
{orders['1']['latency_delta_pct']:+.6f}%. No slower sample is dropped. Static
resource counts do not establish occupancy, stalls or physical bandwidth.

## Provenance and closure

The private source composer derives the retained numerical body from LIE's
`DenseF16SsmGrid4FixedKernel` and its qualified SSM isolation, with Gufo MIT
ancestry pinned at `f783fedb9bea2ec7de941f6da4e02f4a4596b29e`.
The existing Gufo license/notices remain in `third_party/gufo-LICENSE` and
`third_party/gufo-THIRD_PARTY_NOTICES.md`. First-party helpers/tests are MIT.
Production algorithm, model storage, caller and defaults are unchanged.

Frozen plan `{sha(H/'window-plan.json')}`. Strong closure
`{v['strong_sha256']}`. Release `{v['release_sha256']}` at
`{release['released_at']}`. Owned PID/start/groups are absent in two external
scans; KFD is empty, boot/model metadata and registry/receipt links match.
Owner-waived leases/ports stay empty; no waived operation is claimed. External
scans precede saved CPU replay; no later live scan is implied. No owned GPU job,
installation, tuning, foreign cleanup, deployment or future grant remains.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r770-ssm-stage32-preparation`,
`r771-ssm-stage32-build`, `r772-ssm-stage32-build-r2`, and
`r773-ssm-stage32-component`.
'''
(D/'SSM-STAGE32-COMPONENT-R773.md').write_text(text)
print(json.dumps(dict(passed=True,latency_delta_pct=delta,artifact_hashes=31,decision='private_OFF',model_tps_measured=False)))
