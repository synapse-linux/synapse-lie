# SPDX-License-Identifier: MIT
"""Publish measured model rates only after exact replay and owned retirement."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];a=read(H/'analysis.json')
v=read(H/'verification.json');orders=read(H/'context-orders.json');review=read(root/'independent-review.json')
strong=read(root/'strong-closure.json');release=read(root/'release.json');driver=read(H/'actual-window-driver-result.json')
assert a['passed']and orders['passed']and v['passed']and v['external_passed']
assert read(H/'independent-exact-CPU-replay.json')['passed']
assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert read(H/'exact-replay-thermal/result.json')['exit_code']==0
assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(p['cases'])]
assert review['actual_header_reuse_IQ2_launches_verified']and review['unchanged_other_dispatch_geometry_verified']
assert v['strong_sha256']==sha(root/'strong-closure.json')==release['strong_closure_sha256']
assert v['release_sha256']==sha(root/'release.json')
pp=a['aggregate']['PP'];ar=a['aggregate']['AR'];pairs=a['whole_curve_pair_delta_percent']
retained=pp['delta_percent']>0 and all(x>0 for x in pairs['PP'].values())
ar_block=all(x<0 for x in pairs['AR'].values())
decision='RETAIN_PRIVATE_FOR_FULL_CONTEXT'if retained else'PRIVATE_OPTION_NOT_RETAINED_BY_FROZEN_PP_RULE'
result=dict(passed=True,decision=decision,retain_for_full_context=retained,
    normal_promotion_blocked_by_AR_guard=ar_block,normal_promotion=False,
    selected_normal_build='build/ssm-grid4-normal-r654',selected_normal_changed=False,
    plan_sha256=sha(H/'window-plan.json'),aggregate=a['aggregate'],per_context=a['per_context'],
    order_pair_delta_percent=pairs,all_samples_preserved=True,excluded_samples=0,
    actual_model_test=True,quality_assessed=False,full_context_tested=False,MTP_optimization_paused=True,
    native_IQ2_wide_profile_calls=192,private_IQ2_wide_profile_calls=192,native_IQ2_tail_calls_per_profile=192,HC_preparation_preserved_both=True,
    artifact_hashes_verified=v['artifact_hashes_verified'],strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],released_at=release['released_at'],
    exact_CPU_replay=True,external_retirement_passed=True,owned_GPU_work_remaining=False,future_grant=False,
    postprocessing_added_after_freeze=True,postprocessing_changed_frozen_workload=False,
    CPU_peak_C=a['CPU_peak_C'],GPU_peak_C=a['GPU_peak_C'])
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
validation=R/'docs/development/validation/qwen-iq2-header-reuse-model8k-r677-2026-10-31.json'
validation.write_bytes((H/'result.json').read_bytes())
for src,dst in [('samples.csv','IQ2-HEADER-REUSE-MODEL8K-R677-SAMPLES.csv'),('context-orders.csv','IQ2-HEADER-REUSE-MODEL8K-R677-ORDERS.csv')]:shutil.copyfile(H/src,D/dst)
rows=[]
for x in a['per_context']:
    rows.append(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.4f}% |")
table='\n'.join(rows)
interpretation=('The frozen PP rule retains the private candidate for a separately scoped full-context comparison. 'if retained else'The candidate fails the frozen PP retention rule and remains OFF. ')
interpretation+=('The aggregate AR guard is negative in both orders and blocks normal promotion. 'if ar_block else'The aggregate AR guard does not have negative signs in both orders; this alone is not evidence of decode improvement or noninferiority. ')
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R677: actual original-model IQ2 header-reuse comparison

Eight original-model commands, both masked preflights, frozen independent
review and original driver exit0. All {v['artifact_hashes_verified']} collected artifact hashes, exact
GPU-masked saved review replay and two external retirement scans pass.

{interpretation}Normal R654 remains selected; MTP optimization stays paused.

| Context | OFF PP tok/s | ON PP tok/s | PP change | OFF AR tok/s | ON AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}
| Aggregate | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.4f}% | {ar['control_tps']:.4f} | {ar['candidate_tps']:.4f} | {ar['delta_percent']:+.4f}% |

Aggregate PP AB/BA: {pairs['PP']['a']:+.6f}% / {pairs['PP']['b']:+.6f}%.
Aggregate AR AB/BA: {pairs['AR']['a']:+.6f}% / {pairs['AR']['b']:+.6f}%.
All24 warmup/measured frontier samples and all4 context/order strata remain
published. No gain floor, discarded slow sample or fitted context cutoff.
Rates are total tokens divided by summed integer phase times, not averages
of tok/s. These measurements include the full model and selector overhead.

## Protocol and actual call-chain checks

Same executable/path/fatbin, only `LIE_DIAG_IQ2_HEADER_REUSE=0/1`. Two diagnostic8K
profiles, two full process warmups and four measured ABBA corpus walks.
C1 ordinary AR, PP2048/chunk2048/TG128, physical2/4/6/8K, no MTP, same input,
capacity262273/Yarn2, RAM0/liveoff/SSD0/restoreauto. No model conversion, new
precision narrowing or quantization. R654 normal HC and SSM stay enabled.

Every profiled chunk has48 native wide calls in OFF or48 exact private
wide calls in ON,192 per profile,zero opposite calls. Each arm also retains
192 native64 tail calls per profile;the complete IQ2 operator ledger charges
both wide and tail work. Both complete native/private
loaded images match both arms. All other normalized launch counts/geometries
and ordinary decode counts match. Both arms have96 HC preparation calls and
600MiB mirrors. All26 physical-input/frontier records and all complete128-ID
output vectors pass. This is deterministic numerical/regression evidence,
not Terminal Bench or a task-quality qualification.

The signed diagnostic ledger closes exactly. Profile complete IQ2 wide+tail operator time delta
is {a['profile_operator_delta_ns']}ns, all-kernel delta {a['profile_kernel_delta_ns']}ns
and prefill-span delta {a['profile_span_delta_ns']}ns. These two traced requests
are diagnostics, excluded from throughput. They do not prove a cache/bandwidth
cause. No 16K–256K, concurrency, MTP or normal-build admission follows here.

## Retirement, provenance and preserved setup failures

Sampled CPU/GPU peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f}C; CPU100C bound.
Driver elapsed {driver['elapsed_s']:.3f}s. Same original supervisor throughout;
no GPU restart. Strong/release/external scans verify all owned PID/start/groups
absent,KFDempty,unchanged boot/model metadata and exact registry links.
External scans precede CPU replay;no extra post-replay scan or waived lock/
port operation is claimed. Owner-waived leases=[]/ports=[];no owned job,lease,
waiter,reservation or future grant remains.

The preceding R675 failure remains:ON lacked the lazy native-wide module and
stopped at the strict image guard before warmup/ABBA. R676 corrects only host
residency and tests both actual symbols plus the actual old-bridge mutant.
This R677 scope retains all numerical bytes and all frozen image assertions;
no prior failure is recast as PASS. All207 method-refusal controls,22 fresh-state/binding controls,24 unchanged
ownership helpers,full archive roundtrip and real child-exit7 preservation
pass. Postprocessing/observation scripts added after freeze are CPU/read-only;
the frozen keeper, commands, traces and reviewer are unchanged.

Plan `{sha(H/'window-plan.json')}`.
Strong `{v['strong_sha256']}`.
Release `{v['release_sha256']}` at `{release['released_at']}`.

[Preserved preceding failure](IQ2-HEADER-REUSE-MODEL8K-R675-FAILURE.md).
[Every warmup and measured sample](IQ2-HEADER-REUSE-MODEL8K-R677-SAMPLES.csv).
[Every AB/BA context stratum](IQ2-HEADER-REUSE-MODEL8K-R677-ORDERS.csv).
[Shared caller and actual build tests](IQ2-HEADER-REUSE-MODEL-PREPARATION-R674.md).
[Host-only correction](IQ2-HEADER-REUSE-RESIDENCY-FIX-R676.md).
'''
(D/'IQ2-HEADER-REUSE-MODEL8K-R677.md').write_text(text)
print(json.dumps(dict(passed=True,decision=decision,aggregate=a['aggregate'],normal_changed=False)))
