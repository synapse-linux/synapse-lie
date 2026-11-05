# SPDX-License-Identifier: MIT
"""Render the complete closed256K result with every context and both orders."""
import json
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
x=read(H/'result.json')
p=read(H/'window-plan.json')
assert x['passed'] and x['full_context_tested'] and x['exact_CPU_replay']
assert len(x['per_context'])==128 and len(x['context_orders'])==256
pp,ar=x['aggregate']['PP'],x['aggregate']['AR']
orders=x['whole_curve_orders']
profiles=x['complete_signed_profile_ledgers']
rows='\n'.join(f"| {v['context']//1024}K | {v['PP']['control_tps']:.3f} | {v['PP']['candidate_tps']:.3f} | {v['PP']['delta_percent']:+.6f}% | {v['AR']['control_tps']:.4f} | {v['AR']['candidate_tps']:.4f} | {v['AR']['delta_percent']:+.6f}% |" for v in x['per_context'])
ledger='\n'.join(f"| {phase} | {v['interval_deltas_ns']['kernel_ns']} | {v['interval_deltas_ns']['union_ns']} | {v['interval_deltas_ns']['span_ns']} | {v['interval_deltas_ns']['gap_ns']} | {v['interval_deltas_ns']['overlap_ns']} | {v['closure_residual_ns']} |"for phase,v in profiles.items())
description={
    'POSITIVE_AR_FULL_CONTEXT_RETAIN_NORMAL_DELIVERY_PENDING':'The full-context ordinary-AR aggregate is positive in both whole-curve orders. Retain the gain without a minimum-gain floor; normal delivery remains a separate gate.',
    'NEGATIVE_AR_FULL_CONTEXT_RETAIN_POSITIVE_COMPONENT':'The full-context ordinary-AR aggregate regresses in both whole-curve orders. Keep this private path OFF; retain the earlier positive component and8K result in their measured scopes.',
    'MIXED_AR_FULL_CONTEXT_RETAIN_ALL_ORDER_EVIDENCE':'The full-context ordinary-AR orders have mixed evidence. Retain every signed sample and the earlier positive component; no normal admission follows from this result.'}[x['decision']]
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R746: original-model Q8 CU-mode through256K

{description}

Decision: `{x['decision']}`. All eight model commands, both masked preflights,
all case/final reviews, {x['artifact_hashes_verified']} hashes, exact CPU replay,
independent integer-time publication and two external retirement scans pass.
NormalR718 remains selected; MTP optimization stays paused. This is not a
task-quality, concurrency, HTTP or complete optimization-target qualification.

## Complete measured curve

Rates are physical tokens divided by summed integer phase times. The four
measured ABBA walks supply two samples per arm/context. Two full process
warmups and two one-step profiles are retained separately, never mixed into
the rate means. Every768 unprofiled frontier sample and signed AB/BA cell
remains available, with no slow sample removed or fitted context selector.

| Context | Native PP tok/s | CU PP tok/s | PP change | Native AR tok/s | CU AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
{rows}
| Aggregate | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.6f}% | {ar['control_tps']:.4f} | {ar['candidate_tps']:.4f} | {ar['delta_percent']:+.6f}% |

Whole-curve AR AB/BA: {orders['AB']['AR']['delta_percent']:+.6f}% /
{orders['BA']['AR']['delta_percent']:+.6f}%. PP AB/BA:
{orders['AB']['PP']['delta_percent']:+.6f}% / {orders['BA']['PP']['delta_percent']:+.6f}%.
PP is an unchanged-dispatch guard. This finite ABBA comparison does not prove
statistical significance or noninferiority in every future operating condition.

## Actual protocol and selection

Original Qwen Q2, same saved R744 captured-bench binary
`{p['control_binary_sha256']}` OFF/ON; only `LIE_DIAG_Q8_CU_MODE` differs.
No numerical recompilation or new precision/quantization. Shared C17 core,
`corpus-walk-core`, C1 ordinary AR/noMTP, PP2048/chunk2048/TG128 at all128
physical frontiers2K..256K, same IDs/capacity262273/Yarn2. RAM0/liveOFF/SSD0,
restoreauto and temporary snapshots retain the exact established protocol.
Each PP cell measures one new2048-token suffix at its accumulated context.
All768 complete128-ID streams match the selected reference.

The two separate256K traces prove48 ordinary-AR target calls each:36 M16384
and12 M13312, K2560, block64/one row. OFF native48/CU0;ON native0/CU48.
Neither target runs in prefill. All128 prefill chunks and all other normalized
decode counts/geometries match. Both complete native/private loaded images
match expected bytes; this does not claim a complete runtime-module census.
Bench/server/captured linkage and13 host/sanitizer/key CTests are from R744;
this window measures the captured core client, not server concurrency.

## Diagnostic attribution, not throughput

The48 profiled target intervals total {x['profile_target_control_ns']/1e6:.6f}ms
native and {x['profile_target_candidate_ns']/1e6:.6f}ms CU. Target delta
{x['profile_target_delta_ns']}ns; other decode kernel delta
{x['profile_other_decode_kernel_delta_ns']}ns. All per-kernel deltas and96
target intervals remain. Instrumented profile time is not an unprofiled rate
sample, achieved physical bandwidth or proof of a hardware cause.

| Phase | Kernel delta ns | Union delta ns | Span delta ns | Gap delta ns | Overlap delta ns | Closure residual ns |
|---|---:|---:|---:|---:|---:|---:|
{ledger}

## Verification, failures and retirement

The method exercises all128 frontiers and rejects212 corrupted scope/data/trace
records;22 fresh-state refusals and24 unchanged owned lifecycle helpers pass.
Local preparation syntax/path failures remain; a stale ledger depth label was
corrected before freezing and the full CPU method rerun. No GPU work preceded
the fresh frozen plan. The actual remote masked preflights and live admission
pass; local synthetic method records are not model-performance evidence.

A read-only progress observer initially refused a log larger than its32MiB
cap; a bounded4MiB tail recovered progress without a workload restart. The
first local retention inventory included its parent's still-changing thermal
logs. Independent verification caught those two mismatches after exit;the
corrected snapshot excludes mutable parent logs. Original attempts/failures
remain. No model result,frozen reviewer or numerical source was changed.

Elapsed driver {x['driver_elapsed_s']:.3f}s, sampled CPU/GPU peaks
{x['CPU_peak_C']:.3f}/{x['GPU_peak_C']:.3f}C, remote CPU bound100C.
Strong closure and release pass. Two external scans verify owned PID/start/
groups absent,KFDempty,unchanged boot/modelstat and exact registry/receipt links.
Owner-waived leases=[]/ports=[]; no waived-lock or port-scan claim. No owned
job,waiter,reservation orfuture grant remains. No model payload hash/conversion,
remote build/install/tuning,foreign cleanup,deployment ormerge.

{x['next']}

Plan `{x['plan_sha256']}`.
Strong `{x['strong_sha256']}`.
Release `{x['release_sha256']}` at `{x['released_at']}`.

[All768 samples](Q8-CU-MODE-MODEL256K-R746-SAMPLES.CSV).
[All256 context/order cells](Q8-CU-MODE-MODEL256K-R746-ORDERS.CSV).
[Every target interval](Q8-CU-MODE-MODEL256K-R746-PROFILE-CALLS.CSV).
[Every signed kernel](Q8-CU-MODE-MODEL256K-R746-PROFILE-KERNELS.CSV).
[Earlier8K model result](Q8-CU-MODE-MODEL8K-R745.md).
[Prior operator result](Q8-CU-MODE-COMPONENT-R743.md).
'''
(D/'Q8-CU-MODE-MODEL256K-R746.md').write_text(text)
