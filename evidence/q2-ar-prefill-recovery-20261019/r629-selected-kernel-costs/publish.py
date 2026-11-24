# SPDX-License-Identifier: MIT
"""Publish the closed-profile CPU intake without creating a GPU experiment."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


c = read(H / 'costs.json')
a = read(H / 'q2-current.json')
assert c['passed'] and a['passed'] and not c['GPU_used'] and not a['GPU_used']
f = [x for x in c['families'] if x['arm'] == 'candidate']
k = [x for x in c['kernels'] if x['arm'] == 'candidate']
history = ['Q2-CODE-REUSE-R434.md', 'Q2-TILE32-R573-COMPONENT.md',
           'Q2-FIXED-SURFACE-SAME-BINARY256K-R455-DECISION.md',
           'Q2-SAME-MODULE-PREPARATION-R457.md', 'HC-DOWN-BUFFER-QUALIFIER-R626.md']
report = '''<!-- SPDX-License-Identifier: MIT -->
# R629: selected normal build, retained prefill kernel costs

**CPU analysis only. No new GPU run, kernel, default change or performance gain.**
The latest actual normal-build test remains [R628](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md).
This intake consumes its two closed, hash-verified diagnostic profiles, using
the selected R627 captured client and the pinned R606 family classifier.
All 55 reached names per arm are classified into 13 families. No time is left
unclassified. Four actual 2048-token prefill chunks form the divisor in each
profile; the single diagnostic decode step is excluded. These are instrumented
kernel sums, not new model PP/TG rates or sustained decode evidence.

## Selected prefill costs per 2048-token chunk

| Family | Kernel ms/chunk | Share | Dispatches/chunk |
|---|---:|---:|---:|
'''
for x in f:
    report += f"| {x['family']} | {x['ms_per_2048_chunk']:.6f} | {x['share_percent']:.4f}% | {x['dispatches_per_chunk']:g} |\n"
report += '''
The first three families account for ''' + f"{sum(x['share_percent'] for x in f[:3]):.4f}%" + ''' of selected profiled
prefill kernel time. This is a cost distribution, not an achievable speedup.

| Actual reached kernel | ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
'''
for x in k[:12]:
    report += f"| `{x['short_name']}` | {x['ms_per_2048_chunk']:.6f} | {x['share_percent']:.4f}% | {x['calls_per_chunk']:g} |\n"
report += '''
[All families and both arms](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/families.csv).
[All 110 kernel rows and both arms](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/kernels.csv).

## Actual current Q2 specialization

The largest individual reached kernel is the original-format routed Q2 down:
149.387660 ms/chunk, 48 calls/chunk. The unique matching function is in the
selected normal fatbin. Its complete ELF function is checked through all return
blocks: 12 user arguments, 96-byte kernarg frame, 256 threads/eight wave32,
BM128/BN48/BK2, 96 used/reserved VGPR, 38 metadata SGPR, 18,560 static LDS
bytes, 18,944 profiler-reported LDS bytes, zero scratch, 2,641 static instruction
packets and eight static barrier sites. Static sites do not count dynamic barriers.
The generic runtime surface remains selected; the private fixed-surface variant
is not silently enabled. The actual model archive caller is `kernels.hip.cpp.o`
through `lie_hip_qwen_routed`, with the shared C17 plan and HIP dispatch.

This binds a reached trace name to a unique embedded function and preserved
model archive. R628 captured the SSM target module, not the routed Q2 module;
no runtime Q2 capture is claimed here. Static/allocated resource fields do not
establish occupancy, bank conflicts, DRAM bandwidth or an instruction bottleneck.
The tensor traffic is not priced in this intake; no physical bandwidth ceiling
or traffic-based stage priority is claimed.

## Existing experiments checked before another variant

| Candidate | Existing actual test | Retained decision |
|---|---|---|
| Q2 temporal raw-code reuse, R433 | [R434 complete operator](Q2-CODE-REUSE-R434.md): uniform +0.589%, skew +0.811% latency | Private; no demonstrated benefit in those regimes |
| Q2 BN32, R571/R572 | [R573 complete operator](Q2-TILE32-R573-COMPONENT.md): complete +48.018% uniform / +18.246% skew; all 24 pairs lose | Private; do not treat the preparation as untested |
| Q2 fixed parameter surface | [R455 full 256K decision](Q2-FIXED-SURFACE-SAME-BINARY256K-R455-DECISION.md): PP +0.047544%, opposite paired signs | No coherent full-model gain established; small component benefit retained |
| Q2 same-module packaging, R457 | [CPU preparation](Q2-SAME-MODULE-PREPARATION-R457.md) | No actual GPU follow-up identified in the retained experiment index; not a measured module-residency cause |
| HC down raw-buffer, R625 | [R626 complete operator](HC-DOWN-BUFFER-QUALIFIER-R626.md): +4.505816% latency, 0/12 faster pairs | OFF; no unchanged model retry |

These results bound specific instances, not the algorithms forever. A renewed
attempt needs a distinct, current-parent mechanism and complete operator proof;
do not repeat these unchanged variants or infer a context cutoff from one pair.
The next work is the largest routed Q2 load/reconstruction/delivery path and
the existing fixed-path alternatives, before admitting another numerical variant.
No new optimization is admitted by this analysis. MTP remains paused.

## Reader checks and limitations

Every kernel count/duration and phase total reproduces the saved R628 review.
The signed kernel/gap/overlap/span identity closes exactly for both profiles.
An unknown family is rejected. Two initial CPU reader failures are preserved:
the runtime fill symbol lacks a C++ namespace; static LDS metadata differs from
the profiler allocation. The corrections affect display/resource validation,
not the source traces, family durations, GPU code, numerical oracles or timing.
Both corrected CPU commands exit 0. No failed GPU test is hidden by this correction.

[Machine-readable receipt](../../../../../development/validation/qwen-selected-kernel-costs-r629-2026-10-30.json).
[Independent CPU verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/verification.json).
The selected normal build and latest strong/release receipts remain R627/R628.
No new stage, job, lease, waiter, reservation or future grant is created.
'''
(D / 'SELECTED-PREFILL-KERNEL-COSTS-R629.md').write_text(report)
artifacts = ['reprice.py', 'audit-q2.py', 'publish.py', 'verify.py', 'costs.json', 'families.csv',
             'kernels.csv', 'q2-current.json', 'q2-current.isa.txt', 'q2-model-caller.txt',
             'r628-publication-recheck.json',
             'initial-name-decoder-failure.json', 'initial-Q2-resource-reader-failure.json']
for folder in ('CPU-thermal', 'corrected-CPU-thermal', 'Q2-audit-CPU-thermal',
               'Q2-audit-corrected-CPU-thermal'):
    artifacts += [str(p.relative_to(H)) for p in sorted((H / folder).iterdir())]
receipt = dict(schema='lie.qwen.selected-kernel-costs-intake.v1', passed=True,
    analysis_only=True, GPU_used=False, new_model_inference=False, new_kernel=False,
    source=c['source'], traces=c['traces'], selected_build=c['source']['selected_build'],
    reached_names_per_arm=55, family_count=13, all_prefill_rows_classified=True,
    unknown_family_rejected=True, diagnostic_times_are_not_PP_TG=True,
    largest_reached_kernel={key: k[0][key] for key in ('short_name', 'ms_per_2048_chunk', 'share_percent', 'calls_per_chunk')},
    actual_Q2_function_audit='evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/q2-current.json',
    runtime_Q2_module_capture=False, physical_bandwidth_measured=False,
    occupancy_measured=False, normal_default_changed=False, MTP_paused=True,
    artifacts_sha256={str((H / name).relative_to(R)): sha(H / name) for name in artifacts},
    history_sources_sha256={str((D / name).relative_to(R)): sha(D / name) for name in history},
    report=str((D / 'SELECTED-PREFILL-KERNEL-COSTS-R629.md').relative_to(R)),
    report_sha256=sha(D / 'SELECTED-PREFILL-KERNEL-COSTS-R629.md'),
    independent_verification='evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/verification.json',
    future_grant=False)
target = R / 'docs/development/validation/qwen-selected-kernel-costs-r629-2026-10-30.json'
target.write_text(json.dumps(receipt, indent=2) + '\n')
state = read(H.parent / 'CURRENT.json')
assert state['selected_build'] == receipt['selected_build']
assert state['latest_release']['label'] == 'lie-ssm-lds-layout-normal8k-20261030-r628'
assert state['active_gpu_window'] is None and state['active_runtime'] is None
state['r629'] = dict(status='CLOSED_PROFILE_CPU_ANALYSIS', GPU_used=False,
    receipt=str(target.relative_to(R)), receipt_sha256=sha(target),
    selected_normal_artifact_changed=False, new_kernel=False)
state['next_CPU_action'] = ('Investigate the current original-format routed Q2 load/reconstruction/delivery '
    'and fixed-path alternatives, using R629 costs and existing R434/R455/R573/R626 results; '
    'derive traffic and a distinct mechanism before another admitted variant. MTP paused.')
(H.parent / 'CURRENT.json').write_text(json.dumps(state, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, receipt=str(target.relative_to(R)), new_kernel=False)))
