# SPDX-License-Identifier: MIT
"""Expose current diagnostic costs without a throughput or admission decision."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
x = json.loads((H / 'long-profile-costs.json').read_bytes())
assert x['passed'] and not x['GPU_used'] and x['new_model_requests'] == 0
assert len(x['profiles']) == 2
control, candidate = x['profiles']
assert control['arm'] == 'control' and candidate['arm'] == 'candidate'
for p in x['profiles']:
    assert p['reached_names'] == 57 and p['unclassified_ns'] == 0
    assert sum(z['total_ns'] for z in p['kernels']) == p['all_signed_interval_totals']['kernel_ns']
    assert abs(sum(z['share_percent'] for z in p['families']) - 100) < 1e-10
lines = ['<!-- SPDX-License-Identifier: MIT -->', '# R647 current full-profile cost intake', '',
    'This is attribution of the two completed original-model 256K diagnostic',
    'profiles. Means span all128prefill chunks, not an isolated256K frontier.',
    'Unprofiled warmups/ABBA and final closure remain a separate acceptance gate.',
    'No new model request, GPU work, numerical object or default change.', '',
    '| Family | Native ms/chunk2048 | Native share | Panel ms/chunk2048 |',
    '|---|---:|---:|---:|']
other = {z['family']: z for z in candidate['families']}
for row in control['families']:
    lines.append(f"| {row['family']} | {row['ms_per_2048_chunk']:.6f} | {row['share_percent']:.6f}% | {other[row['family']]['ms_per_2048_chunk']:.6f} |")
lines += ['', '## Largest reached native kernels', '',
    '| Kernel | ms/chunk2048 | Share | Calls/chunk |', '|---|---:|---:|---:|']
for row in control['kernels'][:12]:
    lines.append(f"| {row['kernel']} | {row['ms_per_2048_chunk']:.6f} | {row['share_percent']:.6f}% | {row['calls_per_chunk']:.6f} |")
input_data = json.loads((H / 'long-profile-costs-input.json').read_bytes())
native = input_data['profiles'][0]
target_ns = sum(native['target_durations_ns'].values())
total_ns = native['prefill']['kernel_ns']
target_share = target_ns / total_ns * 100
routed = next(z for z in control['families'] if z['family'] == 'routed experts and preparation')
lines += ['', '## Scope of this experiment and next selection', '',
    f"The HC panel experiment changes {target_share:.6f}% of the native prefill kernel sum,",
    f"not the entire HC family or the {100-routed['share_percent']:.6f}% outside routed work.",
    'The latter is a time share, not a byte/weight count or a bandwidth estimate.',
    'A small HC-up win can be retained, but this axis alone leaves the larger',
    'attention/indexer, dense projection and routed-expert costs untouched.',
    'The largest individual reached entries are late attention, SSM dense',
    'projection and routed Q2/IQ2 work; the next variant needs actual tensor',
    'prices, selected ISA/caller evidence and its own numerics/phase envelope.',
    'This cost table alone admits no new variant and supplies no hardware ceiling.', '',
    'Both traces classify all57reached names with zero unclassified nanoseconds.',
    'Two HC private names are normalized to their exact native operator roles;',
    'the selected SSM LDS-colour name is normalized through the pinned existing',
    'family reader. Kernel/union/overlap/gap totals close each device span.',
    'The candidate profile also slows unrelated families; no causal hardware',
    'or model-throughput explanation is inferred from this single ordered pair.', '',
    ('Final strong-inventory crosscheck is pending; the input hashes match the',
     'already completed case-review observations.') if x['full_scope_verification_pending'] else
    ('Both collected profile proofs are crosschecked against the completed case',
     'input hashes; final workload/closure evidence is retained separately.')]
# Flatten the final two-line evidence-level paragraph without changing data.
lines = [s for row in lines for s in (row if isinstance(row, tuple) else (row,))]
lines += ['', '[Frozen scope](HC-UP-PANEL-MODEL256K-R647-PLAN.md).',
    '[Diagnostic comparison](HC-UP-PANEL-MODEL256K-R647-DIAGNOSTIC.md).', '']
report = D / 'HC-UP-PANEL-MODEL256K-R647-STAGES.md'
report.write_text('\n'.join(lines))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
record = dict(passed=True, CPU_only=True, no_new_GPU_work=True,
    report=str(report.relative_to(R)), report_sha256=sha(report),
    source_sha256=sha(Path(__file__)), input_sha256=sha(H / 'long-profile-costs.json'),
    reached_names=57, unclassified_ns=0, HC_panel_target_share_percent=target_share,
    full_scope_verification_pending=x['full_scope_verification_pending'],
    unprofiled_throughput_assessed=False, bandwidth_ceiling_claimed=False,
    variant_admitted=False, normal_default_changed=False)
(H / 'stage-intake-publication.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
