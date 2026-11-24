# SPDX-License-Identifier: MIT
"""Record the frozen comparison without claiming launch or performance."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def main():
    plan = load(H / 'window-plan.json')
    digest = sha(H / 'window-plan.json')
    assert digest == (H / 'window-plan.sha256').read_text().strip()
    assert plan['method_only_draft'] is False and plan['predecessor_R419_closed_verified']
    assert not (H / (plan['label'] + '-launch.json')).exists()
    method = load(H / 'method-fixture.json')
    profile = load(H / 'profile-method-checks.json')
    for name, want in plan['scope_source_sha256'].items():
        assert sha(R / name) == want, name
    assert method['passed'] and profile['passed']
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = directory / 'INDEXER-QUERY-REUSE4-MODEL256K-PLAN.md'
    report.write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# Four-query shared indexer model comparison — R421 frozen plan

Selected R406 remains the normal reference. This experiment compares its
automatic two-query path with the R420 shared four-query candidate. Both
arms use native HC, the same original Qwen Q2 file, the same early/native-late
IQ2 policy and the same phase/context selector. No diagnostic indexer or HC
override is allowed. The separate R419 component qualification passes exact
score/mask arrays and supports this comparison; its speedups are not model
PP/TG results.

Plan SHA256: `{digest}`. Source checkpoint: `{plan['source_commit']}`.

The fixed method is C1 AR, no MTP, physical PP2048/chunk2048/TG128, every
2048-token frontier through262144, capacity262273 and YaRN2. Persistent RAM,
live-session and SSD prefix reuse are off. The existing temporary checkpoint
capture/restore protocol remains unchanged: transfer cost is outside suffix
PP/TG and retained in total time and separate counters. Two fresh full-walk
process warmups precede four measured ABBA walks. Six separate TG1 profiles
pair the arms at8K,16K and256K. This is774 frontiers, including512 measured
frontiers and768 complete128-token output vectors. Every raw prefix and
complete output vector must match the retained and fresh selected control.

The loaded scoring image is matched to the actual selected binary in each
arm. At eligible chunks, the control launches two-query grids and the
candidate launches four-query grids; both retain the native mark kernel.
Below8K, native score/mark remains. All unrelated kernel counts and launch
geometries must agree. Complete signed score+mark/other-kernel/overlap/gap/
span ledgers are required; profiled durations do not replace throughput.

CPU method checks pass{len(method['negative_controls'])} rejecting record/scope/archive
controls and{profile['rejecting_controls']} rejecting trace controls. Six hash-bound historical
selected-two-query model profiles validate the baseline oracle at all three
depths, including exact repeat geometry. CPU-only four-query fixtures test
the new oracle; they do not prove an actual four-query model launch.
Both actual GPU-masked executable preflights and the14-file stage roundtrip
pass. Protected owner and stage functions retain the qualified implementation.

The completed R419 predecessor, exact registry receipts, boot, original
model metadata/extents, empty KFD, installed profiler/libraries, memory,
storage inventory and CPU sensors are checked before freeze and repeated
before stage. Limits are13000s whole,1500s per full walk,300s per8K/16K
profile and900s per256K profile, CPU100 C. First failure stops the sequence;
owned groups, frozen independent review, hashes, strong closure, release
and independent external scans remain required. Original FD/peer waivers
apply: leases=[], owner-waived-five-fds; no waived-lock ownership claim.

Publish every128-depth cell, both paired signs, slow samples and warmups.
No minimum-gain veto, fitted context cutoff or automatic default promotion.
No new precision reduction, remote build/install/tuning, model hash/copy/
mutation, deployment, MTP resumption or future grant. Model launch, full
output qualification and matched PP/TG remain pending at plan publication.

[Prepared shared source and linkage](INDEXER-QUERY-REUSE4-MODEL-PREPARATION.md).
[Plan validation](../../../../../development/validation/qwen-indexer-query-reuse4-model256k-plan-2026-10-26.json).
''')
    receipt = R / 'docs/development/validation/qwen-indexer-query-reuse4-model256k-plan-2026-10-26.json'
    save(receipt, dict(schema='synapse-lie.qwen-indexer-query-reuse4-model256k-plan.v1',
        passed=True, label=plan['label'], plan=str((H / 'window-plan.json').relative_to(R)),
        plan_sha256=digest, source_commit=plan['source_commit'], GPU_admitted=False,
        model_launch_verified=False, model_performance_assessed=False,
        selected_reference='build/q2-indexer-carry-normal-r406',
        candidate='build/q2-indexer-query-reuse4-model-r420',
        CPU_rejecting_controls=len(method['negative_controls']),
        trace_rejecting_controls=profile['rejecting_controls'],
        actual_historical_two_query_profiles=6, unchanged_other_geometry_oracle=True,
        method_fixture_sha256=sha(H / 'method-fixture.json'),
        profile_method_sha256=sha(H / 'profile-method-checks.json'),
        report=str(report.relative_to(R)), report_sha256=sha(report),
        pending=['fresh runtime admission', 'actual model launch and full output qualification',
                 'matched unprofiled PP/TG', 'independent review/replay/closure', 'delivery decision'],
        leases=[], lease_policy='owner-waived-five-fds', additional_quantization=False,
        F32_narrowed=False, MTP_optimization_paused=True, future_grant=False))
    current_path = H.parent / 'CURRENT.json'
    current = load(current_path)
    current.update(latest_completed_block='R421 full256K two/four-query comparison method frozen; CPU rejecting checks pass. GPU admission/model PP/TG remain pending.',
        next='Admit only the frozen R421 comparison after fresh live gates. Selected R406 remains; no MTP or precision change.',
        continuation=str((H / 'continuation.json').relative_to(R)),
        r421=dict(state='FROZEN_GPU_PENDING', plan=str((H / 'window-plan.json').relative_to(R)),
                  plan_sha256=digest, report=str(receipt.relative_to(R))))
    save(current_path, current)
    save(H / 'continuation.json', dict(state='FROZEN_GPU_PENDING', label=plan['label'],
        plan_sha256=digest, GPU_admitted=False, exec_session=None,
        selected_reference='build/q2-indexer-carry-normal-r406',
        next='Run drive-window.py once after source/plan/live checks, retain actual handle and admission identity. Never restart on observation timeout.',
        future_grant=False))
    print(json.dumps(dict(passed=True, plan_sha256=digest, GPU_admitted=False,
                         CPU_controls=len(method['negative_controls']), trace_controls=profile['rejecting_controls'])))


if __name__ == '__main__':
    main()
