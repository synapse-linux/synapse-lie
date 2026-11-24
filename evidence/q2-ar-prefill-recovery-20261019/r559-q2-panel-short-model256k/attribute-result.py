# SPDX-License-Identifier: MIT
"""Re-attribute collected R559 traces; never start a model or infer throughput."""
import collections
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
PRIOR = H.parent/'r417-selected-context-costs/analyze.py'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


spec = importlib.util.spec_from_file_location('retained_context_attribution', PRIOR)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
prior_classify = prior.classify


def classify(name, grid_x):
    if name.startswith('(anonymous namespace)::IndexerQueryFloatCarry4Score('):
        return 'Indexer score and mark'
    if name.startswith('(anonymous namespace)::Q2WeightPanelPackKernel('):
        return 'Q2 original-byte panel preparation'
    if '::f16_projection::(anonymous namespace)::AttentionFixedShapeKernel<' in name:
        match = re.search(r'AttentionFixedShapeKernel<([^>]+)>', name)
        assert match and [x.strip() for x in match.group(1).split(',')] == [
            '256', '128', '2', '8', '1', '1', 'false', 'false', 'true',
            'false', 'false', 'false', 'false', 'false'], 'Unqualified fixed attention alias'
        # Same declared role/flags; C17 fused admission requires Q8_F16.
        return prior_classify(name.replace('AttentionFixedShapeKernel<', 'DenseF16GEMMKernel<'), grid_x)
    return prior_classify(name, grid_x)


# Reuse the qualified parser/statistics/summarizer. Only this imported module's
# in-memory classifier is extended; its on-disk source and callers are untouched.
prior.classify = classify


def inspect_trace(path, saved):
    assert sha(path) == saved['sha256']
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    initial, chunks, decode = prior.split(rows, saved['depth'])
    prefill = [row for chunk in chunks for row in chunk]
    durations = collections.Counter()
    for row in prefill:
        durations[row['Kernel_Name']] += int(row['End_Timestamp'])-int(row['Start_Timestamp'])
    assert dict(durations) == saved['prefill_durations_ns']
    assert dict(collections.Counter(row['Kernel_Name'] for row in prefill)) == saved['prefill_counts']
    assert dict(collections.Counter(row['Kernel_Name'] for row in decode)) == saved['decode_counts']
    steps = prior.decode_steps(decode)
    assert steps == 1
    scopes = [('prefill_full', saved['depth'], prefill, saved['depth']),
              ('decode_diagnostic', saved['depth'], decode, steps)]
    if initial:
        scopes.append(('initial_GPU', 0, initial, 1))
    scopes += [('prefill_chunk', 2048*(i+1), chunk, 2048) for i, chunk in enumerate(chunks)]
    phases, families, kernels = [], [], []
    for phase, frontier, events, divisor in scopes:
        total, groups, symbols = prior.summarize(events, divisor,
            dict(case=saved['case'], candidate=saved['candidate'], phase=phase, frontier=frontier))
        if phase in ['prefill_full', 'decode_diagnostic']:
            expected = saved['prefill' if phase == 'prefill_full' else 'decode']
            assert all(total[key] == expected[key] for key in prior.TOTAL_KEYS)
        phases.append(total)
        families += groups
        kernels += symbols
    chunk_totals = [row for row in phases if row['phase'] == 'prefill_chunk']
    full = next(row for row in phases if row['phase'] == 'prefill_full')
    assert sum(row['kernel_ns'] for row in chunk_totals) == full['kernel_ns']
    boundary = dict(case=saved['case'], chunks=len(chunks), dispatches=len(rows),
        interchunk_span_delta_ns=full['span_ns']-sum(row['span_ns'] for row in chunk_totals),
        diagnostic_decode_steps=steps, sha256=sha(path))
    return dict(phases=phases, families=families, kernels=kernels, boundary=boundary)


def write_csv(path, rows):
    assert rows
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    verification = read(H/'verification.json')
    replay = read(H/'independent-exact-CPU-replay.json')
    external = read(H/'external-check.json')
    assert verification['passed'] and external['passed'] and replay['saved_review_exactly_reproduced']
    plan = read(H/'window-plan.json')
    root = H/plan['label']
    strong = read(root/'strong-closure.json')
    assert sha(root/'strong-closure.json') == verification['strong_sha256']
    assert sha(root/'release.json') == verification['release_sha256']
    assert sha(root/'independent-review.json') == strong['artifact_hashes']['independent-review.json']
    review = read(root/'independent-review.json')
    assert review['passed'] and review['plan_sha256'] == sha(H/'window-plan.json')
    summaries, traces = [], []
    for profile in review['profiles']:
        relative = Path(profile['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        assert profile['sha256'] == strong['artifact_hashes'][str(relative)]
        summaries.append(inspect_trace(root/relative, profile))
        traces.append(dict(path=str((root/relative).relative_to(R)), sha256=profile['sha256']))
    assert [x['boundary']['chunks'] for x in summaries] == [128, 128]
    assert [p['candidate'] for p in review['profiles']] == [False, True]
    all_phases = [x for s in summaries for x in s['phases']]
    all_families = [x for s in summaries for x in s['families']]
    for name, rows in [('PROFILE-PHASES.csv', all_phases), ('PROFILE-STAGES.csv', all_families)]:
        write_csv(H/name, rows)
    selected = [2048, 8192, 16384, 32768, 65536, 131072, 262144]
    points = []
    for s in summaries:
        for frontier in selected:
            groups = sorted([x for x in s['families'] if x['phase'] == 'prefill_chunk' and x['frontier'] == frontier],
                key=lambda x: -x['kernel_ns'])
            total = next(x for x in s['phases'] if x['phase'] == 'prefill_chunk' and x['frontier'] == frontier)
            points.append(dict(case=total['case'], candidate=total['candidate'], frontier=frontier,
                total=total, families=groups))
    out = dict(schema='synapse-lie.q2-panel-short-profile-attribution.v1', passed=True,
        GPU_used=False, new_model_measurements=False, throughput_claim=False,
        plan_sha256=sha(H/'window-plan.json'), strong_sha256=verification['strong_sha256'],
        release_sha256=verification['release_sha256'], traces=traces, points=points,
        full_phase_totals=[x for x in all_phases if x['phase'] != 'prefill_chunk'],
        boundaries=[s['boundary'] for s in summaries], unclassified_dispatches=0,
        unclassified_kernel_ns=0, actual_profile_frontiers=256,
        measured_DRAM_bandwidth=None, measured_DRAM_ceiling=None,
        source_sha256={str(path.relative_to(R)): sha(path) for path in [Path(__file__), PRIOR,
            prior.OLD, prior.BASE, H/'profile-review.py', R/'src/models/qwen_attention.c']},
        outputs={name: sha(H/name) for name in ['PROFILE-PHASES.csv', 'PROFILE-STAGES.csv']},
        limitations=[
            'These are separately profiled TG1 cases, not the unprofiled PP2048/TG128 comparison.',
            'Context progression within one trace is not independent repetition.',
            'Family shares sum durations; interval unions/overlap/gaps and interchunk spans stay separate.',
            'One diagnostic decode step is verified by three independent once-per-layer witnesses.',
            'Actual physical transaction bytes, bandwidth ceiling and causal clock or residency effects are unmeasured.',
            'Classified work includes differing storage formats; a compute-F16 symbol is not itself F16 stored weights.',
            'No kernel, normal selector or running R559 process was changed.'
        ])
    output = R/'docs/development/validation/qwen-q2-panel-short-profile-attribution-2026-10-29.json'
    output.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(passed=True, output=str(output), phases=len(all_phases),
        classified_dispatches=sum(s['boundary']['dispatches'] for s in summaries), GPU_used=False)))


if __name__ == '__main__':
    main()
