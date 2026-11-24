# SPDX-License-Identifier: MIT
"""Publish complete group8 GPU qualification; model throughput remains open."""
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
A = E / 'r696-ssm-grid8-preparation'
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


p = read(H / 'window-plan.json')
root = H / p['label']
v = read(H / 'verification.json')
s = read(root / 'strong-closure.json')
release = read(root / 'release.json')
ext = read(H / 'external-check.json')
review = read(root / 'independent-review.json')
q = review['case_results']['numerical']
replay = read(H / 'remote-full-array-replay.json')
assert v['passed'] and s['passed'] and release['passed'] and review['passed'] and ext['passed']
assert sha(H / 'window-plan.json') == sha(root / 'plan.json') == s['plan_sha256'] == release['plan_sha256']
assert sha(root / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == v['release_sha256'] == ext['release_sha256']
assert replay['passed'] and replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified'] == s['artifact_hashes'] and len(s['artifact_hashes']) == 32
assert v['local_artifact_hashes_verified'] == 31 and len(ext['scans']) == 2
assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in ext['scans'])
for name, digest in s['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(root / name) == digest, name
for path, digest in p['source_sha256'].items():
    assert sha(R / path) == digest, path
assert read(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 0
assert read(H / 'remote-full-array-replay-exit.json')['actual_exit_code'] == 0
pairs = q['timing']['pairs']
measured = [x for x in pairs if not x['warmup']]
assert len(pairs) == 8 and len(measured) == 6 and all(x['calls'] == 3 for x in pairs)


def mean(rows, key):
    return sum(Fraction(str(x[key])) for x in rows) / sum(x['calls'] for x in rows)


native, candidate = mean(measured, 'native_ms'), mean(measured, 'candidate_ms')
delta = 100 * (candidate / native - 1)
orders = {str(first): float(100 * (mean([x for x in measured if x['first'] == first], 'candidate_ms') /
    mean([x for x in measured if x['first'] == first], 'native_ms') - 1)) for first in [0, 1]}
assert delta < 0 and all(x < 0 for x in orders.values())
faster = sum(x['candidate_ms'] < x['native_ms'] for x in measured)
rows = [dict(x, native_ms_per_call=x['native_ms'] / x['calls'],
    candidate_ms_per_call=x['candidate_ms'] / x['calls'],
    latency_delta_percent=100 * (x['candidate_ms'] / x['native_ms'] - 1)) for x in pairs]
with (H / 'samples.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
(D / 'SSM-GRID8-COMPONENT-R697-SAMPLES.csv').write_bytes((H / 'samples.csv').read_bytes())
a = read(A / 'static-audit.json')
intake = read(A / 'intake.json')
assert a['passed'] and intake['passed'] and a['unchanged_native_function_count'] == 28
peaks = {}
for file in root.glob('*.observations.json'):
    for row in read(file):
        for key, value in row['sensors'].items():
            if key.startswith(('k10temp/temp', 'amdgpu/temp')) and key.endswith('_input'):
                sensor = key.split('/')[0]
                peaks[sensor] = max(peaks.get(sensor, 0), value / 1000)
assert peaks['k10temp'] <= 100
bindings = [json.loads(line) for line in (root / 'numerical/fixture.jsonl').read_text().splitlines()
            if 'ssm_compact_timing_binding' in line]
assert len(bindings) == 2
origins = [dict(arm=x['ssm_compact_timing_binding'], banks_mod256=[[v % 256 for v in bank] for bank in x['banks']]) for x in bindings]
assert all(bank == [0, 32, 64, 64, 64, 64] for arm in origins for bank in arm['banks_mod256'])
next_action = ('Retain the small positive group8 component result and its one losing pair. Connect the exact qualified '
    'object through the shared C17 SSM bench/server submit owner, then measure original-Q2 C1 AR PP2048/chunk2048/TG128 '
    'corpus-walk ABBA through8K before normal admission. No arbitrary gain floor, model-speed claim from operator timings, '
    'fitted context cutoff or unchanged lookahead retry. Keep normal R654 selected and MTP paused.')
result = dict(schema='synapse-lie.ssm-grid8-component-delivery.v1', passed=True,
    decision='POSITIVE_COMPONENT_RETAIN_MODEL_GATE_PENDING', previous_goal_turn_classification=intake['previous_goal_turn_classification'],
    native_ms_per_call=float(native), candidate_ms_per_call=float(candidate), latency_delta_percent=float(delta),
    order_latency_change_percent=orders, faster_measured_pairs=faster, measured_pairs=6, warmup_pairs=2,
    all_samples_preserved=True, losing_measured_pair_indices=[x['timing_round'] for x in measured if x['candidate_ms'] >= x['native_ms']],
    full_array_pairs=q['full_array_pairs'], FP64_witness_pairs=q['fp64_witness_pairs'],
    changed_input_graph_replays=q['graph_replays'], timed_complete_array_comparisons=q['timed_complete_array_comparisons'],
    private_full_array_pairs=q['private_full_array_pairs'], native_only_tail_cases=q['native_tail_control_cases'],
    actual_GPU_test=True, model_inference=False, model_performance_assessed=False, quality_assessed=False,
    normal_default_changed=False, MTP_paused=True, all_context_noninferiority_proven=False,
    CPU_preparation_CTests=5, CPU_qualifier_CTests=17, source_composition_tests=3, method_refusals=60, fresh_state_refusals=20,
    all28_native_functions_and_metadata_exact=True, used_VGPR=[211, 211], static_LDS_bytes=[49152, 49152],
    scratch_bytes=[0, 0], static_WMMA=[64, 64], static_packets=[3551, 3551],
    sole_new_axis='Feature-group block traversal4to8', complete_grid_coordinates=1024, changed_block_coordinates=960,
    arithmetic_or_precision_changed=False, logical_operand_requests_changed=False,
    actual_fixture_timing_pointer_origins=origins, actual_SSM_model_pointer_origins_observed=False,
    physical_cache_bandwidth_or_occupancy_cause_proven=False,
    artifact_hashes_verified=32, local_artifacts=31, full_raw_arrays_retained_and_replayed_remote=True,
    plan_sha256=sha(H / 'window-plan.json'), strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'],
    released_at=release['released_at'], external_retirement_passed=True,
    CPU_peak_C=peaks['k10temp'], GPU_peak_C=peaks['amdgpu'], CPU_limit_C=100,
    owned_GPU_work_remaining=False, future_grant=False, goal_complete=False, next=next_action)
write(H / 'result.json', result)
write(R / 'docs/development/validation/qwen-ssm-grid8-component-r697-2026-11-01.json', result)
write(R / 'third_party/gufo/qwen-ssm-grid8.json', dict(license='MIT',
    upstream_commit='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    canonical_numerical_source='kernels/hip/qwen_flash/f16_projection_body.inc',
    canonical_source_sha256=sha(R / 'kernels/hip/qwen_flash/f16_projection_body.inc'),
    current_parent='R654 original-Q8 buffer/LDS-colour/group4',
    adaptation='One reversible group4-to8 block-coordinate edit; same numerical body, operands, K16 order and C17 admission.',
    private_C17_coordinates='tools/qualification/ssm-grid8-map.h',
    source_sha256=a['source_sha256'], GPU_qualification='R697 synthetic complete operator',
    original_model_performance=False, normal_default=False))
table = '\n'.join(f"| {x['timing_round']} | {'warmup' if x['warmup'] else 'measured'} | "
    f"{'group4' if x['first'] == 0 else 'group8'} | {x['native_ms_per_call']:.9f} | "
    f"{x['candidate_ms_per_call']:.9f} | {x['latency_delta_percent']:+.6f}% |" for x in rows)
report = 'SSM-GRID8-COMPONENT-R697.md'
(D / report).write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# R696–R697: current SSM group8 complete-operator test

The group8 traversal passes complete GPU numerics and lowers mean operator
latency by {-float(delta):.6f}%. Both order means improve; {faster}/6 measured pairs
improve. The losing pair remains. Retain the candidate for the shared-model
gate; normal R654 is unchanged. This is not a model PP/TG or quality result.

| Complete original-Q8 projection + convolution boundary | Group4 parent | Group8 candidate |
|---|---:|---:|
| GPU ms/call | {float(native):.9f} | {float(candidate):.9f} |
| Latency change | reference | {float(delta):+.6f}% |

AB/BA latency changes: {orders['0']:+.6f}% / {orders['1']:+.6f}%.
Three distinct weight banks, 24 equal conditioning calls per arm/round,
three complete operators per event, two warmup pairs and six measured pairs.

| Round | Status | First | Group4 ms/call | Group8 ms/call | Change |
|---:|---|---|---:|---:|---:|
{table}

## One changed axis

R695 measures the current selected loop at 150.716 us/wave and the epilogue at
19.577 us/wave. These are not additive whole-operator percentages. Static
analysis of the selected body finds 16 independent F32 accumulator ranges and
at least 15 intervening WMMA instructions before a repeated update. A source
rewrite merely interleaving those accumulators is not a demonstrated mechanism.

R696 changes only feature-group ownership from four to eight over the same
16x64 block grid: 1024 exact unique coordinates, 960 changed block owners.
The first 16 blocks cover four feature by four token tiles in the parent,
versus eight feature by two token tiles in the candidate. The unique source
footprints of that group change from 2785280/2621440 to 5570560/1310720 bytes
for Q8 weights/F16 inputs. Total logical operand requests remain unchanged.
These footprints do not measure cache residency or physical DRAM traffic.

One fail-closed reversible composer uses the canonical numerical body.
Both bodies retain Q8 buffer mode2, LDS colouring, ordered K16/F32 arithmetic,
convolution/history/tails, 160-byte/12-argument ABI and both CTA barrier sites.
All 28 native functions and full metadata remain exact. Both selected functions
have 211 used VGPR, 48 KiB LDS, zero scratch/spills, 64 static WMMA and 3551
static instruction packets. No new quantization or precision narrowing occurs.
Historical R140's older group4 and R693's negative LDS lookahead remain scoped
evidence; neither is relabelled as this current-parent coordinate comparison.

## Actual tests and limits

All 22 complete array pairs, 44 independent FP64 witnesses, three changed-input
graphs, 48 timed full-output comparisons, guards, required stores and 25 invalid
bindings pass. Ten pairs exercise the private 2048-row path; six other row-count
cases retain the native fallback. The actual 29-function loaded image, graph
functions, 152 arguments and dependencies pass. All 32 artifacts hash-verify;
31 metadata artifacts are local and full arrays are retained/replayed remotely.
The saved CPU replay exactly matches the frozen independent review.

Five CPU/sanitizer/mapping/entry CTests, three composition checks, 17 qualifier
CTests, 60 method and 20 fresh-state controls pass. The first local test run
preserves the LSan-under-ptrace failure; the same sanitizer checks pass outside
that sandbox with leak detection enabled. An initial local method preparation
omitted the copied review entry; its exit1 remains, corrected before freeze.

Timing W/X/conv/history/QKV/out payload residues modulo256 are
[0,32,64,64,64,64] in both arms. Actual SSM model origins are unobserved. No cache,
occupancy or stall cause is proven. The component gain is retained without a
gain floor, but a shared-core original-model test remains required before
normal admission. There is no fitted context selector or AR/MTP change.

{next_action}

## Closure

Plan `{result['plan_sha256']}`.
Strong `{result['strong_sha256']}`.
Release `{result['release_sha256']}` at `{release['released_at']}`.

Fixture, independent review, driver, collector and saved replay exit0. Two
external scans verify owned PID/start/groups absent, KFD empty, unchanged boot/
modelstat and exact registry receipt links. Scans precede CPU replay; no later
scan is claimed. CPU/GPU sampled peaks are {peaks['k10temp']:.3f}/{peaks['amdgpu']:.3f} C,
CPU bound100 C. Owner-waived leases=[]/ports=[]; no waived lock/port action,
owned job, waiter, reservation, remote cleanup or future grant remains.

[Every sample](SSM-GRID8-COMPONENT-R697-SAMPLES.csv).
[Current stage diagnostic](SSM-CURRENT-STAGES-R695.md).
''')
state = read(E / 'CURRENT.json')
state['previous_latest_release_before_R697'] = state['latest_release']
last = dict(label=p['label'], plan_sha256=result['plan_sha256'], strong_sha256=result['strong_sha256'],
    release_sha256=result['release_sha256'], released_at=result['released_at'], passed=True, future_grant=False)
for key in ['latest_release', 'latest_actual_release', 'latest_window', 'latest_remote_window']:
    state[key] = dict(last)
state['latest_operator_qualification'] = dict(label='R697', report=str((D / report).relative_to(R)),
    passed=True, latency_delta_percent=float(delta), faster_pairs=faster, model_PP_TG_measured=False,
    normal_promotion=False, model_gate_pending=True)
state['latest_local_preparation'] = dict(label='R696', passed=True, GPU_used=False,
    source_CTests=5, qualifier_CTests=17, exact_native_functions=28)
state['latest_result_commit_reference'] = 'Git history: R696/R697 current SSM group8 complete GPU operator qualification; model gate pending'
state['latest_completed_block'] = 'R696/R697 current group8 operator passes;small positive in both orders,one losing pair retained;shared-model gate pending'
state['last_completed_block'] = state['latest_completed_block']
state['current_goal_turn_classification'] = 'progress: distinct current-parent group8 implementation and actual positive complete GPU operator test'
for key in ['next', 'next_action', 'current_work', 'next_CPU_action']:
    state[key] = next_action
for key in ['runtime', 'active_runtime', 'active_gpu_window']:
    state[key] = None
state['owned_gpu_work_remaining'] = False
write(E / 'CURRENT.json', state)
print(json.dumps(result))
