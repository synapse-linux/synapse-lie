# SPDX-License-Identifier: MIT
"""Source/admission audit and saved R557 cost arithmetic; no device work."""
import hashlib
import json
import math
import statistics
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


paths = [
    'include/lie/kernel_plan.h', 'include/lie/qwen_matrix.h',
    'src/models/qwen_kernel_plan.c', 'adapters/gufo.cpp',
    'adapters/hip/qwen-q2-panel-model.inc',
    'adapters/hip/qwen-q2-panel-executor.inc',
    'src/core_kernel_plan.c', 'src/core_observation.c',
    'src/core_model_admission.c', 'src/kernel_plan_json.c',
    'src/http/actuator.c', 'include/lie/qwen_q2_panel_model.h',
    'include/lie/qwen_q2_panel_owner.h',
]
source = {name: (R/name).read_text() for name in paths}
assert 'LIE_KERNEL_PLAN_ABI 2u' in source[paths[0]]
assert 'LIE_KERNEL_PLAN_MAX_ENTRIES 128u' in source[paths[0]]
assert '"qwen-dense"' in source['src/models/qwen_kernel_plan.c']
assert 'LIE_GGUF_Q2_K' not in source['src/models/qwen_kernel_plan.c']
assert ('return lie_qwen_matrix_observer_snapshot(&m->runtime->matrix_observer,out,e);'
        in source['adapters/gufo.cpp'])
consumer = source['adapters/hip/qwen-q2-panel-executor.inc']
assert 'lie_qualify_q2_weight_panel(&request,&binding,view.mirror,' in consumer
assert 'observer_record' not in consumer and 'kernel_plan' not in consumer
assert 'Accepted consumer failure is sticky' in consumer
assert '"/actuator/llm/kernel-plan"' in source['src/http/actuator.c']
assert 'boolean(o,"launch_verified",false)' in source['src/kernel_plan_json.c']
assert 'kernel_plan_changed_after_admission' in source['src/core_kernel_plan.c']

# Reuse only the closed, hash-bound historical three-state comparison.
prior = H.parent/'r557-q2-panel-residency8k'
prior_plan = read(prior/'window-plan.json')
closed = prior/prior_plan['label']
strong, release = [read(closed/name) for name in ['strong-closure.json', 'release.json']]
v = read(prior/'verification.json')
assert v['passed'] and strong['passed'] and release['passed']
assert sha(closed/'strong-closure.json') == v['strong_sha256']
assert sha(closed/'release.json') == v['release_sha256']
review_path = closed/'independent-review.json'
assert sha(review_path) == strong['artifact_hashes']['independent-review.json']
review = read(review_path)
measured = [run for run in review['runs'] if run['performance_assessed']]
base = [run for run in measured if run['mode'] == 'baseline']
panel = [run for run in measured if run['mode'] == 'resident-panel']
assert len(base) == len(panel) == 6
assert all(len(run['points']) == 4 for run in [*base, *panel])
saved_pp = (sum(p['prefill_ns'] for run in base for p in run['points']) -
            sum(p['prefill_ns'] for run in panel for p in run['points']))/6
saved_total = (sum(p['total_ns'] for run in base for p in run['points']) -
               sum(p['total_ns'] for run in panel for p in run['points']))/6
preparation = statistics.mean(run['policy']['panel_preparation']['preparation_ns'] for run in panel)
assert saved_pp > 0 and preparation > 0
assert all(run['policy']['panel_preparation']['mirror_bytes'] == 15854469120 for run in panel)

# R559's immutable numerical/host inputs must remain intact during observation.
plan = read(H/'window-plan.json')
for key in ['source_sha256', 'source_dependencies_sha256']:
    for name, digest in plan[key].items():
        assert sha(R/name) == digest, name

record = dict(
    schema='synapse-lie.q2-panel-normal-admission-audit.v1', passed=True,
    evidence_level='SOURCE_AND_CLOSED_R557_COST_ARITHMETIC_ONLY', GPU_used=False,
    R559_plan_sha256=sha(H/'window-plan.json'), R559_inputs_unchanged=True,
    normal_default_changed=False, normal_product_admitted=False,
    source_sha256={name: sha(R/name) for name in paths},
    source_facts=dict(
        current_public_provider='qwen-dense', current_ABI=2, entry_capacity=128,
        current_snapshot_is_dense_observer_only=True,
        panel_consumer_actually_bound=True,
        panel_success_not_recorded_in_public_kernel_plan=True,
        actuator_and_bench_share_core_plan=True,
        host_dispatch_is_not_device_launch_proof=True,
        static_selection_and_fingerprint_must_not_drift=True),
    required_normal_delivery=[
        'Keep the existing dense observer and its immutable indices; add a bounded C17 routed-panel observation/composition boundary.',
        'Bind actual original storage, logical and physical shape, experts, policy, context envelope and preparation outcome before core admission.',
        'Keep static variant/fallback/fingerprint fixed; count only successful host launcher returns, not GPU graph replays.',
        'Keep panel and native host routes distinguishable; ordinary decode remains native.',
        'Refuse overflow, stale generation, incompatible bindings and counter regression; keep accepted consumer failure sticky.',
        'Reuse the shared core JSON/actuator path; do not create an independent HTTP or benchmark-only registry.',
        'Preserve original numerical images, borrow/graph lifetime, budget fallback and supported-family behavior.',
        'Require host/sanitizer, linked bench/server and affected original-model gates before changing normal selection.'
    ],
    saved_cost_source=dict(plan_sha256=sha(prior/'window-plan.json'),
        review_sha256=sha(review_path), strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256']),
    saved_R557_costs=dict(samples_per_state=6, mirror_bytes=15854469120,
        mean_four_frontier_PP_saved_ns=saved_pp,
        mean_four_frontier_total_saved_ns=saved_total,
        mean_one_time_preparation_ns=preparation,
        preparation_divided_by_PP_saving=preparation/saved_pp,
        rounded_PP_only_amortization_walks=math.ceil(preparation/saved_pp),
        mean_load_to_ready_delta_ns=statistics.mean(run['policy']['load_to_ready_ns'] for run in panel)-
            statistics.mean(run['policy']['load_to_ready_ns'] for run in base)),
    limits=[
        'R557 is the previous short comparison, not current R559 throughput.',
        'Preparation/PP ratio is arithmetic on saved means, not measured server request break-even or a forecast.',
        'Load-to-ready includes other work and variability; its delta is not the isolated panel preparation cost.',
        'The measured small positive remains retained; this audit does not reject it by magnitude or admit a normal default.',
        'No source, executable, numerical body, running process or frozen R559 plan was changed.',
        'Original-model whole-context/AR guards and final R559 retirement remain pending.'
    ], MTP_optimization_paused=True, future_grant=False)
output = R/'docs/development/validation/qwen-q2-panel-normal-admission-audit-2026-10-29.json'
output.write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(dict(passed=True, output=str(output), R559_inputs_unchanged=True,
    GPU_used=False, normal_product_admitted=False, saved_R557_costs=record['saved_R557_costs'])))
