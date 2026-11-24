# SPDX-License-Identifier: MIT
"""Check exact reusable Q8 route-method sources; never freeze or launch a run."""
import hashlib
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[3]
OLD = H.parents[1]/'r864-q8-weight-hint-model-route'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
old_plan = read(OLD/'window-plan.json')
root = OLD/old_plan['label']
strong = read(root/'strong-closure.json')
release = read(root/'release.json')
assert sha(OLD/'window-plan.json') == sha(root/'plan.json') == strong['plan_sha256']
assert release['plan_sha256'] == strong['plan_sha256']
assert release['strong_closure_sha256'] == sha(root/'strong-closure.json')
assert strong['passed'] and release['passed'] and not release['future_grant']
bound_sources = {}
names = ['core-case.py', 'review.py', 'q8-weight-hint-model-trace.py',
         'indexer-word-model-trace.py', 'storage-inspect.py', 'reference-census.json',
         'tokens.json', 'expected-cu.hsaco', 'expected-hint.hsaco']
for name in names:
    source = ROOT/old_plan['local_inputs'][name]
    digest = sha(source)
    assert digest == old_plan['staged_sha256'][name] == strong['artifact_hashes'][name]
    assert sha(root/name) == digest
    bound_sources[name] = dict(path=str(source.relative_to(ROOT)), sha256=digest,
        bytes=source.stat().st_size)
contract = read(H.parent/'contract.json')
assert contract['matched_real_C17_owner'] and contract['leaf_wrap'] == 'lie_hip_qwen_q8_cu_mode_enqueue'
assert not contract['numerical_recompilation'] and not contract['model_executor_recompilation']
assert contract['candidate_image_sha256'] == old_plan['expected_images']['hint']['sha256']
assert old_plan['expected_images']['cu']['sha256'] in contract['parent_image_sha256']
assert len(contract['parent_image_sha256']) == 39
assert bound_sources['expected-hint.hsaco']['sha256'] == contract['candidate_image_sha256']
assert old_plan['same_binary'] and old_plan['performance_assessed'] is False
assert [(x['candidate'], x['start'], x['maximum'], x['tg']) for x in
        old_plan['case_specs']] == [(False, 8192, 8192, 4), (True, 8192, 8192, 4)]
assert old_plan['expected_identity']['8192']['mode'] == 'ar'
assert old_plan['expected_identity']['8192']['cache_budget_mode'] == 'off'
assert old_plan['expected_identity']['8192']['live_session_cache'] is False
assert old_plan['expected_identity']['8192']['prefill_chunk'] == 2048
assert old_plan['expected_identity']['8192']['measurement_contract'] == 'core-corpus-walk-v2'
# Scope metadata/preflight bind the previous host link and cannot be reused as
# current admission. Only the case/review/trace code and physical input are reused.
assert not (H.parent/'masked-build-plan.json').exists()
assert not (H.parent/'verification.json').exists()
result = dict(schema='lie.Q8-route-method-reference-intake.v1', passed=True,
    CPU_only=True, required_build='R868 symmetric leaf link on qualified R790 parent',
    reference_plan_sha256=sha(OLD/'window-plan.json'),
    reference_strong_sha256=sha(root/'strong-closure.json'),
    reference_release_sha256=sha(root/'release.json'),
    reusable_source_and_input=bound_sources,
    current_host_contract_sha256=sha(H.parent/'contract.json'),
    old_native_and_hint_numerical_images_match_current_contract=True,
    case_review_and_trace_sources_require_no_algorithm_change=True,
    required_fresh_bindings=['actual R868 31CTest/10C17/2host-only-HIP receipt',
        'new captured client hash and its actual masked identity',
        'actual R868 inventory/strong/release/external retirement',
        'fresh predecessor/registry/boot/KFD/model/resource check',
        'regenerated scope/preflight metadata; old freezer has obsolete 8C17/870-inventory bindings'],
    actual_new_link_verified=False, actual_new_model_route_verified=False,
    exact_graph_node_membership_claimed=False, performance_assessed=False,
    ready_for_new_GPU_admission=False, remote_calls=0, stage=False,
    model_request=False, GPU_used=False, new_run_id_reserved=False, future_grant=False,
    source_sha256=sha(Path(__file__)))
with (H/'reference-intake.json').open('x') as output:
    json.dump(result, output, indent=2)
    output.write('\n')
print(json.dumps({k:v for k,v in result.items() if k != 'reusable_source_and_input'}))
