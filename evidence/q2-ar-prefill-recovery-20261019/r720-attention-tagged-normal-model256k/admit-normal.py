# SPDX-License-Identifier: MIT
"""Select an already tested normal artifact after independent publication.

This applies the existing measured rule. It performs no build, GPU work,
deployment, server restart, branch merge or external publication.
"""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


result = read(H / 'result.json')
verified = read(H / 'publication-verification.json')
p = read(H / 'window-plan.json')
assert result['passed'] and verified['passed']
assert verified['result_sha256'] == sha(H / 'result.json')
assert verified['report_sha256'] == sha(D / 'ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md')
assert result['plan_sha256'] == verified['plan_sha256'] == sha(H / 'window-plan.json')
assert verified['integer_ns_rates_and_orders_independently_verified']
assert verified['actual_selector_all8_cases_verified'] and verified['all_frozen_sources_and_artifacts_rehashed']
assert result['normal_default_changed'] and result['automatic_normal_source']
assert result['diagnostic_environment'] is None and not result['same_binary_OFF_ON']
assert result['full_context_tested'] and len(result['per_context']) == 128
assert p['depths'] == list(range(2048, 262145, 2048))
assert result['artifact_hashes_verified'] > 0 and result['external_retirement_passed']
assert read(H / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
choice = result['decision']
pp = result['aggregate']['PP']['delta_percent']
pp_orders = result['order_pair_delta_percent']['PP']
ar = result['aggregate']['AR']['delta_percent']
ar_orders = result['order_pair_delta_percent']['AR']
positive = pp > 0 and all(value > 0 for value in pp_orders.values())
ar_hold = ar < 0 and all(value < 0 for value in ar_orders.values())
eligible = positive and not ar_hold
assert choice['retain_for_normal_delivery'] is eligible
assert choice['minimum_gain_threshold'] is None and not choice['post_hoc_context_selector']
build_path = ROOT / p['base_preparation_receipt']
assert sha(build_path) == p['build_receipt_sha256']
build = read(build_path)
assert build['passed'] and build['automatic_shared_C17_delivery_built']
assert build['all37_selected_native_images_exact'] and build['kernel_functions_and_full_metadata_exact']
assert build['shared_bench_server_captured_fatbin']
assert build['diagnostic_environment_in_normal_binary'] is False
for name, digest in build['source_sha256'].items():
    assert sha(ROOT / name) == digest, name
for pin in [*build['binaries'].values(), *build['archives'].values()]:
    assert sha(ROOT / pin['path']) == pin['sha256'], pin['path']
assert build['binaries']['captured']['path'] == p['local_inputs']['qwen-candidate']
assert build['binaries']['captured']['sha256'] == p['candidate_binary_sha256'] == p['staged_sha256']['qwen-candidate']
assert build['shared_fatbin_sha256'] == p['hip_fatbin_sha256']
selection = dict(schema='lie.qwen.attention-tagged-normal-artifact-selection.v1', passed=True,
                 state='NORMAL_PREFILL_DELIVERED' if eligible else 'NORMAL_PERFORMANCE_GUARD_NOT_MET',
                 normal_selected_artifact_changed=eligible, selected='R718' if eligible else 'R654',
                 selected_build='build/attention-tagged-normal-r718' if eligible else 'build/ssm-grid4-normal-r654',
                 qualified_candidate_binaries=build['binaries'], qualified_candidate_archives=build['archives'],
                 actual_model_frontend='synapse-lie-bench-captured',
                 public_bench_server_shared_static_composition_verified=True,
                 control_retained=True, control_build='build/ssm-grid4-normal-r654',
                 actual_automatic_normal_model_GPU_verified=True, normal_contexts_through=262144,
                 complete_unprofiled_samples=768, aggregate=result['aggregate'],
                 whole_curve_pair_delta_percent=result['order_pair_delta_percent'],
                 PP_supported_both_orders=positive, AR_negative_both_orders=ar_hold,
                 ordinary_AR_dispatch_changed=False, ordinary_AR_noninferiority_proven=False,
                 quality_assessed=False, minimum_gain_threshold=None, post_hoc_context_selector=False,
                 new_quantization=False, MTP_optimization_paused=True, new_GPU_work=False,
                 internal_artifact_selection_only=True, deployment_performed=False,
                 plan_sha256=result['plan_sha256'], model_result_sha256=sha(H / 'result.json'),
                 publication_verification_sha256=sha(H / 'publication-verification.json'),
                 build_receipt_sha256=sha(build_path), strong_sha256=result['strong_sha256'],
                 release_sha256=result['release_sha256'], future_grant=False, goal_complete=False)
with (H / 'normal-admission.json').open('x') as output:
    json.dump(selection, output, indent=2)
    output.write('\n')
(ROOT / 'docs/development/validation/qwen-attention-tagged-normal-selection-r720-2026-11-05.json').write_bytes((H / 'normal-admission.json').read_bytes())
message = ('The normal R718 artifact becomes the selected local qualification build; R654 remains retained as control.'
           if eligible else 'Keep normal R654 selected; retain the complete automatic R718 comparison and its counterevidence.')
text = f'''<!-- SPDX-License-Identifier: MIT -->
# R720: normal artifact decision after independent publication

{message}

The full canonical original-Q2 C1AR/noMTP PP2048/chunk2048/TG128 comparison
through256K and its independent integer-time publication verification pass.
The unchanged rule requires positive whole-curve PP in both ABBA orders and
holds selection on a both-order negative AR guard. No gain floor,context fit,
sample exclusion or changed precision is introduced. MTP optimization stays paused.

PP {result['aggregate']['PP']['control_tps']:.9f} to{result['aggregate']['PP']['candidate_tps']:.9f}
tok/s({pp:+.9f}%),orders{pp_orders};AR{ar:+.9f}%,orders{ar_orders}.
Selection:{selection['selected']} at `{selection['selected_build']}`.
Actual normal automatic launches and complete selected modules were tested;
bench/server/captured share the same C17 owner and numerical fatbin.
The model benchmark qualifies the bench path;shared static linking is not a
new live HTTP/serving or task-quality measurement.

This is an internal choice of already built,hash-verified artifacts. No new
build,GPU workload,server deployment/restart,merge,push or future grant.
The build receipt and original model report remain immutable historical
records;this separate receipt records the subsequent selection decision.

[Complete model result,all128contexts and all768samples](ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md).
'''
(D / 'ATTENTION-TAGGED-NORMAL-MODEL256K-R720-ADMISSION.md').write_text(text)
print(json.dumps(dict(passed=True, selected=selection['selected'], normal_selected_artifact_changed=eligible)), flush=True)
