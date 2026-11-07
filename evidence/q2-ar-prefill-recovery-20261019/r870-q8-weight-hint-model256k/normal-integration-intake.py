# SPDX-License-Identifier: MIT
"""Record the existing shared delivery boundary; never promote a pending hint."""
import hashlib
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
names = ['src/models/qwen_q8_cu_submit.c', 'src/models/qwen_vector.c',
    'cmake/qwen-q8-cu-mode.cmake', 'cmake/gufo-runtime/CMakeLists.txt',
    'CMakeLists.txt', 'cmake/provider/Source.cmake',
    'adapters/gufo-state/qwen-q8-k-cooperative-candidate-edits.json',
    'adapters/gufo-state/qwen-q8-k-cooperative-native-signature-edits.json',
    'adapters/gufo-state/qwen-q8-k-cooperative-base-signature-edits.json',
    'adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json',
    'tools/qualification/q8-weight-cache-hint-model-submit.c',
    'tools/qualification/q8-weight-cache-hint-model-residency.hip',
    'tools/qualification/q8_weight_cache_hint_model/CMakeLists.txt']
sources = {n: (ROOT / n).read_text() for n in names}
runtime = sources['cmake/gufo-runtime/CMakeLists.txt']
assert 'lie_qwen_q8_cu_mode_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")' in runtime
owner = sources['src/models/qwen_q8_cu_submit.c']
assert 'lie_qwen_vector_k_cooperative_plan_make(request,&plan)' in owner
assert 'lie_hip_qwen_q8_cu_mode_enqueue(&binding,request,stream)' in owner
assert 'return ready_status;' in owner
policy = sources['src/models/qwen_vector.c']
assert 'return ordinary_decode&&ar_q8_input(r);' in policy
assert 'r->k==2560&&(r->m==16384||r->m==13312)' in policy
assert 'r&&!r->prefill&&r->storage_type==LIE_GGUF_Q8_0&&r->rows==1' in policy
predicate = 'ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase'
for name in names:
    if name.startswith('adapters/') and 'cooperative' in name:
        assert predicate in sources[name], name
cmake = sources['cmake/qwen-q8-cu-mode.cmake']
assert 'if(optimized AND architecture STREQUAL "gfx1151")' in cmake
assert 'if(NOT enabled)\n    return()' in cmake
model = sources['tools/qualification/q8-weight-cache-hint-model-submit.c']
assert '__wrap_lie_hip_qwen_q8_cu_mode_enqueue' in model
assert 'lie_kernel_variant_enabled(false,getenv("LIE_DIAG_Q8_WEIGHT_CACHE_HINT"))' in model
assert 'if(report_counts)' in model
top = sources['CMakeLists.txt']
for name in ['synapse-lie-bench', 'synapse-lie-server']:
    assert any('target_link_libraries(' + name + ' PRIVATE' in line and 'lie_gufo' in line
               for line in top.splitlines()), name
plan = read(H / 'window-plan.json')
binding_path = H.parent / 'r868-q8-weight-hint-symmetric-build/route-method/actual-build-binding.json'
assert sha(binding_path) == plan['symmetric_host_binding_sha256']
binding = read(binding_path)
assert binding['actual_new_link_verified']
assert binding['captured_client']['sha256'] == plan['staged_sha256']['fixture-model']
result = dict(schema='lie.q8-hint-existing-delivery-intake.v1', passed=True,
    scope='CPU-only source and retained-link intake; not normal hint admission or fresh model evidence',
    benchmark_plan_sha256=sha(H / 'window-plan.json'),
    symmetric_link_binding_sha256=sha(binding_path), source_sha256={n: sha(ROOT / n) for n in names},
    shared_normal_model_target='gufo_qwen38_flash_next',
    shared_C17_owner='lie_hip_qwen_q8_vector_k_cooperative_automatic',
    numerical_leaf='lie_hip_qwen_q8_cu_mode_enqueue',
    diagnostic_wrapper_boundary='__wrap_lie_hip_qwen_q8_cu_mode_enqueue',
    caller_semantics='ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase',
    rows_alone_do_not_exclude_MTP=True,
    current_shape_format_gate=dict(rows=1, K=2560, M=[16384, 13312], storage='original Q8_0', prefill=False),
    current_target_gate='optimized gfx1151 only; existing diagnostic build exclusions retained',
    required_integration_invariants=['One common bench/server model target and C17 owner',
        'Keep explicit caller ordinary/non-MTP/non-speculative semantics',
        'Preserve original codes/scales, extents, alignment and non-aliasing validation',
        'Preserve native unsupported-shape/target/regime fallback',
        'Propagate a failed submitted enqueue; never double-submit via fallback',
        'Use complete R870 ABBA evidence before a default decision',
        'Rebind actual normal build, modules, graph and shared-client callers after any integration'],
    normal_hint_selected=False, normal_default_changed=False, model_or_kernel_source_modified=False,
    measured_decision_pending=True, additional_numerical_variant_prepared=False,
    GPU_used=False, remote_calls=0, new_model_request=False, future_grant=False,
    reader_source_sha256=sha(Path(__file__)))
with (H / 'normal-integration-intake.json').open('x') as out:
    json.dump(result, out, indent=2)
    out.write('\n')
print(json.dumps(dict(passed=True, source_inputs=len(names), source_intake_only=True,
                     normal_default_changed=False, GPU_used=False, future_grant=False)))
