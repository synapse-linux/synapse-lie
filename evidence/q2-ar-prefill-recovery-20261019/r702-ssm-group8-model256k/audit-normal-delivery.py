# SPDX-License-Identifier: MIT
"""Audit the real normal/private boundaries before automatic source delivery."""
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
assert p['MTP_optimization_paused'] and not p['candidate_is_normal_default']
assert all(sha(R / path) == digest for path, digest in p['current_source_sha256'].items())
source = R / 'src/models/qwen_ssm_group8_submit.c'
text = source.read_text()
signature = re.search(r'bool lie_hip_qwen_f16_ssm_variant\((.*?)\)\s*\{', text, re.S)
assert signature
arguments = [' '.join(x.split()) for x in signature[1].split(',')]
assert len(arguments) == 13
assert not any('mtp' in x.lower() or 'prefill' in x.lower() for x in arguments)
assert 'getenv("LIE_DIAG_SSM_GROUP8")' in text
assert 'lie_qwen_ssm_grid4_fixed_plan(true, tile128' in text
assert 'lie_hip_qwen_ssm_group8_resident()' in text
header = (R / 'include/lie/hip_qwen_ssm_group8_model.h').read_text()
assert '#error "SSM group8 model submission is private qualification only"' in header
gdn = (R / 'include/lie/qwen_recurrent.h').read_text()
end = gdn.index('} lie_qwen_gdn_host_request;')
start = gdn.rfind('typedef struct {', 0, end)
assert start >= 0
request = gdn[start:end]
assert 'speculative' in request and 'rows' in request and 'mtp' not in request.lower()
route = (R / 'src/models/qwen_recurrent.c').read_text()
assert '!r.speculative && r.rows >= 1024 && r.rows <= r.max_batch' in route
normal = (R / 'kernels/hip/qwen_flash/ssm_q8_model_entry.inc').read_text()
assert 'LIE_SSM_PROJECT(DenseF16SsmGrid4FixedKernel<>)' in normal
assert 'DenseF16SsmGrid8Kernel' not in normal
paths = ['src/models/qwen_ssm_group8_submit.c', 'src/models/qwen_ssm_component.c',
    'include/lie/hip_qwen_ssm_group8_model.h', 'include/lie/qwen_ssm_component.h',
    'include/lie/qwen_recurrent.h', 'src/models/qwen_recurrent.c',
    'kernels/hip/qwen_flash/ssm_q8_model_entry.inc', 'cmake/qwen-ssm-delivery.cmake',
    'cmake/qwen-ssm-group8-model.cmake', 'cmake/gufo-runtime/CMakeLists.txt']
out = dict(schema='lie.ssm-group8-normal-delivery-source-audit.v1', passed=True,
    CPU_only=True, GPU_used=False, new_model_requests=0,
    plan_sha256=sha(H / 'window-plan.json'), source_sha256={x:sha(R/x) for x in paths},
    frozen_model_build_sources_unchanged=True, actual_submit_arguments=arguments,
    private_submit_session_MTP_argument=False, private_submit_semantic_phase_argument=False,
    GDN_host_request_has_speculative_but_not_session_MTP=True,
    draft_row_fallback_is_not_a_session_MTP_prefill_guard=True,
    full_MTP_caller_exclusion_verified=False, MTP_regression_claimed=False,
    current_group8_is_private_only=True, normal_shared_numerical_owner_selects_group4=True,
    automatic_group8_normal_implementation_complete=False,
    required_before_normal_admission=[
        'Complete R702 numerical/model/review/retirement and apply its frozen decision rule',
        'Compile the exact qualified body inside the shared normal numerical owner; no imported qualification object or permanent user override',
        'Prove the no-MTP session/phase envelope at the shared caller; test any existing outer guard or add the missing shared C17 gate before selecting group8',
        'Preserve shape/alignment/alias/overflow/failure fallback, ordinary AR and unchanged MTP paths',
        'Verify bench/server/captured composition, complete numerical-function identities and the actual automatic default launch before selecting a new normal artifact'],
    normal_R654_unchanged=True, MTP_optimization_paused=True,
    active_GPU_window_not_restarted=True, performance_assessed=False, future_grant=False)
(H / 'normal-delivery-source-audit.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_only=True, private_submit_arguments=13,
    normal_implementation_complete=False, MTP_caller_exclusion_not_proven=True,
    production_sources_changed=False, new_GPU_work=False)))
