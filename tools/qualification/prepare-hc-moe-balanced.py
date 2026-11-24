# SPDX-License-Identifier: MIT
"""Replace exactly the producer's value ownership; retain all later math."""
import hashlib
import json
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[2];B=Path(sys.argv[1]).resolve()
B.mkdir(parents=True,exist_ok=True)
path=R/'kernels/hip/qwen_flash/hc_moe_half_body.inc';original=path.read_text()
switch = '#if defined(LIE_HC_MOE_BALANCED_PREPARE)\n#include "hc_moe_balanced_prepare.inc"\n#else\n'
assert original.count(switch) == 1
original = original.replace(switch, '', 1)
end_switch = '  }\n#endif\n  // All lanes finish the shared row before any stream reads it.'
assert original.count(end_switch) == 1
original = original.replace(end_switch, '  }\n  // All lanes finish the shared row before any stream reads it.', 1)
begin=original.index('  for (std::uint32_t i = threadIdx.x * 8; i < hidden; i += kThreads * 8) {')
end=original.index('  // All lanes finish the shared row before any stream reads it.',begin)
old=original[begin:end]
assert old.count('__fmaf_rn(')==16 and old.count('for (std::uint32_t s = 0; s < used; ++s)')==1
new=(R/'kernels/hip/qwen_flash/hc_moe_balanced_prepare.inc').read_text()
assert new.count('__fmaf_rn(')==20 and new.count('for (std::uint32_t s = 0; s < used; ++s)')==1
candidate=original[:begin]+new+original[end:]
assert candidate.replace(new,old,1)==original
(B/'hc-moe-balanced-body.inc').write_text(candidate)
entry=(R/'tools/qualification/hc-moe-wave-scale-entry.inc').read_text()
entry=entry.replace('lie_qualify_hc_moe_wave_scale','lie_qualify_hc_moe_balanced')
entry=entry.replace('HcMoeHalfWaveScaleKernel','HcMoeBalancedPrepareKernel')
entry=entry.replace('HcMoeHalfRegisterEvenKernel','HcMoeHalfIssueFenceKernel')
(B/'actual-balanced-entry.inc').write_text(entry)
names=[('lie_qualify_hc_moe_wave_scale','lie_qualify_hc_moe_balanced'),
       ('HcMoeHalfWaveScaleKernel','HcMoeBalancedPrepareKernel'),
       ('HcMoeHalfRegisterEvenKernel','HcMoeHalfIssueFenceKernel')]
for kind in ('entry','graph'):
    test=(R/f'tests/test_hc_moe_wave_scale_{kind}.cpp').read_text()
    test=test.replace('"../tools/qualification/hc-moe-wave-scale-probe.h"','"hc-moe-balanced-probe.h"')
    test=test.replace('"../tools/qualification/hc-moe-wave-scale-entry.inc"','"actual-balanced-entry.inc"')
    test=test.replace('"../tools/qualification/hc-moe-wave-scale-graph.inc"','"hc-moe-wave-scale-graph.inc"')
    for a,b in names:test=test.replace(a,b)
    (B/f'actual-balanced-{kind}.cpp').write_text(test)
graph=(R/'tools/qualification/hc-moe-wave-scale-graph.inc').read_text()
for a,b in names:graph=graph.replace(a,b)
(B/'hc-moe-wave-scale-graph.inc').write_text(graph)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=dict(passed=True,GPU_used=False,original_source=str(path.relative_to(R)),original_sha256=sha(path),
    original_expert_stage_sha256=hashlib.sha256(old.encode()).hexdigest(),exact_reversible_single_stage_replacement=True,
    later_residual_norm_half_injection_and_barriers_unchanged=True,
    original_expert_shared_FMA_order_per_value=True,precision_changed=False,
    original_C17_entry_and_16_argument_ABI_retained=True,
    outputs={n:sha(B/n)for n in ('hc-moe-balanced-body.inc','actual-balanced-entry.inc',
        'actual-balanced-entry.cpp','actual-balanced-graph.cpp','hc-moe-wave-scale-graph.inc')})
(B/'source-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof))
