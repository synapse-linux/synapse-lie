# SPDX-License-Identifier: MIT
"""CPU source invariants, never GPU numerical or throughput qualification."""
import hashlib
import importlib.util
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2]
path = Path(__file__).with_name('q8-subwave-pairs-compose.py')
spec = importlib.util.spec_from_file_location('subwave_compose', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
raw = (R / 'kernels/hip/qwen_flash/q8_ahead_body.inc').read_bytes()
vector = (R / 'kernels/hip/qwen_flash/vector.hip').read_bytes()
body, helper, proof = module.compose(raw, vector)
assert proof['reverse_projection_exact'] and proof['original_Q8_bytes_unchanged']
assert not proof['new_precision_narrowing'] and not proof['mirror_required']
assert proof['canonical_sha256'] == hashlib.sha256(raw).hexdigest()
assert helper.decode().strip() == module.MATERIALIZE
assert b'__shared__' not in body and b'__syncthreads' not in body
assert body.count(b'warp_reduce_sum<16>') == 2 and b'warp_reduce_sum<32>' not in body
assert body.count(b'Q8Materialize(native_q8::warp_reduce_sum<16>') == 2
assert proof['final_partial_rounding_boundaries_explicit']
assert body.count(b'__builtin_fmaf') == raw.count(b'__builtin_fmaf') == 1
refused = []
for index, (before, _) in enumerate(module.EDITS):
    # Remove one byte inside the anchor, rather than append a harmless comment.
    bad = raw.replace(before.encode(), before[:-1].encode(), 1)
    try:
        module.compose(bad, vector)
    except ValueError:
        refused.append(index)
    else:
        raise AssertionError(('Changed anchor accepted', index))
try:
    module.compose(raw, vector.replace(b'  return v;', b'  return v + 1.0f;', 1))
except ValueError:
    refused.append('rounding-helper')
else:
    raise AssertionError('Changed native materializer accepted')
print(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False,
    reversible_body=True, single_canonical_arithmetic_owner=True,
    anchor_refusals=refused, original_helper_exact=True,
    actual_GPU_numerics=False, performance_measured=False)))
