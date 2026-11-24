# SPDX-License-Identifier: MIT
"""Check exact native reuse and refusal of numerical/declaration drift."""
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
spec = importlib.util.spec_from_file_location('generic_cu', H / 'q8-generic-cu-compose.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
vector = (ROOT / 'kernels/hip/qwen_flash/vector.hip').read_bytes()
body = (ROOT / 'kernels/hip/qwen_flash/q8_vector_body.inc').read_bytes()
generated, proof = module.compose(vector, body)
assert proof['declaration_inverse_exact'] and proof['numerical_body_direct_include']
assert generated.count(b'#include "q8_vector_body.inc"') == 1
assert body not in generated
assert b'row_offset' not in generated
assert generated.count(b'void mul_mat_vec_q8_generic_cu(') == 1
assert not proof['GPU_compilation_verified'] and not proof['performance_measured']
refused = []
for name, v, b in [
    ('body_arithmetic', vector, body.replace(b'float sum[ncols_dst] = {};', b'float sum[ncols_dst] = {1.0f};')),
    ('body_missing', vector, b''),
    ('declaration_type', vector.replace(b'const uint32_t ncols_x,', b'const uint64_t ncols_x,'), body),
    ('declaration_native', vector.replace(b'bool native = false,', b'bool native = true,'), body),
    ('duplicate_declaration', vector + module.DECLARATION.encode(), body),
    ('missing_end', vector.replace(module.END.encode(), b'\n#if 0'), body),
    ('candidate_collision', vector + b'void mul_mat_vec_q8_generic_cu(', body),
    ('reduction_helper', vector.replace(b'native_q8::warp_reduce_sum<width>(value)', b'native_q8::warp_reduce_sum<16>(value)'), body),
]:
    try:
        module.compose(v, b)
    except ValueError:
        refused.append(name)
    else:
        raise AssertionError('Accepted source defect: ' + name)
print(json.dumps(dict(passed=True, exact_source_reuse=True, negative_controls=refused,
    GPU_used=False, performance_measured=False)))
