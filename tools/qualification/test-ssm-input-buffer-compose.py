# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('input_compose',HERE/'ssm-input-buffer-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
raw=(HERE.parents[1]/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
body,p=m.compose(raw);assert p['reverse_projection_exact']and body!=raw
bad=[raw.replace(b'  uint4 a_codes[kAPer][2];',b'  uint4 moved_codes[kAPer][2];'),
 raw.replace(b'b_data[p][c] = src[c];',b'b_data[p][c] = changed[c];'),
 raw+b'\n  uint4 a_codes[kAPer][2];\n']
for data in bad:
 try:m.compose(data)
 except AssertionError:pass
 else:raise AssertionError('Changed/ambiguous canonical body accepted')
print('{"GPU_used":false,"reverse_projection_exact":true,"composition_negatives":3}')
