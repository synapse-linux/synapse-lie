# SPDX-License-Identifier: MIT
"""Masked client identity and exact failed-CLI status; no GPU initialization."""
import json
import os
from pathlib import Path
import subprocess
import sys

assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
binary = Path(sys.argv[1])
info = subprocess.run([str(binary), '--build-info'], capture_output=True, check=True)
expected = dict(synthetic=True, model_inference=False, target='gfx1151', operator='q8-subwave-pairs',
    native_threads=64, candidate_threads=32, native_output_rows=1, candidate_output_rows=2,
    conditioning_replays=8, original_Q8_bytes=True)
if sys.argv[2:] == ['--weight-cache-hint']:
    expected.update(operator='q8-weight-cache-hint',candidate_threads=64,candidate_output_rows=1,
                    candidate_CU_mode=True,native_CU_mode=True,only_weight_code_scale_hints=True)
    expected.pop('original_Q8_bytes')
elif sys.argv[2:] == ['--cu-mode']:
    expected.update(operator='q8-cu-mode',candidate_threads=64,candidate_output_rows=1,candidate_CU_mode=True)
    expected.pop('original_Q8_bytes')
else:
    assert not sys.argv[2:]
assert json.loads(info.stdout) == expected and not info.stderr
bad = subprocess.run([str(binary), '--invalid-qualification-cli'], capture_output=True)
assert bad.returncode == 2 and not bad.stdout and not bad.stderr
print(json.dumps(dict(passed=True, GPU_used=False, exact_identity=True, invalid_CLI_exit_code=2)))
