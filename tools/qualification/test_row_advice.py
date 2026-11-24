# SPDX-License-Identifier: MIT
"""Qualify the actual private-descriptor creation witness without model/GPU."""
import json
import os
import subprocess
import sys

exe, policy = sys.argv[1:]
env = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
           CUDA_VISIBLE_DEVICES='-1')
result = subprocess.run([exe], env=env, text=True, capture_output=True, timeout=20)
print(result.stdout, end='')
print(result.stderr, end='', file=sys.stderr)
assert result.returncode == 0, result.returncode
rows = [json.loads(line) for line in result.stderr.splitlines() if line.startswith('{')]
assert len(rows) == 1
row = rows[0]
assert row['valid'] and row['status'] == row['info_status'] == row['advice_result'] == 0
assert row['random_calls'] == int(policy) and not row['direct'] and row['readers'] == 2
assert row['device'] > 0 and row['inode'] > 0
