# SPDX-License-Identifier: MIT
import os
import subprocess
import sys
from service import service

for enabled in (False, True):
    result = subprocess.run([sys.argv[1]], capture_output=True, text=True,
                            env=dict(os.environ, G01_PLE_BATCH_HINT=str(int(enabled))))
    if result.returncode:
        print(result.stderr[-2000:], file=sys.stderr)
        sys.exit(result.returncode)
    lines = result.stderr.splitlines()
    prompt = list(range(1027))
    data = service(lines, prompt, enabled)
    assert data['pp']['advised'] == 898*enabled and data['tg']['advised'] == 0
    for data, rows, flag in [(lines, prompt, not enabled), (lines, prompt[::-1], enabled),
                             (lines[0:1]+lines[2:], prompt, enabled)]:
        try:
            service(data, rows, flag)
        except ValueError:
            continue
        raise AssertionError('missing or wrong service record accepted')
print('Both arms checked with a partial batch, duplicates and two subsequent requests')
