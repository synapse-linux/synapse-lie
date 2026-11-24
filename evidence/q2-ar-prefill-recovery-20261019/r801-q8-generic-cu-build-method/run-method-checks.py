# SPDX-License-Identifier: MIT
"""Run local coordination/review/owned-retirement controls, never the launcher."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
rows = []
for name in ['test-build-method.py', 'test-review-contracts.py', 'test-owned-retirement.py']:
    argv = [sys.executable, '-B', str(H / name)]
    result = subprocess.run(argv, capture_output=True, timeout=90)
    out, err = H / (name + '.stdout'), H / (name + '.stderr')
    out.write_bytes(result.stdout);err.write_bytes(result.stderr)
    row = dict(argv=argv, actual_exit_code=result.returncode, stdout_path=str(out), stderr_path=str(err),
        stdout_sha256=hashlib.sha256(out.read_bytes()).hexdigest(), stderr_sha256=hashlib.sha256(err.read_bytes()).hexdigest())
    rows.append(row)
    print(json.dumps(dict(name=name, actual_exit_code=result.returncode)), flush=True)
report = dict(passed=all(r['actual_exit_code'] == 0 for r in rows), commands=rows,
    CPU_only=True, actual_admission=False, remote_stage=False, actual_HIP_build_review_passed=False,
    actual_HIP_compile=False, GPU_used=False, future_grant=False)
with (H / 'method-controls.json').open('x') as output:
    json.dump(report, output, indent=2);output.write('\n')
raise SystemExit(0 if report['passed'] else 1)
