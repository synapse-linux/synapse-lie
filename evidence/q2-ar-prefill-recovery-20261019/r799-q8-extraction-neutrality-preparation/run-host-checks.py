# SPDX-License-Identifier: MIT
"""CPU-only direct execution; no CMake/HIP build or GPU qualification claim."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
if len(sys.argv) != 2:
    raise SystemExit('Expected a new result directory')
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False)
q = ROOT / 'tools/qualification'
native = H.parent / 'r784-attention-uniform-keys-normal-build-r3/local-audit-images-captured/co02.hsaco'
custody = H.parent / 'r797-q8-native-command-custody/actual-command-audit.json'
original_inputs = json.loads(custody.read_bytes())['input_sha256']
objects = [ROOT / name for name in original_inputs if name.endswith('/vector.hip.o')]
assert len(objects) == 1
commands = [
    [sys.executable, '-B', str(q / 'test-amdgpu-function-isa.py')],
    [sys.executable, '-B', str(q / 'test-q8-generic-cu-images.py'), str(native), str(objects[0])],
    [sys.executable, '-B', str(q / 'test-q8-native-vector-custody.py'), str(custody)],
    [sys.executable, '-B', str(q / 'test-q8-generic-cu-compile.py'), str(custody)],
]
rows = []
for index, command in enumerate(commands):
    run = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=90)
    log = out / f'{index + 1:02d}.log'
    log.write_bytes(run.stdout + run.stderr)
    row = dict(argv=command, actual_exit_code=run.returncode, log=str(log),
               log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
    rows.append(row)
    print(json.dumps(row), flush=True)
report = dict(passed=all(row['actual_exit_code'] == 0 for row in rows),
              commands=rows, GPU_used=False, new_HIP_compile=False,
              actual_CMake_or_CTest_execution=False)
(out / 'checks.json').write_text(json.dumps(report, indent=2) + '\n')
raise SystemExit(0 if report['passed'] else 1)
