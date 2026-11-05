# SPDX-License-Identifier: MIT
"""Run the exact sanitizer binaries outside sandbox ptrace; preserve first failure."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[3]
home = Path(__file__).resolve().parent
output = home / 'host-sanitized-replay'
output.mkdir(exist_ok=False)
build = root / 'build/q8-subwave-pairs-host-r736-sanitized'
prior = json.loads((home / 'host-sanitized/result.json').read_text())
assert not prior['passed'] and prior['steps'][-1]['exit_code'] == -6
assert 'LeakSanitizer does not work under ptrace' in (home / 'host-sanitized/run-c17-headers.log').read_text()
assert all(hashlib.sha256((root / p).read_bytes()).hexdigest() == sha
           for p, sha in prior['source_sha256'].items())
env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
           UBSAN_OPTIONS='halt_on_error=1', HIP_VISIBLE_DEVICES='-1',
           ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
steps = []
for name in ('map-c17', 'mapping-and-entry-cxx20'):
    binary = build / name
    before = hashlib.sha256(binary.read_bytes()).hexdigest()
    result = subprocess.run([str(binary)], cwd=root, env=env, capture_output=True, check=False)
    (output / (name + '.stdout.log')).write_bytes(result.stdout)
    (output / (name + '.stderr.log')).write_bytes(result.stderr)
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == before
    steps.append(dict(binary=str(binary.relative_to(root)), sha256=before, exit_code=result.returncode))
    print(json.dumps(steps[-1]), flush=True)
report = dict(passed=all(s['exit_code'] == 0 for s in steps), steps=steps,
              source_sha256=prior['source_sha256'],
              original_sandbox_failure_retained=True, numerical_recompilation=False,
              ASan=True, UBSan=True, LSan=True, leak_detection_disabled=False,
              CPU_only=True, GPU_used=False, performance_measured=False)
(output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
raise SystemExit(0 if report['passed'] else 1)
