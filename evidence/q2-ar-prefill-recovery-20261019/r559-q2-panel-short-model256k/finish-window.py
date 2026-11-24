# SPDX-License-Identifier: MIT
"""Wait for this existing driver, then collect/replay/report without GPU work."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda path: json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def start_ticks(pid):
    try:
        return int(Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19])
    except FileNotFoundError:
        return None


plan = read(H/'window-plan.json')
want = (H/'window-plan.sha256').read_text().strip()
assert sha(H/'window-plan.json') == want
expected = dict(pid=821076, start_ticks=27479674)
driver_file = H/'actual-window-driver-result.json'
assert driver_file.exists() or start_ticks(expected['pid']) == expected['start_ticks']
assert not (H/'collected.tar.zst').exists(), 'Collection already started; do not restart'
steps = [('collection', 'collect.py', 240), ('replay', 'replay.py', 240),
         ('publication', 'publish-result.py', 120), ('attribution', 'attribute-result.py', 120)]
pins = {str(path): sha(path) for path in [Path(__file__), R/'tools/thermal-run.py',
    H/'external-check.py', *[H/script for _, script, _ in steps]]}
assert all(not (H/(name+'-thermal')).exists() for name, _, _ in steps)
start = dict(plan_sha256=want, existing_launcher=expected, postprocessor_pid=os.getpid(),
    source_sha256=pins, new_GPU_work=False, new_window=False, future_grant=False)
with (H/'postprocess-start.json').open('x') as stream:
    stream.write(json.dumps(start, indent=2)+'\n')
begin = time.monotonic()
completed, error, missing_since = [], None, None
try:
    while not driver_file.exists():
        assert time.monotonic()-begin < plan['whole_seconds']+900, 'Postprocessing wait bound'
        if start_ticks(expected['pid']) != expected['start_ticks']:
            if missing_since is None:
                missing_since = time.monotonic()
            assert time.monotonic()-missing_since < 30, 'Launcher gone without terminal receipt'
        elif missing_since is not None:
            raise RuntimeError('Launcher identity reappeared without terminal receipt')
        print(json.dumps(dict(event='waiting_for_existing_R559_driver',
            launcher_identity_live=start_ticks(expected['pid']) == expected['start_ticks'],
            elapsed_s=round(time.monotonic()-begin, 3))), flush=True)
        time.sleep(20)
    driver = read(driver_file)
    assert driver['identity'] == expected
    for name, script, timeout in steps:
        assert sha(H/'window-plan.json') == want
        assert all(sha(Path(path)) == digest for path, digest in pins.items())
        argv = [sys.executable, str(R/'tools/thermal-run.py'), '--output', str(H/(name+'-thermal')),
            '--timeout', str(timeout), '--limit-c', '98', '--', 'nice', '-n', '10',
            sys.executable, '-B', str(H/script)]
        print(json.dumps(dict(event='postprocess_step_started', step=name, GPU_used=False)), flush=True)
        with (H/('postprocess-'+name+'.log')).open('xb') as log:
            result = subprocess.run(argv, cwd=R, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        completed.append(dict(step=name, actual_exit_code=result.returncode))
        print(json.dumps(dict(event='postprocess_step_finished', **completed[-1])), flush=True)
        assert result.returncode == 0, name+' failed; retained exact failure, no retry'
        if name == 'collection':
            assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
except BaseException as exc:
    error = repr(exc)
result = dict(passed=error is None and len(completed) == len(steps), error=error,
    plan_sha256=want, steps=completed, elapsed_s=time.monotonic()-begin,
    new_GPU_work=False, new_window=False, normal_product_admitted=False, future_grant=False)
with (H/'postprocess-result.json').open('x') as stream:
    stream.write(json.dumps(result, indent=2)+'\n')
print(json.dumps(result), flush=True)
raise SystemExit(0 if result['passed'] else 1)
