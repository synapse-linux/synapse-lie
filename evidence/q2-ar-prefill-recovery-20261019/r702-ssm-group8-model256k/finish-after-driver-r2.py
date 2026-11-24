# SPDX-License-Identifier: MIT
"""Wait for the existing R702 driver, then collect and verify CPU-only results."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

H = Path(__file__).resolve().parent
R = H.parents[2]
PLAN = '2bd471df6bbf9c484ce919916fd0bb5aea5554d5f1d918c516afe0b2ce8d51d6'
PID = 2821121
START = 51267998
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())

def own_worktree():
    root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=R, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=R, text=True).strip()
    assert Path(root) == R and branch == 'feature/core-owner-phase4-integration'

def main():
    assert sha(H / 'window-plan.json') == PLAN
    p = read(H / 'window-plan.json')
    assert p['label'] == 'lie-ssm-group8-model256k-20261101-r702'
    assert sha(H / 'drive-window.py') == p['local_driver_sha256']
    assert all(os.environ.get(k) == '-1' for k in ['ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    own_worktree()
    order_proof = read(H / 'completion-order-checks.json')
    assert order_proof['passed'] and order_proof['corrected_worker_sha256'] == sha(Path(__file__))
    assert all(sha(H / name) == want for name, want in order_proof['sources_sha256'].items())
    stages = [
        ('collect.py', 'completion-r2-collection-thermal', 1200),
        ('replay.py', 'completion-r2-replay-thermal', 600),
        ('analyze-result.py', 'completion-r2-analysis-thermal', 300),
        ('context-orders.py', 'completion-r2-orders-thermal', 180),
        ('per-call-attribution.py', 'completion-r2-attribution-thermal', 300),
        ('publish-result.py', 'completion-r2-publication-thermal', 180),
        ('verify-result.py', 'completion-r2-publication-verification-thermal', 300),
        ('re-attribute.py', 'completion-r2-family-attribution-thermal', 300),
    ]
    sources = {name: sha(H / name) for name, _, _ in stages}
    sources['drive-window.py'] = p['local_driver_sha256']
    sources['publish-result.py'] = read(H / 'postprocessing-decision-checks.json')['tested_source_sha256']
    assert all(sha(H / name) == want for name, want in sources.items())
    spec = importlib.util.spec_from_file_location('R702_retained_supervisor', H / 'drive-window.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    actual = H / 'actual-window-driver-result.json'
    if not actual.exists():
        assert driver.proc_start(PID) == START, 'Original launcher identity is not live'
        proc = Path('/proc') / str(PID)
        assert proc.stat().st_uid == os.getuid()
        assert str(H / 'launch-window.py').encode() in (proc / 'cmdline').read_bytes()
    if sys.argv[1:] == ['--check-only']:
        print(json.dumps(dict(passed=True, original_driver_observed=True,
            new_GPU_work=False, new_model_requests=0, post_release_stages=len(stages))))
        return 0
    assert not sys.argv[1:]
    withdrawal = read(H / 'completion-first-withdrawal.json')
    assert withdrawal['owned_CPU_worker_retired_before_any_completion_stage']
    assert not driver.proc_start(withdrawal['pid'])
    assert not (H / 'completion-stage-results.json').exists()
    with (H / 'completion-r2-start.json').open('x') as stream:
        stream.write(json.dumps(dict(plan_sha256=PLAN, pid=os.getpid(),
            start_ticks=driver.proc_start(os.getpid()), sources_sha256=sources,
            original_launcher_pid=PID, original_launcher_start=START,
            original_model_will_not_be_restarted=True, GPU_visibility='masked',
            no_future_grant=True), indent=2) + '\n')
    started = time.monotonic()
    missing_since = None
    next_beat = started
    while not actual.exists():
        now = time.monotonic()
        identity = driver.proc_start(PID)
        if identity is None:
            missing_since = missing_since if missing_since is not None else now
            if now - missing_since > 20:
                raise RuntimeError('Original launcher absent without terminal result; inspect keeper, never restart')
        else:
            assert identity == START, 'Original launcher PID was reused'
            missing_since = None
        if now - started > p['whole_seconds'] + 900:
            raise TimeoutError('Bounded wait for original driver expired; no model restart')
        if now >= next_beat:
            print(json.dumps(dict(event='waiting_original_driver', original_pid=PID,
                exact_identity_live=identity == START, wait_elapsed_s=round(now-started, 3))), flush=True)
            next_beat = now + 30
        time.sleep(5)
    result = read(actual)
    assert not driver.proc_start(PID), 'Driver result appeared before original launcher retired'
    assert sha(H / 'window-plan.json') == PLAN
    assert all(sha(H / name) == want for name, want in sources.items())
    own_worktree()
    completed = []
    for index, (script, directory, timeout) in enumerate(stages):
        # Collection preserves a failed workload too, but failed experiments
        # must not reach successful-review replay or result publication.
        if index and result['actual_child_exit_code'] != 0:
            break
        own_worktree()
        argv = ['nice', '-n', '10', sys.executable, '-B', str(R / 'tools/thermal-run.py'),
                '--output', str(H / directory), '--timeout', str(timeout), '--limit-c', '98',
                '--', sys.executable, '-B', str(H / script)]
        status = driver.supervise(argv, 'completion-r2-' + script.removesuffix('.py'), timeout + 60)
        completed.append(dict(script=script, actual_exit_code=status['actual_child_exit_code'],
                              timeout=status['timeout'], error=status['error']))
        (H / 'completion-r2-stage-results.json').write_text(json.dumps(completed, indent=2) + '\n')
        expected = 0 if result['actual_child_exit_code'] == 0 else 1
        assert status['actual_child_exit_code'] == expected and not status['timeout'] and status['error'] is None
    success = result['actual_child_exit_code'] == 0
    if success:
        assert len(completed) == len(stages) and read(H / 'publication-verification.json')['passed']
    else:
        assert read(H / 'verification.json')['external_passed'], 'Failed workload release still requires verification'
    out = dict(passed=success, original_driver_exit=result['actual_child_exit_code'],
        plan_sha256=PLAN, post_release_CPU_stages=completed, new_model_requests=0,
        GPU_work_restarted=False, no_new_GPU_work=True, future_grant=False)
    (H / 'completion-r2-result.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out), flush=True)
    return 0 if success else 1

if __name__ == '__main__':
    try:
        code = main()
    except BaseException as exc:
        (H / 'completion-r2-error.json').write_text(json.dumps(dict(error=repr(exc),
            traceback=traceback.format_exc(), no_model_restart=True,
            no_new_GPU_work=True, future_grant=False), indent=2) + '\n')
        raise
    raise SystemExit(code)
