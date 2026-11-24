# SPDX-License-Identifier: MIT
"""Exercise exact retained retirement helpers on a new owned CPU group only."""
import importlib.util
import json
import os
from pathlib import Path
import select
import subprocess
import sys

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('keeper', H / 'build-controller.py')
keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
helpers = keeper.helpers()
source = '''import json,signal,subprocess,sys,time
child=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(30)'])
def close(signum,frame):
 child.terminate()
 child.wait(timeout=3)
 raise SystemExit(0)
signal.signal(signal.SIGTERM,close)
print(json.dumps(dict(child=child.pid)),flush=True)
time.sleep(30)
'''
process = subprocess.Popen([sys.executable, '-B', '-c', source], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, start_new_session=True)
observed = []
try:
    assert process.pid > 1 and process.pid != os.getpgrp()
    assert select.select([process.stdout], [], [], 5)[0], 'Owned CPU child readiness expired'
    child = json.loads(process.stdout.readline())['child']
    for pid in [process.pid, child]:
        start, group = helpers.proc_start(pid), helpers.proc_group(pid)
        assert start is not None and group == process.pid
        observed.append(dict(pid=pid, start_ticks=start, group=group))
    assert set(helpers.group_members(process.pid)) == {process.pid, child}
    helpers.retire_group(process.pid)
    code = process.wait(timeout=5)
    assert code == 0 and not helpers.group_members(process.pid)
    assert all(helpers.proc_start(row['pid']) != row['start_ticks'] for row in observed)
finally:
    if process.poll() is None:
        helpers.retire_group(process.pid)
        process.wait(timeout=5)
    stdout, stderr = process.communicate(timeout=5)
report = dict(passed=True, CPU_only=True, new_owned_CPU_identities=observed,
    actual_parent_exit_code=code, actual_remaining_group_members=helpers.group_members(process.pid),
    exact_retained_helpers_executed=True, own_child_reaped_before_parent_exit=True,
    foreign_processes_signalled=False, stdout=stdout, stderr=stderr,
    GPU_used=False, model_inference=False, future_grant=False)
with (H / 'owned-retirement-check.json').open('x') as output:
    json.dump(report, output, indent=2);output.write('\n')
print(json.dumps(report))
