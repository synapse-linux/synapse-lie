# SPDX-License-Identifier: MIT
"""No-child CPU controls for the identity/terminal-receipt gate."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('post_exit_gate', H / 'finish-post-exit.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
expected = dict(pid=321, start_ticks=456)
current = dict(expected, state='S')
done = dict(identity=expected, actual_child_exit_code=0, timeout=False, error=None)
assert m.driver_state(expected, None, current) == 'active'
assert m.driver_state(expected, None, None) == 'await_receipt'
assert m.driver_state(expected, None, dict(current, state='Z')) == 'await_receipt'
assert m.driver_state(expected, done, None) == 'terminal_success'
for key, value in [('actual_child_exit_code', 1), ('actual_child_exit_code', -15), ('timeout', True), ('error', 'failure')]:
    q = copy.deepcopy(done); q[key] = value
    assert m.driver_state(expected, q, None) == 'terminal_failure'
refused = []
for kind in ['wrong-current-pid', 'reused-current-pid', 'wrong-receipt-pid', 'wrong-receipt-start',
             'boolean-exit', 'string-exit', 'integer-timeout', 'missing-identity', 'boolean-identity', 'extra-identity-key']:
    q = copy.deepcopy(done)
    live = copy.deepcopy(current)
    if kind == 'wrong-current-pid': live['pid'] += 1; q = None
    elif kind == 'reused-current-pid': live['start_ticks'] += 1; q = None
    elif kind == 'wrong-receipt-pid': q['identity']['pid'] += 1
    elif kind == 'wrong-receipt-start': q['identity']['start_ticks'] += 1
    elif kind == 'boolean-exit': q['actual_child_exit_code'] = False
    elif kind == 'string-exit': q['actual_child_exit_code'] = '0'
    elif kind == 'integer-timeout': q['timeout'] = 0
    elif kind == 'missing-identity': del q['identity']
    elif kind == 'boolean-identity': q['identity']['pid'] = True
    elif kind == 'extra-identity-key': q['identity']['other'] = 1
    try:
        m.driver_state(expected, q, live)
    except (AssertionError, KeyError):
        refused.append(kind)
    else:
        raise AssertionError('Invalid existing-driver evidence accepted: ' + kind)
record = dict(passed=True, CPU_only=True, children_spawned=0, GPU_work=False,
    active_missing_zombie_and_terminal_cases_checked=True, all_real_failure_exits_preserved=True,
    identity_corruptions_refused=refused, source_sha256=hashlib.sha256((H / 'finish-post-exit.py').read_bytes()).hexdigest())
(H / 'post-exit-CPU-controls.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
