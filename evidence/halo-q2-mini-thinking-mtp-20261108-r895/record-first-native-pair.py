# SPDX-License-Identifier: MIT
"""Record one actual native pair; never create the final19-task comparison."""
import hashlib
import json
from pathlib import Path
import sys

HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
sys.path.insert(0,str(ROOT/'tools/qualification'))
import mini_thinking_comparison as comparison

OFF=HOME.parent/'halo-q2-mini-nothink-mtp-20261108-r893'
FIRST=HOME.parent/'halo-q2-mini-nothink-mtp-20261108-r891'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
off=comparison.original.prepare(OFF)
assert off==json.loads((OFF/'combined-native-results.json').read_bytes())
comparison.same_scored_setup(json.loads((FIRST/'window-plan.json').read_bytes()),
                             json.loads((HOME/'window-plan.json').read_bytes()))
raw=(HOME/'completed-task-1-phase-timing-qualified-audit.json').read_bytes()
read=json.loads(raw);assert read['actual_exit_code']==0
on=read['observation'];before=off['tasks'][0]
assert before['task']==on['task']=='break-filter-js-from-html'
assert before['passed']is False and before['exception_type']=='AgentTimeoutError'
assert on['native_passed']is True and on['original_reward']=={'reward':1.0}and on['exception_type']is None
assert on['original_CLI_exit_code']==0 and on['reasoning_tokens']>0
assert on['mtp']['mtp_drafted_tokens']>0 and on['executor_outcome']['allowed_to_continue']is True
assert not on['complete_window_collected'] and on['final_independent_window_review_pending']
assert not (HOME/'thinking-off-vs-on.json').exists()and not(HOME/'thinking-off-vs-on.csv').exists()
record=dict(schema='lie.original-mini-preliminary-native-task-pair.v1',
    scope='One original task pair; not complete ON retirement or final comparison',
    task=before['task'],same_scored_setup_checked=True,
    reference_report_sha256=sha(OFF/'combined-native-results.json'),
    actual_ON_task_read_sha256=hashlib.sha256(raw).hexdigest(),
    comparison_setup_reader_sha256=sha(Path(comparison.__file__)),
    off=dict(native_passed=False,exception_type=before['exception_type'],reward=before['reward'],
        task_wall_seconds=before['task_wall_seconds'],CLI_wall_seconds=before['command_wall_seconds'],
        native_result_sha256=before['native_receipt_sha256'],reasoning_tokens=before['reasoning_tokens']),
    on=dict(native_passed=True,exception_type=None,reward=1.0,
        task_wall_seconds=on['original_task_seconds'],CLI_wall_seconds=on['command_wall_seconds'],
        native_result_sha256=on['native_result_sha256'],reasoning_tokens=on['reasoning_tokens']),
    observed_fail_to_pass=True,original_OFF_failed_review_preserved=True,
    original_task_retried=False,ON_distinct_tasks_in_this_pair=1,required_ON_tasks=19,
    full_suite_or_causal_quality_gain_established=False,kernel_throughput_gain_claimed=False,
    final_comparison_published=False,new_model_request=False,new_GPU_work=False,future_grant=False)
with(HOME/'first-native-pair.json').open('x')as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(task=record['task'],OFF='AgentTimeoutError',ON='PASS',
    OFF_task_seconds=before['task_wall_seconds'],ON_task_seconds=on['original_task_seconds'],
    final_comparison_published=False,new_GPU_work=False)))
