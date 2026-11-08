# SPDX-License-Identifier: MIT
"""Read the active original Mini trajectory; never start, retry or alter a task."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys


H = Path(__file__).resolve().parent
R = H.parents[1]
PLAN_SHA = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
AUDIT = R / 'tools/qualification/mini_trajectory_audit.py'
PERIOD = R / 'tools/qualification/mini_periodic_fingerprints.py'
plan_raw = (H / 'window-plan.json').read_bytes()
assert hashlib.sha256(plan_raw).hexdigest() == PLAN_SHA
plan = json.loads(plan_raw)
assert plan['label'] == H.name
source = AUDIT.read_text() + '\n' + PERIOD.read_text() + '\n' + r'''
import time, urllib.request
from pathlib import Path
P = FROZEN_PLAN
EXPECTED = EXPECTED_SHA
base = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / P['label']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == P['boot_id']
assert hashlib.sha256((base / 'plan.json').read_bytes()).hexdigest() == EXPECTED

def native(path):
    assert not path.is_symlink() and path.resolve().is_relative_to(base.resolve())
    assert path.stat().st_size <= 32 * 1024**2
    for attempt in range(3):
        raw = path.read_bytes()
        assert len(raw) <= 32 * 1024**2
        try:
            return json.loads(raw), hashlib.sha256(raw).hexdigest()
        except json.JSONDecodeError:
            if attempt == 2:
                raise
            time.sleep(.1)

def identity(pid, start):
    values = Path('/proc', str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()
    assert values[0] not in ('Z', 'X') and int(values[19]) == start
    return dict(pid=pid, start_ticks=start, group=int(values[2]))

admission, admission_sha = native(base / 'admission.json')
assert admission['plan_sha256'] == EXPECTED
keeper = identity(admission['supervisor_pid'], admission['supervisor_start_ticks'])
session, session_sha = native(base / 'q2/session.json')
server = session['server']
server_live = identity(server['pid'], server['start_ticks'])
command=session['commands'][-1]
assert command['name'].startswith('runner-')and command['name'][7:].isdigit(),'No original Mini task command active'
assert 'actual_exit_code'not in command and session['state']==command['name'].upper(),'Task observation crossed a command boundary'
index=int(command['name'][7:])-1
assert 0<=index<len(P['evaluation']['jobs'])and len(session['task_results'])==index
job=P['evaluation']['jobs'][index]
assert command['argv'][command['argv'].index('--task')+1]==job['task']
runner_live=identity(command['identity']['pid'],command['identity']['start_ticks'])

assert len(Path(job['job_name']).parts) == 1 and Path(job['job_name']).name not in ('.', '..')
root = base / 'q2/benchmark/jobs' / job['job_name']
assert root.resolve().is_relative_to(base.resolve())
paths = list(root.glob('*__*/agent/trajectory.json'))
assert len(paths) <= 1
out = dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    label=P['label'], plan_sha256=EXPECTED, task=job['task'], keeper=keeper,
    server=server_live, original_session_state=session['state'],
    admission_sha256=admission_sha, session_snapshot_sha256=session_sha,
    new_task=False, new_model_request=False, GPU_work_started=False,
    original_harness_modified=False, future_grant=False)
if not paths:
    out['state'] = 'NATIVE_TRAJECTORY_NOT_YET_PUBLISHED'
else:
    trajectory, digest = native(paths[0])
    out.update(state='ORIGINAL_TRAJECTORY_SNAPSHOT', native_trajectory_sha256=digest,
        native_trajectory_bytes=paths[0].stat().st_size,
        trajectory=summarize(trajectory), live_partial_observation=True)
    keys=[]
    for step in trajectory['steps']:
        if step['source']!='agent':continue
        actions=[fingerprint(dict(function=call.get('function_name'),arguments=call['arguments']))
                 for call in(step.get('tool_calls')or[])]
        feedback=[row['content']for row in(step.get('observation')or{}).get('results',[])]
        keys.append(fingerprint(dict(message=step.get('message'),actions=actions,feedback=feedback)))
    counts=collections.Counter(keys)
    seen=out['trajectory']['exact_message_action_observation_roundtrips']
    assert seen['total']==len(keys)and seen['distinct']==len(counts)
    assert seen['most_frequent']==[dict(sha256=k,count=v)for k,v in counts.most_common(5)]
    longest=run=0;previous=None
    for key in keys:
        run=run+1 if key==previous else 1
        longest=max(longest,run);previous=key
    assert longest==seen['longest_consecutive']
    out['periodic_roundtrips']=periodic_runs(keys)
    out['roundtrip_normalization_invariants_passed']=True

before_path = base / 'q2' / (job['task'] + '-before.json')
before, before_sha = native(before_path)
with urllib.request.urlopen(P['management_endpoint'] + '/actuator/llm', timeout=5) as response:
    raw = response.read(4 * 1024**2 + 1)
    assert len(raw) <= 4 * 1024**2
    after = json.loads(raw)
assert after['backend']['mtp'] is True
out['task_before_sha256'] = before_sha
out['telemetry_snapshot_sha256'] = hashlib.sha256(raw).hexdigest()
out['telemetry_not_a_task_verdict'] = True
out['task_counter_deltas'] = {}
for owner, keys in dict(scheduler=['completed','cancelled','failed','output_validation_errors','reasoning_tokens'],
    token_loops=['episodes','detected_jobs','stopped_jobs','reasoning_episodes','answer_episodes'],
    completions=['retired_jobs','empty_open','empty_closed','empty_no_reasoning','whitespace_only']).items():
    values = {}
    for key in keys:
        a, b = before[owner][key], after[owner][key]
        assert type(a) is type(b) is int and 0 <= a <= b
        values[key] = b - a
    out['task_counter_deltas'][owner] = values
later,later_sha=native(base/'q2/session.json')
assert later['state']==session['state']and later['commands'][-1]['name']==command['name']and 'actual_exit_code'not in later['commands'][-1],'Task changed during observation; no cross-task counters reported'
out['active_original_runner']=runner_live
out['original_task_index']=index
out['end_session_snapshot_sha256']=later_sha
paths=list(root.glob('*__*/result.json'))
assert len(paths)<=1
out['native_result_file_present']=bool(paths)
if paths:
 partial,partial_sha=native(paths[0])
 out['native_result_sha256']=partial_sha
 out['native_result_finished']=bool(partial.get('finished_at'))
 out['native_phase_markers']={}
 for key,value in partial.items():
  if isinstance(value,dict)and 'started_at'in value and 'finished_at'in value:
   out['native_phase_markers'][key]=dict(started=bool(value['started_at']),finished=bool(value['finished_at']))
out['task_verdict_inferred'] = False
print(json.dumps(out))
'''
source = source.replace('FROZEN_PLAN', repr(plan)).replace('EXPECTED_SHA', repr(PLAN_SHA))
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
record = dict(actual_exit_code=result.returncode, read_only=True,
              audit_source_sha256=hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
              periodicity_source_sha256=hashlib.sha256(PERIOD.read_bytes()).hexdigest(),
              observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
              stdout=result.stdout.decode(errors='replace'), stderr=result.stderr.decode(errors='replace'))
if result.returncode == 0:
    record['observation'] = json.loads(result.stdout)
path = H / ('active-periodic-task-audit-' + stamp + '.json')
path.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record.get('observation', record), indent=2))
raise SystemExit(result.returncode)
