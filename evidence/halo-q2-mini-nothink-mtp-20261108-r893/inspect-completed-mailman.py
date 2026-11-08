# SPDX-License-Identifier: MIT
"""Verify completed mailman and cross-turn recurrence without model requests."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
PLAN_SHA='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw=(H/'window-plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==PLAN_SHA
plan=json.loads(raw)
source=('# SPDX-License-Identifier: MIT\n"""Counts and fingerprints from native Mini trajectories, without exporting text.\n\nExact repeated actions are observations, not proof of an unproductive loop.\nReported zero-usage steps are not counted as neural malformed responses.\n"""\nimport collections\nimport datetime\nimport hashlib\nimport json\nimport re\n\n\ndef fingerprint(value):\n    raw = json.dumps(value, sort_keys=True, separators=(\',\', \':\'), ensure_ascii=True).encode()\n    return hashlib.sha256(raw).hexdigest()\n\n\ndef summarize(trajectory):\n    if not isinstance(trajectory, dict) or not isinstance(trajectory.get(\'steps\'), list):\n        raise ValueError(\'Native trajectory steps missing\')\n    if not trajectory[\'steps\'] or len(trajectory[\'steps\']) > 100000:\n        raise ValueError(\'Empty or excessive native trajectory\')\n    agent, tools, messages, action_keys, feedback_keys, roundtrip_keys = [], [], [], [], [], []\n    sources = collections.Counter()\n    programs, markers = collections.Counter(), collections.Counter()\n    patterns = {name: re.compile(pattern, re.I) for name, pattern in {\n        \'assertion_marker\': r\'AssertionError\', \'traceback_marker\': r\'Traceback \\(most recent call last\\)\',\n        \'syntax_error_marker\': r\'SyntaxError\', \'JSON_error_marker\': r\'JSONDecodeError\',\n        \'missing_file_marker\': r\'FileNotFoundError|No such file or directory\',\n        \'connection_refused_marker\': r\'ConnectionRefusedError|connection refused\',\n        \'timeout_marker\': r\'TimeoutError|timed out\',\n        \'tmux_absent_marker\': r\'no server running on /tmp/tmux\'}.items()}\n    observation_steps = 0\n    prompt_tokens = completion_tokens = zero_usage = waiting = 0\n    for step in trajectory[\'steps\']:\n        if not isinstance(step, dict) or not isinstance(step.get(\'source\'), str):\n            raise ValueError(\'Invalid native step\')\n        # Unknown source labels are fingerprints, not arbitrary exported text.\n        sources[step[\'source\'] if step[\'source\'] in (\'system\', \'user\', \'agent\')\n                else \'other\'] += 1\n        if step[\'source\'] != \'agent\':\n            continue\n        metrics = step.get(\'metrics\')\n        if not isinstance(metrics, dict):\n            raise ValueError(\'Agent step metrics missing\')\n        for name in (\'prompt_tokens\', \'completion_tokens\'):\n            if type(metrics.get(name)) is not int or metrics[name] < 0:\n                raise ValueError(\'Invalid native token counter\')\n        prompt_tokens += metrics[\'prompt_tokens\']\n        completion_tokens += metrics[\'completion_tokens\']\n        zero_usage += metrics[\'prompt_tokens\'] == metrics[\'completion_tokens\'] == 0\n        messages.append(fingerprint(step.get(\'message\')))\n        calls = step.get(\'tool_calls\', [])\n        if calls is None:\n            calls = []\n        if not isinstance(calls, list):\n            raise ValueError(\'Invalid native tool call list\')\n        turn_actions = []\n        for call in calls:\n            if not isinstance(call, dict) or not isinstance(call.get(\'arguments\'), dict):\n                raise ValueError(\'Invalid native tool arguments\')\n            args = call[\'arguments\']\n            key = fingerprint(dict(function=call.get(\'function_name\'), arguments=args))\n            tools.append(key)\n            turn_actions.append(key)\n            if call.get(\'function_name\') == \'bash_command\':\n                text = args.get(\'keystrokes\')\n                if not isinstance(text, str):\n                    raise ValueError(\'Invalid native terminal keystrokes\')\n                waiting += not text.strip()\n                first = text.lstrip().split(None, 1)[0] if text.strip() else \'EMPTY_WAIT\'\n                programs[first if first in (\'python\', \'python3\', \'node\', \'cat\', \'ls\', \'pwd\',\n                    \'grep\', \'sed\', \'curl\', \'echo\', \'printf\', \'bash\', \'sh\', \'pytest\', \'npm\',\n                    \'git\', \'find\', \'head\', \'tail\', \'sleep\', \'EMPTY_WAIT\') else \'OTHER\'] += 1\n        action_keys.append(fingerprint(turn_actions))\n        observation = step.get(\'observation\')\n        contents = []\n        if observation is not None:\n            if not isinstance(observation, dict) or not isinstance(observation.get(\'results\'), list):\n                raise ValueError(\'Invalid native observation\')\n            observation_steps += 1\n            for result in observation[\'results\']:\n                if not isinstance(result, dict) or \'content\' not in result:\n                    raise ValueError(\'Native observation content missing\')\n                contents.append(result[\'content\'])\n            text = json.dumps(contents, ensure_ascii=True)\n            for name, pattern in patterns.items():\n                markers[name] += len(pattern.findall(text))\n        feedback_keys.append(fingerprint(contents))\n        roundtrip_keys.append(fingerprint(dict(message=step.get(\'message\'),\n                                              actions=turn_actions, feedback=contents)))\n        agent.append(step)\n    if not agent:\n        raise ValueError(\'No native agent steps\')\n\n    def repeated(keys):\n        counts = collections.Counter(keys)\n        longest = run = 0\n        previous = None\n        for key in keys:\n            run = run + 1 if key == previous else 1\n            longest = max(longest, run)\n            previous = key\n        return dict(total=len(keys), distinct=len(counts),\n                    occurrences_beyond_first=sum(value - 1 for value in counts.values()),\n                    maximum_count=max(counts.values(), default=0),\n                    longest_consecutive=longest,\n                    most_frequent=[dict(sha256=key, count=value)\n                                   for key, value in counts.most_common(5)])\n\n    def timestamp(step):\n        value = step.get(\'timestamp\')\n        if value is None:\n            return None\n        if not isinstance(value, str) or len(value) > 64:\n            raise ValueError(\'Invalid native timestamp\')\n        return datetime.datetime.fromisoformat(value).isoformat()\n\n    return dict(schema=\'lie.native-mini-trajectory-counts.v1\',\n                native_steps=len(trajectory[\'steps\']), sources=dict(sources),\n                agent_steps=len(agent), prompt_tokens_accounted=prompt_tokens,\n                completion_tokens_accounted=completion_tokens, zero_usage_agent_steps=zero_usage,\n                terminal_empty_wait_calls=waiting, exact_messages=repeated(messages),\n                exact_tool_calls=repeated(tools), exact_turn_action_lists=repeated(action_keys),\n                steps_with_observations=observation_steps,\n                exact_observation_content_lists=repeated(feedback_keys),\n                exact_message_action_observation_roundtrips=repeated(roundtrip_keys),\n                terminal_program_categories=dict(programs), observation_text_marker_occurrences=dict(markers),\n                observation_markers_are_not_distinct_exceptions=True,\n                first_agent_timestamp=timestamp(agent[0]),\n                last_agent_timestamp=timestamp(agent[-1]),\n                exports_raw_text=False, task_verdict_inferred=False,\n                unproductive_loop_proven=False, GPU_numerics_assessed=False)\n\n# SPDX-License-Identifier: MIT\n"""Bounded periodicity counts over fingerprints; never stop an agent or export text."""\nimport hashlib\nimport json\nimport re\n\n\ndef periodic_runs(keys, max_period=32, minimum_cycles=3):\n    if not isinstance(keys,list) or not keys or len(keys)>100000:\n        raise ValueError(\'Missing or excessive fingerprint sequence\')\n    if type(max_period)is not int or not 1<=max_period<=64:\n        raise ValueError(\'Invalid maximum period\')\n    if type(minimum_cycles)is not int or not 2<=minimum_cycles<=100000:\n        raise ValueError(\'Invalid minimum cycles\')\n    if any(type(k)is not str or re.fullmatch(r\'[0-9a-f]{64}\',k)is None for k in keys):\n        raise ValueError(\'Expected SHA256 fingerprints, not raw text\')\n    candidates=[]\n    for period in range(1,min(max_period,len(keys)//minimum_cycles)+1):\n        run=0;best=None\n        for index in range(period,len(keys)):\n            run=run+1 if keys[index]==keys[index-period] else 0\n            span=run+period\n            if span//period<minimum_cycles:\n                continue\n            start=index-span+1\n            if best is None or span>best[\'span_turns\']:\n                pattern=keys[start:start+period]\n                best=dict(period_turns=period,start_agent_index=start,end_agent_index_exclusive=index+1,\n                    span_turns=span,complete_cycles=span//period,partial_final_cycle_turns=span%period,\n                    pattern_sha256=hashlib.sha256(json.dumps(pattern,separators=(\',\',\':\')).encode()).hexdigest())\n        if best is not None:candidates.append(best)\n    candidates.sort(key=lambda row:(-row[\'span_turns\'],row[\'period_turns\'],row[\'start_agent_index\']))\n    return dict(schema=\'lie.native-fingerprint-periods.v1\',agent_turns=len(keys),max_period=max_period,\n        minimum_complete_cycles=minimum_cycles,strongest_observed_period=candidates[0]if candidates else None,\n        per_period_longest=candidates,raw_text_exported=False,unproductive_loop_cause_proven=False,\n        task_verdict_inferred=False,agent_or_model_modified=False)\n\n'+r'''import datetime,hashlib,importlib.util,json
from pathlib import Path
p=PLAN;wanted=EXPECTED
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
def read(q):
 assert q.is_file()and not q.is_symlink()and q.stat().st_size<=32*1024**2
 return json.loads(q.read_bytes())
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha(base/'plan.json')==wanted
tail=json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==p['label']and tail['event']=='window_admit'
admission=read(base/'admission.json')
stat=Path('/proc',str(admission['supervisor_pid']),'stat').read_text().rsplit(') ',1)[1].split()
assert stat[0]not in('Z','X')and int(stat[19])==admission['supervisor_start_ticks']
def load(name,file):
 assert sha(base/file)==p['staged_sha256'][file]
 spec=importlib.util.spec_from_file_location(name,base/file)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module
trial=load('frozen_native_trial_reader','trial_result.py')
policy=load('frozen_C1_outcome_policy','executor_outcomes.py')
job=p['evaluation']['jobs'][8];task=job['task'];assert task=='mailman'
native=trial.result(base/'q2/benchmark/jobs'/job['job_name'],task)
session=read(base/'q2/session.json')
stored=session['task_results'][8]
assert stored['task']==task and stored['result_sha256']==native['result_sha256']
assert stored['passed']is native['passed']and stored['rewards']==native['rewards']and stored['exception_info']==native['exception_info']
before_path,after_path=[base/'q2'/(task+'-'+suffix+'.json')for suffix in('before','after')]
before,after=read(before_path),read(after_path)
audit_path=base/'q2/task-metrics'/(task+'-audit.json');audit=read(audit_path)
assert audit['task_receipt_sha256']==native['result_sha256']
outcome=policy.classify(before,after,native);assert outcome==stored['executor_outcome']
phases={}
for phase in('prefill','decode'):
 counts={key:after['throughput'][phase][key]-before['throughput'][phase][key]for key in('calls','tokens','duration_ns','failed_calls')}
 assert all(type(v)is int and v>=0 for v in counts.values())
 counts['tokens_per_second']=counts['tokens']*1e9/counts['duration_ns']if counts['duration_ns']else None
 assert counts==audit['canonical_phase_deltas'][phase]
 phases[phase]=counts
started,finished=map(datetime.datetime.fromisoformat,(native['started_at'],native['finished_at']))
seconds=(finished-started).total_seconds();assert seconds==audit['task_wall_seconds']
command=next(row for row in session['commands']if row['name']=='runner-09')
assert type(command['actual_exit_code'])is int
result=dict(passed=True,scope='Original task receipt and per-task counter audit, not complete-window review',
 observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=p['label'],plan_sha256=wanted,
 task=task,native_passed=native['passed'],original_reward=native['rewards'],
 exception_type=(native['exception_info']or{}).get('exception_type'),
 original_task_seconds=seconds,command_wall_seconds=command['wall_seconds'],original_CLI_exit_code=command['actual_exit_code'],
 native_result_sha256=native['result_sha256'],task_audit_sha256=sha(audit_path),before_sha256=sha(before_path),after_sha256=sha(after_path),
 original_started_at=native['started_at'],original_finished_at=native['finished_at'],
 canonical_phase_deltas=phases,mtp=audit['mtp'],reasoning_tokens=audit['reasoning_tokens'],executor_outcome=outcome,
 remaining_task_loop_state=session['state'],complete_window_collected=False,final_independent_window_review_pending=True,
 GPU_work_started=False,new_model_request=False,original_task_retried=False,harness_modified=False,future_grant=False)
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'))
assert len(paths)==1
trajectory=read(paths[0])
result['native_trajectory_sha256']=sha(paths[0])
result['native_trajectory_bytes']=paths[0].stat().st_size
result['trajectory']=summarize(trajectory)
keys=[]
for step in trajectory['steps']:
 if step['source']!='agent':continue
 actions=[fingerprint(dict(function=call.get('function_name'),arguments=call['arguments']))for call in(step.get('tool_calls')or[])]
 feedback=[row['content']for row in(step.get('observation')or{}).get('results',[])]
 keys.append(fingerprint(dict(message=step.get('message'),actions=actions,feedback=feedback)))
counts=collections.Counter(keys)
seen=result['trajectory']['exact_message_action_observation_roundtrips']
assert seen['total']==len(keys)and seen['distinct']==len(counts)
assert seen['most_frequent']==[dict(sha256=k,count=v)for k,v in counts.most_common(5)]
result['periodic_roundtrips']=periodic_runs(keys)
result['roundtrip_normalization_invariants_passed']=True
print(json.dumps(result))
''').replace('PLAN',repr(plan)).replace('EXPECTED',repr(PLAN_SHA))
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=result.returncode,read_only=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),stderr=result.stderr.decode(errors='replace'))
if result.returncode==0:record['observation']=json.loads(result.stdout)
else:record['stdout']=result.stdout.decode(errors='replace')
with(H/'completed-mailman-audit.json').open('x')as output:json.dump(record,output,indent=2);output.write('\n')
print(json.dumps(record.get('observation',record)))
raise SystemExit(result.returncode)
