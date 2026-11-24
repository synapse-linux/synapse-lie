# SPDX-License-Identifier: MIT
"""Classify the saved longest exact repeat, without exporting any text/call."""
import datetime
import hashlib
import json
import math
import re
from pathlib import Path
import time

root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r871')
raw=(root/'plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
job=p['evaluation']['jobs'][1];assert job['task']=='fix-ocaml-gc'
base=root/'q2/benchmark/jobs'/job['job_name'];trials=[x for x in base.glob('*__*')if x.is_dir()]
assert len(trials)==1;directory=trials[0]/'agent';file=directory/'trajectory.json'
assert file.is_file()and not file.is_symlink()and file.stat().st_size<=4*1024**2
for attempt in range(3):
    bits=file.read_bytes()
    try:value=json.loads(bits);break
    except json.JSONDecodeError:
        if attempt==2:raise
        time.sleep(.1)
assert value.get('continued_trajectory_ref')is None
present_native_segments=sorted(int(match.group(1)or 0)for candidate in directory.glob('trajectory*.json')
    if(match:=re.fullmatch(r'trajectory(?:\.cont-([1-9][0-9]*))?\.json',candidate.name)))
assert present_native_segments==[0]
non_segment_JSON_files=sum(1 for candidate in directory.glob('trajectory*.json')
    if re.fullmatch(r'trajectory(?:\.cont-([1-9][0-9]*))?\.json',candidate.name)is None)


def command_shape(values):
    fields=[];durations=[]
    def walk(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in('command','keystrokes','keys')and isinstance(x,str):fields.append(x)
                elif k in('duration','duration_sec','duration_seconds')and type(x)in(int,float)and math.isfinite(x):durations.append(x)
                elif isinstance(x,(dict,list)):walk(x)
        elif isinstance(v,list):
            for x in v:walk(x)
    walk(values)
    return dict(command_fields=len(fields),empty_command_fields=sum(x==''for x in fields),
        whitespace_only_nonempty_fields=sum(bool(x)and not x.strip()for x in fields),
        control_only_nonempty_fields=sum(bool(x)and all(ord(c)<32 or ord(c)==127 for c in x)for x in fields),
        duration_field_count=len(durations),duration_min=min(durations)if durations else None,
        duration_max=max(durations)if durations else None)


best=None;current=None
for step in value['steps']:
    if step.get('is_copied_context'):continue
    if step.get('source')!='agent':current=None;continue
    calls=step.get('tool_calls')or[]
    normalized=[{k:v for k,v in call.items()if k!='tool_call_id'}for call in calls]
    digest=hashlib.sha256(json.dumps(dict(message=step.get('message'),calls=normalized),sort_keys=True).encode()).hexdigest()
    if current is not None and current['sha256']==digest:
        current['repeat_count']+=1;current['last_step']=step['step_id'];current['last_at']=step.get('timestamp')
    else:
        current=dict(sha256=digest,repeat_count=1,first_step=step['step_id'],last_step=step['step_id'],
            first_at=step.get('timestamp'),last_at=step.get('timestamp'),native_tool_call_shape=command_shape(calls))
        try:
            parsed=json.loads(step.get('message')or'')
            commands=parsed.get('commands')if isinstance(parsed,dict)else None
            current['plain_JSON_command_list_present']=isinstance(commands,list)
            current['model_JSON_command_shape']=command_shape(commands)if isinstance(commands,list)else None
        except (ValueError,TypeError):
            current['plain_JSON_command_list_present']=False;current['model_JSON_command_shape']=None
    if best is None or current['repeat_count']>best['repeat_count']:best=dict(current)
assert best is not None
print(json.dumps(dict(schema='lie.Mini-longest-repeat-shape-projection.v1',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=job['task'],
    trajectory_sha256=hashlib.sha256(bits).hexdigest(),longest_recorded_repeat=best,
    present_native_segments=present_native_segments,all_present_native_segments_covered=True,
    non_segment_trajectory_JSON_files_excluded=non_segment_JSON_files,
    terminal_effects_or_model_loop_cause_proven=False,raw_command_or_response_text_exported=False,
    read_only=True,new_model_request=False,new_GPU_work=False)))
