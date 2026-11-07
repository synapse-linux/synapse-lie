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


target='3dd4496679b168921827b3d81ecf99977b28d4a7dc5ec8ddc913ee38abed7a35'
rows=[];command_rows=[];feedback=[]

def fields(v):
    result=[]
    if isinstance(v,dict):
        for k,x in v.items():
            if k in('command','keystrokes','keys')and isinstance(x,str):result.append(x)
            elif isinstance(x,(list,dict)):result.extend(fields(x))
    elif isinstance(v,list):
        for x in v:result.extend(fields(x))
    return result


def category(s):
    # Categories are closed constants; no command or feedback is exported.
    if not s:return 'empty'
    if not s.strip():return 'whitespace_only'
    if all(ord(c)<32 or ord(c)==127 for c in s):return 'literal_control_only'
    if re.fullmatch(r'(?:C-[A-Za-z]|Enter|Escape|Tab|Backspace)(?:\s+(?:C-[A-Za-z]|Enter|Escape|Tab|Backspace))*',s.strip()):return 'symbolic_terminal_keys_only'
    for label,pattern in (
        ('wait_command',r'^\s*(?:sleep|wait)(?:\s|$)'),
        ('build_command',r'^\s*(?:make|ninja|cmake|dune|ocamlbuild|gcc|clang)(?:\s|$)'),
        ('file_reader',r'^\s*(?:cat|tail|head|sed|grep|rg|less)(?:\s|$)'),
        ('directory_command',r'^\s*(?:pwd|cd|ls|find)(?:\s|$)'),
        ('output_command',r'^\s*(?:echo|printf)(?:\s|$)'),
        ('python_command',r'^\s*(?:python|python3)(?:\s|$)')):
        if re.match(pattern,s):return label
    return 'other_nonempty_command'

for step in value['steps']:
    if step.get('source')!='agent'or step.get('is_copied_context'):continue
    calls=step.get('tool_calls')or[]
    normalized=[{k:v for k,v in call.items()if k!='tool_call_id'}for call in calls]
    digest=hashlib.sha256(json.dumps(dict(message=step.get('message'),calls=normalized),sort_keys=True).encode()).hexdigest()
    if digest!=target:continue
    rows.append(step['step_id'])
    for command in fields(calls):
        command_rows.append(dict(category=category(command),bytes=len(command.encode()),
            has_newline='\n'in command,has_literal_interrupt='\x03'in command,
            is_symbolic_interrupt=command.strip()=='C-c',is_symbolic_return=command.strip()in('C-m','C-j','Enter'),
            sha256=hashlib.sha256(command.encode()).hexdigest()))
    for result in(step.get('observation')or{}).get('results',[]):
        content=result.get('content')
        if not isinstance(content,str):continue
        feedback.append(dict(bytes=len(content.encode()),sha256=hashlib.sha256(content.encode()).hexdigest(),
            parsing_error_prefix=content.startswith('Previous response had parsing errors:'),
            warning_prefix=content.startswith('Previous response had warnings:'),
            contains_no_tmux_server=('no server running on /tmp/tmux-'in content)))
assert len(rows)==275 and min(rows)==24 and max(rows)==298
categories={label:sum(x['category']==label for x in command_rows)for label in sorted({x['category']for x in command_rows})}
counts={}
for x in feedback:counts[x['sha256']]=counts.get(x['sha256'],0)+1
print(json.dumps(dict(schema='lie.Mini-repeat-fixed-category-projection.v1',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=job['task'],
    trajectory_sha256=hashlib.sha256(bits).hexdigest(),repeat_sha256=target,
    matching_recorded_turns=len(rows),first_step=min(rows),last_step=max(rows),
    command_categories=categories,unique_command_hashes=len({x['sha256']for x in command_rows}),
    command_bytes_min=min(x['bytes']for x in command_rows),command_bytes_max=max(x['bytes']for x in command_rows),
    command_newline_count=sum(x['has_newline']for x in command_rows),
    literal_interrupt_count=sum(x['has_literal_interrupt']for x in command_rows),
    symbolic_interrupt_count=sum(x['is_symbolic_interrupt']for x in command_rows),
    symbolic_return_count=sum(x['is_symbolic_return']for x in command_rows),
    feedback_records=len(feedback),distinct_feedback_hashes=len(counts),
    largest_exact_feedback_repeat=max(counts.values())if counts else 0,
    feedback_bytes_min=min((x['bytes']for x in feedback),default=None),
    feedback_bytes_max=max((x['bytes']for x in feedback),default=None),
    feedback_parse_error_prefixes=sum(x['parsing_error_prefix']for x in feedback),
    feedback_warning_prefixes=sum(x['warning_prefix']for x in feedback),
    feedback_no_tmux_server_mentions=sum(x['contains_no_tmux_server']for x in feedback),
    category_scope='Closed textual categories only; unknown nonempty commands stay unclassified. No command execution or terminal progress verdict.',
    raw_text_exported=False,read_only=True,new_GPU_work=False,new_model_request=False)))
