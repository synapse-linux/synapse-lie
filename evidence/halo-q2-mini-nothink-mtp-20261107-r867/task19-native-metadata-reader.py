# SPDX-License-Identifier: MIT
import datetime,hashlib,json,re,time
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r867')
raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
harbor=Path(p['harbor_original_source_root'])/'agents/terminus_2/terminus_2.py';assert hashlib.sha256(harbor.read_bytes()).hexdigest()==p['harbor_original_sources']['agents/terminus_2/terminus_2.py']
s=json.loads((root/'q2/session.json').read_bytes());c=next(x for x in s['commands']if x['name']=='runner-19')
a={k:v for k,v in c['identity'].items()if k in ['pid','start_ticks','process_group','group']}
live_identity=None
try:
 fields=Path('/proc',str(a['pid']),'stat').read_text().rsplit(') ',1)[1].split()
 if fields[0]not in('Z','X')and int(fields[19])==a['start_ticks']:
  live_identity=dict(pid=a['pid'],start_ticks=int(fields[19]),group=int(fields[2]),state=fields[0])
except(FileNotFoundError,ProcessLookupError):pass
j=p['evaluation']['jobs'][int(c['name'].split('-')[1])-1];assert j['task']=='mteb-retrieve';base=root/'q2/benchmark/jobs'/j['job_name'];trials=[x for x in base.glob('*__*')if x.is_dir()];assert len(trials)==1;directory=trials[0]/'agent'
inventory=[]
for file in directory.glob('trajectory*.json'):
 match=re.fullmatch(r'trajectory(?:\.cont-([1-9][0-9]*))?\.json',file.name)
 if match:inventory.append(int(match.group(1)or 0))
parts=[];index=0;total_bytes=0;pending=None
while True:
 assert index<128
 file=directory/('trajectory.json'if index==0 else f'trajectory.cont-{index}.json')
 if not file.exists():pending=index;break
 assert file.is_file()and not file.is_symlink()and file.resolve().is_relative_to(directory.resolve())and file.stat().st_size<=4*1024**2
 for retry in range(3):
  bits=file.read_bytes()
  try:t=json.loads(bits);break
  except json.JSONDecodeError:
   if retry==2:raise
   time.sleep(.1)
 total_bytes+=len(bits);assert total_bytes<=32*1024**2
 turns=copied=tail=maximum=warn=parse_error=prefix_warning=nonempty=completion=0;previous=None;last_timestamp=None;last_step=None
 for step in t['steps']:
  if step.get('is_copied_context'):copied+=1;continue
  if step.get('source')!='agent':tail=0;previous=None;continue
  turns+=1;last_step=step['step_id'];last_timestamp=step.get('timestamp')
  calls=step.get('tool_calls')or[];normalized=[{k:v for k,v in x.items()if k!='tool_call_id'}for x in calls]
  ident=hashlib.sha256(json.dumps(dict(message=step.get('message'),calls=normalized),sort_keys=True).encode()).hexdigest()
  tail=tail+1 if ident==previous else 1;maximum=max(maximum,tail);previous=ident
  results=(step.get('observation')or{}).get('results',[]);contents=[x.get('content')or''for x in results]
  nonempty+=int(any(contents));warn+=int(any(x.startswith('Previous response had warnings:')for x in contents))
  parse_error+=int(any(x.startswith('Previous response had parsing errors:')for x in contents))
  prefix_warning+=int(any(x.startswith('Previous response had warnings:')and 'Extra text detected before JSON object'in x for x in contents))
  value=(step.get('metrics')or{}).get('completion_tokens')or 0;assert type(value)is int and value>=0;completion+=value
 ref=t.get('continued_trajectory_ref')
 if ref is not None:assert ref==f'trajectory.cont-{index+1}.json'
 parts.append(dict(index=index,file_bytes=len(bits),file_mtime_ns=file.stat().st_mtime_ns,file_sha256=hashlib.sha256(bits).hexdigest(),
  native_steps=len(t['steps']),copied_context_steps_excluded=copied,new_agent_turns=turns,
  maximum_exact_repeat_within_segment=maximum,tail_exact_repeat_within_segment=tail,
  last_new_agent_step=last_step,last_new_agent_timestamp=last_timestamp,
  warning_turns=warn,json_prefix_warning_turns=prefix_warning,parsing_error_turns=parse_error,
  turns_with_nonempty_observations=nonempty,recorded_completion_token_sum=completion,next_segment_declared=ref is not None))
 if ref is None:break
 index+=1
print(json.dumps(dict(schema='lie.terminal-native-trajectory-metadata-only.v1',observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=j['task'],original_runner=a,live_original_runner=live_identity,runner_exit_recorded='actual_exit_code'in c,serialized_snapshot_only=True,
 pinned_Harbor_source_verified=True,present_segment_indices=sorted(inventory),read_segments=parts,
 all_present_segments_covered=sorted(inventory)==[x['index']for x in parts],next_segment_pending=pending,
 new_agent_turns=sum(x['new_agent_turns']for x in parts),warning_turns=sum(x['warning_turns']for x in parts),
 parsing_error_turns=sum(x['parsing_error_turns']for x in parts),
 maximum_exact_repeat_within_segment=max([x['maximum_exact_repeat_within_segment']for x in parts]or[0]),
 scope='Exclude copied continuation context; exact within-segment repeats only. No semantic-loop,quality,root-cause or performance verdict.',
 raw_trajectory_transferred=False,prompt_text_transferred=False,response_text_transferred=False,command_text_transferred=False,raw_log_transferred=False,
 read_only=True,new_GPU_work=False,new_model_request=False,restarted=False)))
