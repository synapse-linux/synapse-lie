# SPDX-License-Identifier: MIT
"""Project existing ATIF numeric usage only; no prompt reconstruction/inference."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import time

root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r871')
raw=(root/'plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
session=json.loads((root/'q2/session.json').read_bytes())
command=next(x for x in session['commands']if x['name']=='runner-02')
job=p['evaluation']['jobs'][1];assert job['task']=='fix-ocaml-gc'
base=root/'q2/benchmark/jobs'/job['job_name']
trials=[x for x in base.glob('*__*')if x.is_dir()];assert len(trials)==1
directory=trials[0]/'agent'
inventory=[]
for file in directory.glob('trajectory*.json'):
    match=re.fullmatch(r'trajectory(?:\.cont-([1-9][0-9]*))?\.json',file.name)
    if match:inventory.append(int(match.group(1)or 0))
rows=[];files=[];index=0;total=0
while True:
    assert index<128
    file=directory/('trajectory.json'if index==0 else f'trajectory.cont-{index}.json')
    assert file.is_file()and not file.is_symlink()and file.stat().st_size<=4*1024**2
    for attempt in range(3):
        bits=file.read_bytes()
        try:value=json.loads(bits);break
        except json.JSONDecodeError:
            if attempt==2:raise
            time.sleep(.1)
    total+=len(bits);assert total<=32*1024**2
    files.append(dict(segment=index,sha256=hashlib.sha256(bits).hexdigest(),bytes=len(bits)))
    for step in value['steps']:
        if step.get('source')!='agent'or step.get('is_copied_context'):continue
        metrics=step.get('metrics')or{}
        selected={key:metrics.get(key)for key in('prompt_tokens','completion_tokens','cached_prompt_tokens')}
        assert all(n is None or(type(n)is int and 0<=n<=10000000)for n in selected.values())
        rows.append(dict(segment=index,step_id=step['step_id'],at=step.get('timestamp'),**selected))
    ref=value.get('continued_trajectory_ref')
    if ref is None:break
    assert ref==f'trajectory.cont-{index+1}.json';index+=1
assert sorted(inventory)==[f['segment']for f in files]
known=[r for r in rows if r['prompt_tokens']is not None]
before=json.loads((root/'q2/fix-ocaml-gc-before.json').read_bytes())
context=before['backend']['context_tokens']
for row in known:
    row['context_minus_recorded_prompt_tokens']=context-row['prompt_tokens']if row['prompt_tokens']>0 else None
    row['context_minus_recorded_prompt_and_completion_tokens']=(context-row['prompt_tokens']-row['completion_tokens'])if row['prompt_tokens']>0 and row['completion_tokens']is not None else None
positive=[r for r in known if r['prompt_tokens']>0]
zero=[r for r in known if r['prompt_tokens']==0]
def limits(values):return dict(count=len(values),minimum=min(values)if values else None,maximum=max(values)if values else None)
print(json.dumps(dict(schema='lie.Mini-native-prompt-usage-projection.v2',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=job['task'],
    configured_context_tokens=context,serialized_agent_turns=len(rows),recorded_numeric_prompt_fields=len(known),
    positive_recorded_prompt_fields=len(positive),zero_recorded_prompt_fields=len(zero),
    zero_recorded_prompt_and_completion_fields=sum(r['completion_tokens']==0 for r in zero),
    unknown_prompt_usage=len(rows)-len(known),prompt_token_bounds=limits([r['prompt_tokens']for r in known]),
    first_positive=positive[:3],last_positive=positive[-12:],zero_recorded_rows=zero,source_files=files,
    zero_usage_does_not_prove_empty_model_response=True,
    all_present_segments_covered=True,runner_exit_recorded='actual_exit_code'in command,
    observations_are_recorded_native_usage_not_retokenization=True,
    rejected_request_physical_count_proven=False,same_request_client_estimate_available=False,
    raw_text_or_token_IDs_transferred=False,read_only=True,new_GPU_work=False,new_model_request=False)))
