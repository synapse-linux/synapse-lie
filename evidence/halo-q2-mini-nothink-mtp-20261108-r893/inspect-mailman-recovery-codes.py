# SPDX-License-Identifier: MIT
"""Inspect existing recovery diagnostics and public code without exporting text."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
PIN = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw = (H/'window-plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == PIN
plan = json.loads(raw)
previous_path = H/'completed-mailman-zero-usage-audit.json'
previous = json.loads(previous_path.read_text())
assert previous['actual_exit_code'] == 0
expected = previous['observation']
source = r'''import ast,collections,datetime,hashlib,json,re
from pathlib import Path
P=FROZEN_PLAN;PIN=PLAN_PIN;E=FINISHED_OBSERVATION
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<32*1024**2
 assert path.resolve().is_relative_to(base.resolve())
 return json.loads(path.read_bytes())
assert sha(base/'plan.json')==PIN
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
job=P['evaluation']['jobs'][8];assert job['task']=='mailman'
root=base/'q2/benchmark/jobs'/job['job_name']
paths=list(root.glob('*__*/result.json'));assert len(paths)==1
assert sha(paths[0])==E['native_result_sha256']
trial=paths[0].parent
trajectory_path=trial/'agent/trajectory.json'
assert sha(trajectory_path)==E['native_trajectory_sha256']
steps=[s for s in read(trajectory_path)['steps']if s['source']=='agent']
assert len(steps)==558
log_path=trial/'trial.log';assert sha(log_path)==E['native_log_sha256']
assert log_path.stat().st_size<32*1024**2
log=log_path.read_text(errors='replace')
categories={}
known_codes={'context_length_exceeded','context_budget_exceeded','invalid_messages','invalid_request','invalid_value','invalid_request_error','server_error'}
known_types=('ContextLengthExceededError','ContextWindowExceededError','BadRequestError','APIConnectionError','InternalServerError','TimeoutError','RateLimitError')
for label,prefix in [('full_summary_failed','SUMMARIZATION: Full summary failed:'),('fallback_chat_failed','Even fallback chat failed:')]:
 rows=[line.split(prefix,1)[1]for line in log.splitlines()if prefix in line]
 codes=collections.Counter();statuses=collections.Counter();types=collections.Counter();fingerprints=collections.Counter()
 for row in rows:
  fingerprints[hashlib.sha256(row.encode()).hexdigest()]+=1
  for value in re.findall(r"['\"]code['\"]\s*:\s*['\"]([A-Za-z0-9_]+)['\"]",row):codes[value if value in known_codes else'OTHER']+=1
  for value in re.findall(r'Error code:\s*([1-5][0-9]{2})\b',row):statuses[value]+=1
  for value in known_types:
   if value in row:types[value]+=1
 categories[label]=dict(log_lines=len(rows),reported_code_literals=dict(codes),reported_status_literals=dict(statuses),exception_type_literals=dict(types),
  payload_fingerprint_counts=[dict(sha256=k,count=v)for k,v in fingerprints.most_common()],markers_not_distinct_requests=True)
public={}
for name in ('agents/terminus_2/terminus_2.py','llms/chat.py','llms/lite_llm.py'):
 path=Path(P['harbor_original_source_root'])/name
 assert path.is_file()and not path.is_symlink()and sha(path)==P['harbor_original_sources'][name]
 text=path.read_text();lines=text.splitlines();tree=ast.parse(text);methods=[]
 for node in ast.walk(tree):
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
   if name.endswith('terminus_2.py')and node.name=='_query_llm':
    methods.append(dict(name=node.name,first_line=node.lineno,last_line=node.end_lineno,
     public_source=[dict(line=i+1,text=lines[i])for i in range(max(node.lineno-1,1013),min(node.end_lineno,1084))]))
   elif name.endswith('chat.py')and node.name in ('chat','reset','clear','_unwind_messages','unwind_messages'):
    assert node.end_lineno-node.lineno<220
    methods.append(dict(name=node.name,first_line=node.lineno,last_line=node.end_lineno,
     public_source=[dict(line=i+1,text=lines[i])for i in range(node.lineno-1,node.end_lineno)]))
 public[name]=dict(sha256=sha(path),methods=methods)
settings=[]
for path in (root/'config.json',trial/'config.json'):
 if path.is_file():
  data=read(path)
  for agent in data.get('agents',[]):
   kwargs=agent.get('kwargs')or{}
   settings.append(dict(file_sha256=sha(path),max_input_tokens=(kwargs.get('model_info')or{}).get('max_input_tokens'),
    proactive_summarization_threshold=kwargs.get('proactive_summarization_threshold'),enable_summarize=kwargs.get('enable_summarize')))
usage=[]
for index,step in enumerate(steps):
 metrics=step['metrics'];prompt=metrics['prompt_tokens'];completion=metrics['completion_tokens']
 assert type(prompt)is type(completion)is int and prompt>=0 and completion>=0
 if prompt or completion:usage.append(dict(agent_index=index,prompt_tokens=prompt,completion_tokens=completion))
assert len(usage)==458
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=PIN,task='mailman',
 native_result_sha256=E['native_result_sha256'],native_log_sha256=sha(log_path),native_trajectory_sha256=sha(trajectory_path),
 recovery_error_literals=categories,public_sources=public,native_configuration=settings,
 native_positive_usage=dict(steps=len(usage),maximum_prompt_tokens=max(r['prompt_tokens']for r in usage),
  maximum_prompt_plus_completion=max(r['prompt_tokens']+r['completion_tokens']for r in usage),last_eight=usage[-8:]),
 source_only_or_saved_data=True,actual_rejected_wire_request_observed=False,harness_modified=False,server_modified=False,
 new_model_request=False,new_GPU_work=False,raw_private_text_exported=False,primary_repetition_cause_established=False,future_grant=False)
print(json.dumps(out))
'''
for key,value in {'FROZEN_PLAN':plan,'PLAN_PIN':PIN,'FINISHED_OBSERVATION':expected}.items():
    assert source.count(key)==1
    source=source.replace(key,repr(value))
ast.parse(source)
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=result.returncode,read_only=True,
            observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            previous_audit_sha256=hashlib.sha256(previous_path.read_bytes()).hexdigest(),
            stderr=result.stderr.decode(errors='replace'))
if result.returncode==0:record['observation']=json.loads(result.stdout)
else:record['stdout']=result.stdout.decode(errors='replace')
with(H/'completed-mailman-recovery-codes-audit.json').open('x')as output:
    json.dump(record,output,indent=2);output.write('\n')
print(json.dumps(dict(actual_exit_code=result.returncode,record=str(H/'completed-mailman-recovery-codes-audit.json'))))
raise SystemExit(result.returncode)
