# SPDX-License-Identifier: MIT
"""Read final native usage and public recovery categories; export no task text."""
import ast
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
PIN = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw = (H / 'window-plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == PIN
plan = json.loads(raw)
finished = json.loads((H / 'completed-mailman-audit.json').read_text())
assert finished['actual_exit_code'] == 0
observation = finished['observation']
assert observation['task'] == 'mailman' and observation['plan_sha256'] == PIN
public = json.loads(max(H.glob('native-recovery-audit-*.json')).read_text())['observation']['public_sources']
categories = [(name, row['line'], row['level'], row['public_prefix'])
              for name, value in public.items() for row in value['log_literals']]
source = r'''import datetime,hashlib,json,re
from pathlib import Path
P=FROZEN_PLAN;PIN=PLAN_PIN;EXPECTED=FINISHED_OBSERVATION;CATEGORIES=PUBLIC_CATEGORIES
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
assert sha(paths[0])==EXPECTED['native_result_sha256']
result=read(paths[0]);assert result['finished_at']and result['task_name']in('mailman','terminal-bench/mailman')
trajectory_path=paths[0].parent/'agent/trajectory.json'
assert sha(trajectory_path)==EXPECTED['native_trajectory_sha256']
data=read(trajectory_path);steps=[s for s in data['steps']if s['source']=='agent']
assert len(steps)==558
spans=[];start=None
for index,step in enumerate(steps):
 metrics=step['metrics'];zero=metrics['prompt_tokens']==metrics['completion_tokens']==0
 assert type(metrics['prompt_tokens'])is type(metrics['completion_tokens'])is int
 if zero and start is None:start=index
 if start is not None and(not zero or index==len(steps)-1):
  end=index if not zero else index+1
  spans.append(dict(start_agent_index=start,end_agent_index_exclusive=end,turns=end-start));start=None
assert sum(s['turns']for s in spans)==EXPECTED['trajectory']['zero_usage_agent_steps']
counts=[]
for name in {row[0]for row in CATEGORIES}:
 path=Path(P['harbor_original_source_root'])/name
 assert path.is_file()and not path.is_symlink()and sha(path)==P['harbor_original_sources'][name]
log_path=paths[0].parent/'trial.log'
assert log_path.is_file()and not log_path.is_symlink()and log_path.stat().st_size<32*1024**2
log=log_path.read_text(errors='replace')
for name,line,level,prefix in CATEGORIES:
 count=log.count(prefix)
 if count:counts.append(dict(source=name,line=line,level=level,public_prefix=prefix,count=count))
files=sorted(trajectory_path.parent.glob('trajectory*.json'));assert len(files)<=1024
inventory=[]
for path in files:
 assert re.fullmatch(r'trajectory(?:\.cont-\d+|\.summarization-\d+-(?:summary|questions|answers))?\.json',path.name)
 item=read(path);items=item.get('steps')or[]
 inventory.append(dict(kind='main'if path.name=='trajectory.json'else'continuation'if'.cont-'in path.name else'summary',
  file_sha256=sha(path),bytes=path.stat().st_size,agent_steps=sum(s.get('source')=='agent'for s in items),
  copied_agent_steps=sum(s.get('source')=='agent'and s.get('is_copied_context',False)for s in items),
  native_steps=len(items),has_continued_reference=bool(item.get('continued_trajectory_ref'))))
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=PIN,task='mailman',
 native_result_sha256=EXPECTED['native_result_sha256'],native_trajectory_sha256=sha(trajectory_path),
 zero_accounted_usage_spans=spans,native_log_sha256=sha(log_path),native_log_bytes=log_path.stat().st_size,
 public_log_category_counts=counts,literal_occurrences_are_not_distinct_failures=True,trajectory_files=inventory,
 new_model_request=False,new_GPU_work=False,harness_modified=False,task_retried=False,
 raw_private_text_exported=False,primary_repetition_cause_established=False,future_grant=False)))
'''
for key, value in {'FROZEN_PLAN': plan, 'PLAN_PIN': PIN, 'FINISHED_OBSERVATION': observation,
                   'PUBLIC_CATEGORIES': categories}.items():
    assert source.count(key) == 1
    source = source.replace(key, repr(value))
ast.parse(source)
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=45)
record = dict(actual_exit_code=result.returncode, read_only=True,
              observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
              finished_audit_sha256=hashlib.sha256((H/'completed-mailman-audit.json').read_bytes()).hexdigest(),
              stderr=result.stderr.decode(errors='replace'))
if result.returncode == 0:
    record['observation'] = json.loads(result.stdout)
else:
    record['stdout'] = result.stdout.decode(errors='replace')
with (H/'completed-mailman-zero-usage-audit.json').open('x') as output:
    json.dump(record, output, indent=2)
    output.write('\n')
print(json.dumps(dict(actual_exit_code=result.returncode,
                     record=str(H/'completed-mailman-zero-usage-audit.json'))))
raise SystemExit(result.returncode)
