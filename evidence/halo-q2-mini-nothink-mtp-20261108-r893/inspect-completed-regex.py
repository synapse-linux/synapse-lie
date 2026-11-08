# SPDX-License-Identifier: MIT
"""Audit the completed original regex trial without exporting private text."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = "201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741"
raw = (HERE / "window-plan.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED
plan = json.loads(raw)
public = json.loads(max(HERE.glob("native-recovery-audit-*.json")).read_text())["observation"]["public_sources"]
categories = [(name, row["line"], row["level"], row["public_prefix"]) for name, value in public.items() for row in value["log_literals"]]
source = r'''import datetime,hashlib,importlib.util,json,re
from pathlib import Path
P=PLAN;EXPECTED=PIN;CATEGORIES=PUBLIC
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<=32*1024**2
 return json.loads(path.read_bytes())
assert sha(base/'plan.json')==EXPECTED
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
tail=json.loads(Path(P['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==P['label']and tail['event']=='window_admit'
for name in {row[0]for row in CATEGORIES}:
 path=Path(P['harbor_original_source_root'])/name
 assert path.is_file()and not path.is_symlink()and sha(path)==P['harbor_original_sources'][name]
session=read(base/'q2/session.json');index=6;job=P['evaluation']['jobs'][index];task=job['task'];assert task=='regex-log'
assert len(session['task_results'])>index
def load(name,file):
 assert sha(base/file)==P['staged_sha256'][file]
 spec=importlib.util.spec_from_file_location(name,base/file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
reader=load('native_regex_trial','trial_result.py');policy=load('native_regex_policy','executor_outcomes.py')
native=reader.result(base/'q2/benchmark/jobs'/job['job_name'],task);stored=session['task_results'][index]
for key in('task','result_sha256','passed','rewards','exception_info'):assert stored[key]==native[key]
before_path,after_path=[base/'q2'/(task+'-'+suffix+'.json')for suffix in('before','after')]
before,after=read(before_path),read(after_path);auditpath=base/'q2/task-metrics'/(task+'-audit.json');audit=read(auditpath)
assert audit['task_receipt_sha256']==native['result_sha256']
assert policy.classify(before,after,native)==stored['executor_outcome']
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'));assert len(paths)==1
trial=paths[0].parent.parent;logpath=trial/'trial.log'
assert logpath.is_file()and not logpath.is_symlink()and logpath.stat().st_size<32*1024**2
log=logpath.read_text(errors='replace')
counts=[dict(source=name,line=line,level=level,public_prefix=prefix,count=log.count(prefix))for name,line,level,prefix in CATEGORIES if log.count(prefix)]
files=sorted(paths[0].parent.glob('trajectory*.json'));assert len(files)<=1024
trajectories=[]
for path in files:
 assert re.fullmatch(r'trajectory(?:\.cont-\d+|\.summarization-\d+-(?:summary|questions|answers))?\.json',path.name)
 data=read(path);steps=data.get('steps')or[]
 trajectories.append(dict(kind='main'if path.name=='trajectory.json'else'continuation'if'.cont-'in path.name else'summary',
 file_sha256=sha(path),bytes=path.stat().st_size,agent_steps=sum(s.get('source')=='agent'for s in steps),
 copied_agent_steps=sum(s.get('source')=='agent'and s.get('is_copied_context',False)for s in steps),
 native_steps=len(steps),has_continued_reference=bool(data.get('continued_trajectory_ref')),
 last_agent_timestamp=next((s.get('timestamp')for s in reversed(steps)if s.get('source')=='agent'),None)))
phases={}
for phase in('prefill','decode'):
 delta={key:after['throughput'][phase][key]-before['throughput'][phase][key]for key in('calls','tokens','duration_ns','failed_calls')}
 assert all(type(v)is int and v>=0 for v in delta.values())
 delta['tokens_per_second']=delta['tokens']*1e9/delta['duration_ns']if delta['duration_ns']else None
 assert delta==audit['canonical_phase_deltas'][phase];phases[phase]=delta
error=native['exception_info']or{}
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=EXPECTED,task=task,
 native_result_sha256=native['result_sha256'],original_passed=native['passed'],reward=native['rewards'],exception_type=error.get('exception_type'),
 exception_contains_HTTP_400='Error code: 400'in error.get('exception_traceback',''),
 exception_contains_invalid_messages='invalid_messages'in error.get('exception_traceback',''),
 original_started_at=native['started_at'],original_finished_at=native['finished_at'],original_wall_seconds=audit['task_wall_seconds'],
 native_log_sha256=sha(logpath),native_log_bytes=logpath.stat().st_size,public_log_category_counts=counts,
 literal_occurrences_are_not_distinct_failures=True,trajectory_files=trajectories,
 scheduler_deltas={key:after['scheduler'][key]-before['scheduler'][key]for key in('completed','failed','cancelled','output_validation_errors','reasoning_tokens')},
 canonical_phase_deltas=phases,mtp=audit['mtp'],executor_outcome=stored['executor_outcome'],
 current_session_state=session['state'],complete_window_collected=False,final_window_review_pending=True,
 new_model_request=False,new_GPU_work=False,harness_modified=False,task_retried=False,raw_private_text_exported=False,future_grant=False)
print(json.dumps(out))
'''.replace("PLAN", repr(plan)).replace("PIN", repr(EXPECTED)).replace("PUBLIC", repr(categories))
argv = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", "paperboy@192.168.5.157", "env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -"]
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=60)
record = dict(actual_exit_code=result.returncode, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(), read_only=True, stderr=result.stderr.decode(errors="replace"))
if result.returncode == 0:
    record["observation"] = json.loads(result.stdout)
else:
    record["stdout"] = result.stdout.decode(errors="replace")
with (HERE / "completed-regex-audit.json").open("x") as output:
    json.dump(record, output, indent=2)
    output.write("\n")
print(json.dumps(dict(actual_exit_code=result.returncode,record=str(HERE/"completed-regex-audit.json"))))
raise SystemExit(result.returncode)
