# SPDX-License-Identifier: MIT
"""Inspect original public parser code and count completed private trace shapes."""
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
audit_path = HERE.parents[1] / "tools/qualification/mini_trajectory_audit.py"
source = audit_path.read_text() + "\n" + r'''
import ast,collections,re
from pathlib import Path
P=FROZEN;WANT=EXPECTED_PIN
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<32*1024**2
 return json.loads(path.read_bytes())
assert sha(base/'plan.json')==WANT
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
tail=json.loads(Path(P['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==P['label']and tail['event']=='window_admit'
session=read(base/'q2/session.json');assert len(session['task_results'])>6
job=P['evaluation']['jobs'][6];assert job['task']=='regex-log'
stored=session['task_results'][6];assert stored['task']=='regex-log'
assert stored['result_sha256']=='56ca6832585f90fa383542cbbfa8ad0c1a6bb27deb22ba7819df1c9403b13ddb'
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'));assert len(paths)==1
trajectory=read(paths[0]);trial=paths[0].parent.parent
results=list(trial.glob('result.json'));assert len(results)==1 and sha(results[0])==stored['result_sha256']
log=(trial/'trial.log').read_text();prefix='Parser warnings:'
warning_tails=[line.split(prefix,1)[1].strip()for line in log.splitlines()if prefix in line]
warning_counts=collections.Counter(hashlib.sha256(v.encode()).hexdigest()for v in warning_tails)
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=WANT,
 task='regex-log',native_result_sha256=stored['result_sha256'],native_trajectory_sha256=sha(paths[0]),
 trajectory=summarize(trajectory),warning_fingerprints=[dict(sha256=k,count=v)for k,v in warning_counts.most_common()],
 public_sources={},saved_message_shapes={},original_wire_requests_observed=False,
 new_model_request=False,new_GPU_work=False,harness_modified=False,raw_private_text_exported=False,future_grant=False)
known={'analysis','plan','commands','task_complete'};shapes=collections.Counter();message_types=collections.Counter()
for step in trajectory['steps']:
 if step.get('source')!='agent':continue
 message=step.get('message');message_types[type(message).__name__]+=1
 if not isinstance(message,str):continue
 try:value=json.loads(message)
 except json.JSONDecodeError:shapes['not_entire_JSON_object']+=1;continue
 if not isinstance(value,dict):shapes['JSON_non_object']+=1;continue
 shapes['JSON_object']+=1
 for name in known:
  if name in value:shapes['has_'+name]+=1
 if isinstance(value.get('commands'),list):
  shapes['commands_empty'if not value['commands']else'commands_nonempty']+=1
 shapes['unknown_key_count']+=sum(k not in known for k in value)
out['saved_message_shapes']=dict(message_types=dict(message_types),counts=dict(shapes),
 saved_messages_may_be_normalized_not_wire_responses=True)
root=Path(P['harbor_original_source_root'])
name='agents/terminus_2/terminus_2.py';path=root/name
assert sha(path)==P['harbor_original_sources'][name]
tree=ast.parse(path.read_text());imports=[]
for node in ast.walk(tree):
 if isinstance(node,ast.ImportFrom)and node.module and'parser'in node.module:
  imports.append(dict(module=node.module,names=[a.name for a in node.names]))
out['original_parser_imports']=imports
parser_paths=sorted((root/'agents/terminus_2').rglob('*parser*.py'))
assert len(parser_paths)<=32
for path in parser_paths+[root/'llms/chat.py']:
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<256*1024
 relative=str(path.relative_to(root));text=path.read_text();lines=text.splitlines();tree=ast.parse(text)
 if relative in P['harbor_original_sources']:assert sha(path)==P['harbor_original_sources'][relative]
 keep=set()
 for i,line in enumerate(lines):
  if re.search(r'warning|error|append\(|messages|history|json\.loads|len\(',line,re.I):
   keep.update(range(max(0,i-1),min(len(lines),i+2)))
 out['public_sources'][relative]=dict(sha256=sha(path),hash_in_original_frozen_plan=relative in P['harbor_original_sources'],
  selected_public_source=[dict(line=i+1,text=lines[i])for i in sorted(keep)])
print(json.dumps(out))
'''
source = source.replace("FROZEN", repr(plan)).replace("EXPECTED_PIN", repr(EXPECTED))
argv = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", "paperboy@192.168.5.157", "env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -"]
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=60)
record = dict(actual_exit_code=result.returncode, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(), count_auditor_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(), read_only=True, stderr=result.stderr.decode(errors="replace"))
if result.returncode == 0:
    record["observation"] = json.loads(result.stdout)
else:
    record["stdout"] = result.stdout.decode(errors="replace")
target = HERE / "regex-parser-structure-audit.json"
with target.open("x") as output:
    json.dump(record, output, indent=2)
    output.write("\n")
print(json.dumps(dict(actual_exit_code=result.returncode, record=str(target))))
raise SystemExit(result.returncode)
