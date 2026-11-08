# SPDX-License-Identifier: MIT
"""Inspect public warning literals and original request-log structure only."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = "201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741"
raw = (HERE / "window-plan.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED
plan = json.loads(raw)
previous = json.loads((HERE / "regex-parser-structure-audit.json").read_text())
assert previous["actual_exit_code"] == 0
observed_parser_hashes = {k: v["sha256"] for k, v in previous["observation"]["public_sources"].items()}
source = r'''import ast,collections,datetime,hashlib,json,re
from pathlib import Path
P=__FROZEN_PLAN__;EXPECTED=__PLAN_HASH__;OBSERVED_PARSERS=__PARSER_DATA__
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'plan.json')==EXPECTED
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
tail=json.loads(Path(P['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==P['label']and tail['event']=='window_admit'
root=Path(P['harbor_original_source_root'])
session=json.loads((base/'q2/session.json').read_bytes());assert len(session['task_results'])>6
job=P['evaluation']['jobs'][6];assert job['task']=='regex-log'
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'));assert len(paths)==1
trial=paths[0].parent.parent;logpath=trial/'trial.log'
assert logpath.stat().st_size<32*1024**2 and not logpath.is_symlink()
log=logpath.read_text();out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=EXPECTED,task='regex-log',public_warning_category_counts=[],public_logging_code={},
 original_wire_requests_observed=False,new_model_request=False,new_GPU_work=False,harness_modified=False,raw_private_text_exported=False,future_grant=False)
for name,expected in OBSERVED_PARSERS.items():
 path=root/name;assert not path.is_symlink()and sha(path)==expected
 tree=ast.parse(path.read_text())
 for node in ast.walk(tree):
  if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and isinstance(node.func.value,ast.Name)and node.func.value.id=='warnings'and node.func.attr=='append'and node.args:
   value=node.args[0]
   if isinstance(value,ast.Constant)and isinstance(value.value,str):
    literal=value.value
    if literal in log:out['public_warning_category_counts'].append(dict(source=name,line=node.lineno,public_literal=literal,literal_occurrences=log.count(literal)))
for name in('agents/terminus_2/terminus_2.py','llms/chat.py','llms/lite_llm.py'):
 path=root/name;assert sha(path)==P['harbor_original_sources'][name]
 lines=path.read_text().splitlines();keep=set()
 for i,line in enumerate(lines):
  if re.search(r'logging_path|log_path|json\.dump|write_text|messages\.extend|message_history|completion_kwargs\[.messages|_messages\s*=',line):
   keep.update(range(max(0,i-3),min(len(lines),i+5)))
 out['public_logging_code'][name]=dict(sha256=sha(path),selected_public_source=[dict(line=i+1,text=lines[i])for i in sorted(keep)])
files=[p for p in paths[0].parent.iterdir()if p.is_file()];assert len(files)<8192
groups=collections.Counter();examples={}
for path in files:
 assert not path.is_symlink()
 if re.fullmatch(r'[A-Za-z_.-]*\d*[A-Za-z_.-]*\.(json|txt|log)',path.name):
  key=re.sub(r'\d+','{index}',path.name)
 else:key='other_filename_shape'
 groups[key]+=1;examples.setdefault(key,dict(bytes=path.stat().st_size,sha256=None))
out['original_agent_artifact_shapes']=[dict(name_shape=k,count=v,example_size_bytes=examples[k]['bytes'])for k,v in groups.items()]
print(json.dumps(out))
'''.replace("__FROZEN_PLAN__", repr(plan)).replace("__PLAN_HASH__", repr(EXPECTED)).replace("__PARSER_DATA__", repr(observed_parser_hashes))
ast.parse(source)
argv = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", "paperboy@192.168.5.157", "env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -"]
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=60)
record = dict(actual_exit_code=result.returncode, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(), previous_parser_audit_sha256=hashlib.sha256((HERE / "regex-parser-structure-audit.json").read_bytes()).hexdigest(), read_only=True, stderr=result.stderr.decode(errors="replace"))
if result.returncode == 0:
    record["observation"] = json.loads(result.stdout)
else:
    record["stdout"] = result.stdout.decode(errors="replace")
target = HERE / "regex-warning-request-log-retry-audit.json"
with target.open("x") as output:
    json.dump(record, output, indent=2)
    output.write("\n")
print(json.dumps(dict(actual_exit_code=result.returncode,record=str(target))))
raise SystemExit(result.returncode)
