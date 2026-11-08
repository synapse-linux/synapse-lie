# SPDX-License-Identifier: MIT
"""Read the pinned original client's token-estimate/recovery implementation."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
PIN='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw=(H/'window-plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==PIN
plan=json.loads(raw)
source=r'''import ast,datetime,hashlib,json,re
from pathlib import Path
P=FROZEN_PLAN;PIN=PLAN_PIN
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
assert hashlib.sha256((base/'plan.json').read_bytes()).hexdigest()==PIN
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
out={}
for name in ('agents/terminus_2/terminus_2.py','llms/chat.py','llms/lite_llm.py'):
 path=Path(P['harbor_original_source_root'])/name
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<512*1024
 raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==P['harbor_original_sources'][name]
 text=raw.decode();lines=text.splitlines();tree=ast.parse(text)
 names=[];selected=[]
 for node in ast.walk(tree):
  if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
  names.append(dict(name=node.name,first_line=node.lineno,last_line=node.end_lineno))
  keep=bool(re.search(r'context|token|unwind|proactive|model_info|_llm_call_kwargs',node.name))
  keep=keep or(name=='llms/lite_llm.py'and node.name=='call')
  keep=keep or(name=='llms/chat.py'and node.name=='messages')
  if keep:
   assert node.end_lineno-node.lineno<400
   selected.append(dict(name=node.name,first_line=node.lineno,last_line=node.end_lineno,
    public_source=[dict(line=i+1,text=lines[i])for i in range(node.lineno-1,node.end_lineno)]))
 out[name]=dict(sha256=hashlib.sha256(raw).hexdigest(),method_inventory=names,selected_methods=selected)
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=PIN,
 public_sources=out,public_source_only=True,new_model_request=False,new_GPU_work=False,
 harness_modified=False,server_modified=False,raw_private_text_exported=False,future_grant=False)))
'''
for key,value in {'FROZEN_PLAN':plan,'PLAN_PIN':PIN}.items():
    assert source.count(key)==1
    source=source.replace(key,repr(value))
ast.parse(source)
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=r.returncode,read_only=True,
 observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),stderr=r.stderr.decode(errors='replace'))
if r.returncode==0:record['observation']=json.loads(r.stdout)
else:record['stdout']=r.stdout.decode(errors='replace')
with(H/'original-context-policy-source-audit.json').open('x')as output:
    json.dump(record,output,indent=2);output.write('\n')
print(json.dumps(dict(actual_exit_code=r.returncode,record=str(H/'original-context-policy-source-audit.json'))))
raise SystemExit(r.returncode)
