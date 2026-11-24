# SPDX-License-Identifier: MIT
"""Read actual masked build metadata and exact live identities; no build/retry."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
raw = (H / 'masked-build-plan.json').read_bytes()
plan, want = json.loads(raw), hashlib.sha256(raw).hexdigest()
parameters = {k: plan[k] for k in ('label', 'boot_id', 'registry_path')}
source = r'''import datetime,hashlib,json
from pathlib import Path
p=PARAMETERS;want=WANT
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
def read(path):
 if not path.is_file():return None
 assert not path.is_symlink()and path.stat().st_size<8*1024**2
 return json.loads(path.read_bytes())
def identity(pid,start):
 try:fields=Path('/proc',str(pid),'stat').read_text().rsplit(') ',1)[1].split()
 except (FileNotFoundError,ProcessLookupError):return None
 return dict(pid=pid,start_ticks=int(fields[19]),group=int(fields[2]),state=fields[0])if int(fields[19])==start and fields[0]not in('Z','X')else None
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=want,
 stage_present=root.exists(),registry_tail=json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1]),
 KFD_clients=sorted(int(x.name)for x in Path('/sys/class/kfd/kfd/proc').iterdir()),
 new_GPU_work=False,new_build=False,restart=False,future_grant=False)
if root.exists():
 assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==want
 admission=read(root/'admission.json')
 if admission:
  assert admission['plan_sha256']==want
  out['keeper_live']=identity(admission['supervisor_pid'],admission['supervisor_start_ticks'])
 out['admission']=admission
 for name in ('build-case-result.json','independent-review.json','release.json'):
  value=read(root/name)
  if value is not None:out[name]={k:v for k,v in value.items()if k in('passed','actual_exit_code','timed_out','plan_sha256','released_at','future_grant','actual_CTests','GPU_used','model_inference')}
 journal=read(root/'workspace/build/commands.json')
 if journal is not None:
  out['completed_build_commands']=[{k:row.get(k)for k in('name','actual_exit_code')}for row in journal]
 receipt=read(root/'workspace/build/build-receipt.json')
 if receipt is not None:out['build_receipt']={k:receipt.get(k)for k in('passed','actual_CTests','normal_hint_image_sha256','GPU_used','model_inference','actual_normal_model_GPU_test','normal_artifact_promoted')}
print(json.dumps(out))
'''.replace('PARAMETERS', repr(parameters)).replace('WANT', repr(want))
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
record = dict(actual_exit_code=result.returncode, read_only=True, new_GPU_work=False,
    local_reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), future_grant=False)
if result.returncode == 0: record['observed'] = json.loads(result.stdout)
else: record['stderr'] = result.stderr.decode(errors='replace')
with (H / ('actual-build-status-' + stamp + '.json')).open('x') as output:
    json.dump(record, output, indent=2);output.write('\n')
print(json.dumps(record, indent=2))
raise SystemExit(result.returncode)
