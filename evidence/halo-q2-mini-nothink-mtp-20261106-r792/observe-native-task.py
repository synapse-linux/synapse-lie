# SPDX-License-Identifier: MIT
"""Bounded read-only native task snapshot; no serving request or task mutation."""
import base64
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
assert len(sys.argv) == 2
TASK = sys.argv[1]
assert Path(TASK).name == TASK and TASK not in ('.', '..')
assert sum(row['task'] == TASK for row in json.loads(
    (H / 'window-plan.json').read_bytes())['evaluation']['jobs']) == 1
PLAN_SHA = hashlib.sha256((H / 'window-plan.json').read_bytes()).hexdigest()
source = r'''import base64,datetime,hashlib,json,time
from pathlib import Path
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
raw=(base/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==WANT
plan=json.loads(raw)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot_id']
job,=[row for row in plan['evaluation']['jobs']if row['task']==TASK]
admission=json.loads((base/'admission.json').read_bytes())
def owner():
 p=Path('/proc',str(admission['supervisor_pid']),'stat').read_text().rsplit(') ',1)[1].split()
 assert int(p[19])==admission['supervisor_start_ticks']and p[0]not in ('Z','X')
 return dict(pid=admission['supervisor_pid'],start_ticks=int(p[19]),group=int(p[2]))
before=owner();assert not(base/'release.json').exists()
root=base/'q2/benchmark/jobs'/job['job_name'];files=[];total=0
assert root.is_dir()and not root.is_symlink()and root.resolve().is_relative_to(base.resolve())
for path in sorted(root.rglob('*')):
 if not path.is_file()or path.name not in ('trajectory.json','trial.log','result.json',
  'test-stdout.txt','test-stderr.txt','reward.json','reward.txt'):continue
 assert not path.is_symlink()and path.resolve().is_relative_to(root.resolve())
 for attempt in range(3):
  a=path.stat();assert a.st_size<=8*1024**2
  raw=path.read_bytes();b=path.stat()
  if (a.st_ino,a.st_size,a.st_mtime_ns)==(b.st_ino,b.st_size,b.st_mtime_ns)and len(raw)==a.st_size:break
  if attempt==2:raise RuntimeError('Native task file changed during bounded observation')
  time.sleep(.1)
 total+=len(raw);assert total<=16*1024**2
 files.append(dict(path=str(path.relative_to(root)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
  base64=base64.b64encode(raw).decode()))
assert len(files)<=10 and len([f for f in files if f['path'].endswith('/agent/trajectory.json')])==1
after=owner();assert before==after
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 task=TASK,job=job,keeper=after,plan_sha256=WANT,files=files,read_only=True,
 new_GPU_work=False,new_serving_request=False,new_task=False,full_suite_collected=False,
 release_performed=False,original_harness_or_server_changed=False)))
'''.replace('LABEL', repr(H.name)).replace('WANT', repr(PLAN_SHA)).replace('TASK', repr(TASK))
compile(source, 'bounded-read-only-native-task', 'exec')
command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
child = subprocess.run(command, input=source.encode(), capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
destination = H / ('native-task-' + TASK + '-' + stamp)
destination.mkdir()
receipt = dict(actual_exit_code=child.returncode, stderr=child.stderr.decode(errors='replace'),
    read_only=True, new_GPU_work=False, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if child.returncode == 0:
    observed = json.loads(child.stdout)
    for entry in observed['files']:
        raw = base64.b64decode(entry.pop('base64'), validate=True)
        assert len(raw) == entry['bytes'] and hashlib.sha256(raw).hexdigest() == entry['sha256']
        relative = Path(entry['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        file = destination / 'original' / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open('xb') as output:
            output.write(raw)
    receipt['observed'] = observed
with (destination / 'read-only-receipt.json').open('x') as output:
    json.dump(receipt, output, indent=2); output.write('\n')
print(json.dumps(dict(actual_exit_code=child.returncode, directory=str(destination),
    read_only=True, new_GPU_work=False, source_changed=False)))
raise SystemExit(child.returncode)
