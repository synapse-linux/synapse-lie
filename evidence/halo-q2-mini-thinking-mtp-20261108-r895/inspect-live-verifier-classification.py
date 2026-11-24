# SPDX-License-Identifier: MIT
"""Read current native verifier evidence without changing its reward or task."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
off = HOME.parent/'halo-q2-mini-nothink-mtp-20261108-r893'
PIN = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
assert hashlib.sha256((off/'window-plan.json').read_bytes()).hexdigest() == PIN
module_path = ROOT/'tools/qualification/mini_verifier_evidence.py'
module_raw = module_path.read_bytes()
module_pin = hashlib.sha256(module_raw).hexdigest()
source = r'''import datetime,hashlib,json
from pathlib import Path
MODULE_SOURCE=MODULE_TEXT
assert hashlib.sha256(MODULE_SOURCE.encode()).hexdigest()==MODULE_PIN
namespace={};exec(compile(MODULE_SOURCE,'pinned_mini_verifier_evidence.py','exec'),namespace)
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261108-r893')
sha=lambda raw:hashlib.sha256(raw).hexdigest()
assert sha((base/'plan.json').read_bytes())==PLAN_PIN
plan=json.loads((base/'plan.json').read_bytes())
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot_id']
def bounded(path):
 assert path.is_file() and not path.is_symlink() and path.stat().st_size<=namespace['MAX_BYTES']
 assert path.resolve().is_relative_to(base.resolve())
 return path.read_bytes()
rows=[]
for job in plan['evaluation']['jobs']:
 paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/result.json'))
 if not paths:continue
 assert len(paths)==1
 path=paths[0];native_raw=bounded(path);native=json.loads(native_raw)
 if not native.get('finished_at') or native.get('exception_info') is not None:continue
 if (native.get('verifier_result') or {}).get('rewards',{}).get('reward')!=0:continue
 task=job['task'];assert native['task_name'] in(task,'terminal-bench/'+task)
 folder=path.parent/'verifier'
 script_name='tasks/'+task+'/tests/test.sh'
 script=bounded(base/'q2/benchmark'/script_name)
 assert sha(script)==plan['benchmark_source_manifest']['files'][script_name]
 stdout=bounded(folder/'test-stdout.txt') if (folder/'test-stdout.txt').exists() else b''
 ctrf=bounded(folder/'ctrf.json') if (folder/'ctrf.json').exists() else None
 summary=namespace['ctrf_summary'](json.loads(ctrf)) if ctrf is not None else None
 observed=namespace['bootstrap_observation'](stdout.decode(errors='replace'),script.decode(),ctrf is not None)
 result=namespace['classify'](False,None,observed,summary)
 assert bounded(path)==native_raw
 rows.append(dict(task=task,native_receipt_sha256=sha(native_raw),script_sha256=sha(script),
  stdout_sha256=sha(stdout),CTRF_sha256=sha(ctrf)if ctrf is not None else None,
  native_reward=0,native_exception_type=None,**result,bootstrap_observation=observed,native_CTRF_summary=summary))
assert len(rows)>=4
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 classifier_source_sha256=MODULE_PIN,actual_plan_sha256=PLAN_PIN,tasks=rows,
 timing_or_quality_gain_claimed=False,live_read_is_not_final_collection=True,
 native_rewards_unchanged=True,new_GPU_work=False,new_model_request=False,
 harness_or_runtime_modified=False,raw_private_text_exported=False,future_grant=False)))
'''
for key, value in {'MODULE_TEXT': module_raw.decode(), 'MODULE_PIN': module_pin, 'PLAN_PIN': PIN}.items():
    source = source.replace(key, repr(value))
ast.parse(source)
argv = ['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
        'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=45)
record = dict(actual_exit_code=result.returncode, read_only=True,
    observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    classifier_source_sha256=module_pin,sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    stderr_sha256=hashlib.sha256(result.stderr).hexdigest(),stderr_bytes=len(result.stderr))
if result.returncode == 0:
    record['observation'] = json.loads(result.stdout)
else:
    record['stdout_sha256'] = hashlib.sha256(result.stdout).hexdigest()
    record['stdout_bytes'] = len(result.stdout)
with (HOME/'original-live-verifier-replay.json').open('x') as stream:
    json.dump(record,stream,indent=2);stream.write('\n')
print(json.dumps(dict(actual_exit_code=result.returncode,record='original-live-verifier-replay.json')))
raise SystemExit(result.returncode)
