# SPDX-License-Identifier: MIT
"""Read-only observation of one specific already-owned remote window."""
import json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
code=r'''import json,signal
from pathlib import Path
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-hc-up-panel-model256k-20261031-r647')
out=dict(root_exists=r.exists(),kfd=[int(p.name)for p in Path('/sys/class/kfd/kfd/proc').iterdir()])
for name in ('admission.json','release.json'):
 p=r/name
 if p.exists():out[name]=json.loads(p.read_text())
p=r/'keeper-progress.jsonl'
if p.exists():out['keeper_progress']=[json.loads(x)for x in p.read_text().splitlines()[-5:]]
out['CPU_mC']=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
a=out.get('admission.json');out['supervisor_live']=False
if a:
 s=Path('/proc')/str(a['supervisor_pid'])/'stat'
 if s.exists():
  raw=s.read_text().rsplit(') ',1)[1].split();out['supervisor_live']=int(raw[19])==a['supervisor_start_ticks'] and raw[0]!='Z'
out['recorded_identity_files']=[]
for p in sorted(r.glob('case-*.json')):
 if not p.name.endswith('.identity.json'):continue
 identity=json.loads(p.read_text());pid=identity.get('pid');s=Path('/proc')/str(pid)/'stat'
 if s.exists():
  raw=s.read_text().rsplit(') ',1)[1].split()
  out['recorded_identity_files'].append(dict(file=p.name,pid=pid,start_ticks=int(raw[19]),state=raw[0]))
out['kfd_details']=[]
for pid in out['kfd']:
 p=Path('/proc')/str(pid)
 try:
  raw=(p/'stat').read_text().rsplit(') ',1)[1].split()
  executable=(p/'exe').readlink()
  out['kfd_details'].append(dict(pid=pid,start_ticks=int(raw[19]),state=raw[0],
   parent=int(raw[1]),group=int(raw[2]),executable=str(executable),
   matches_this_window_executable=executable==r/'qwen-bench'))
 except FileNotFoundError:out['kfd_details'].append(dict(pid=pid,retired_during_observation=True))
out['case_reviews']={p.name:json.loads(p.read_text()) for p in r.glob('*-exit.json')}
out['file_sizes']={p.name:p.stat().st_size for p in r.glob('*.jsonl') if p.name!='tokens.jsonl'}
print(json.dumps(out))
'''
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
 '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,
 text=True,capture_output=True,timeout=40)
folder=H/'live-observations';folder.mkdir(exist_ok=True)
index=len(list(folder.glob('*.json')))+1
record=dict(actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
if result.returncode==0:record['observed']=json.loads(result.stdout)
(folder/(f'{index:04d}.json')).write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record['observed'] if result.returncode==0 else record),flush=True)
raise SystemExit(result.returncode)
