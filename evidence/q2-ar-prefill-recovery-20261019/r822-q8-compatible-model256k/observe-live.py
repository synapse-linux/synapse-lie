# SPDX-License-Identifier: MIT
"""Read-only current PID/start and case observations; never a restart authority."""
import datetime
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
p = json.loads((H / 'window-plan.json').read_bytes())
code = '''import datetime,json,os
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
def identity(pid):
 try:
  text=(Path('/proc')/str(pid)/'stat').read_text().rsplit(') ',1)[1].split()
  return dict(pid=pid,start_ticks=int(text[19]),group=int(text[2]),state=text[0])
 except FileNotFoundError:return None
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),future_grant=False)
for name in ('admission.json','release.json'):
 f=r/name
 if f.is_file():out[name]=json.loads(f.read_bytes())
if 'admission.json' in out:
 a=out['admission.json'];i=identity(a['supervisor_pid'])
 out['supervisor_live_identity']=i
 out['supervisor_exact_identity_live']=i is not None and i['start_ticks']==a['supervisor_start_ticks'] and i['state']!='Z'
out['KFD_live_identities']=[identity(int(f.name))for f in Path('/sys/class/kfd/kfd/proc').iterdir()]
out['terminal_cases']={f.name:json.loads(f.read_bytes())for f in sorted(r.glob('*-exit.json'))}
out['started_cases']=[f.name for f in sorted(r.glob('*-command.json'))]
out['case_progress']={}
for f in sorted(r.glob('[0-9]-*.jsonl')):
 try:
  rows=[json.loads(x)for x in f.read_text().splitlines()if x.strip()]
  jobs=[x for x in rows if x.get('event')=='job']
  out['case_progress'][f.name]=dict(jobs=len(jobs),last_prompt_tokens=jobs[-1].get('prompt_tokens')if jobs else None,last_event=rows[-1].get('event')if rows else None)
 except (ValueError,FileNotFoundError):out['case_progress'][f.name]=dict(partial_read=True)
print(json.dumps(out))
'''.replace('LABEL', repr(p['label']))
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H / 'read-live.py').write_text('# SPDX-License-Identifier: MIT\n' + code)
r = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=code, text=True, capture_output=True, timeout=40)
(H / ('status-' + stamp + '.json')).write_text(json.dumps(dict(actual_exit_code=r.returncode,
    stdout=r.stdout, stderr=r.stderr), indent=2) + '\n')
print(r.stdout, end='')
print(r.stderr, end='')
raise SystemExit(r.returncode)
