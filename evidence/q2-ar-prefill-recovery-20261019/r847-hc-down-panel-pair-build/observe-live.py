# SPDX-License-Identifier: MIT
"""Read the same exact keeper; observation failure never restarts work."""
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent


def main():
    p=json.loads((H/'masked-build-plan.json').read_bytes())
    want=hashlib.sha256((H/'masked-build-plan.json').read_bytes()).hexdigest()
    source='p='+repr(p)+'\nwant='+repr(want)+'\n'+r'''
import datetime,hashlib,json,time
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
a=json.loads((r/'admission.json').read_bytes())
f=Path('/proc',str(a['supervisor_pid']),'stat')
live=False
if f.exists():
 fields=f.read_text().rsplit(') ',1)[1].split()
 live=fields[0]not in('Z','X')and int(fields[19])==a['supervisor_start_ticks']
result=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=p['label'],
 plan_sha256=want,admission=a,keeper_live=live,KFD=[q.name for q in Path('/sys/class/kfd/kfd/proc').iterdir()])
for name in ['workspace/build/commands.json','workspace/build/CTest.xml','build-case-result.json',
 'independent-review.json','strong-closure.json','release.json']:
 path=r/name
 if path.is_file():
  raw=path.read_bytes()
  if name.endswith('.xml'):result[name]=dict(bytes=len(raw),tail=raw.decode(errors='replace')[-1200:])
  else:
   try:d=json.loads(raw)
   except json.JSONDecodeError:result[name]=dict(partial_write_observed=True);continue
   if name.endswith('commands.json'):result[name]=[dict(label=x['label'],actual_exit_code=x['actual_exit_code'])for x in d]
   elif name=='strong-closure.json':result[name]=dict(passed=d['passed'],error=d.get('error'),artifact_hashes=len(d['artifact_hashes']))
   else:result[name]=d
result['build_stdout_tail']=(r/'build.stdout.log').read_text(errors='replace')[-1800:]if(r/'build.stdout.log').exists()else''
result['build_stderr_tail']=(r/'build.stderr.log').read_text(errors='replace')[-2200:]if(r/'build.stderr.log').exists()else''
print(json.dumps(result))
'''
    child=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],
        input=source.encode(),capture_output=True,timeout=45)
    stamp=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (H/('live-'+stamp+'.json')).write_text(json.dumps(dict(actual_exit_code=child.returncode,
        stdout=child.stdout.decode(errors='replace'),stderr=child.stderr.decode(errors='replace')),indent=2)+'\n')
    print(child.stdout.decode(errors='replace'));print(child.stderr.decode(errors='replace'))
    raise SystemExit(child.returncode)


if __name__=='__main__':main()
