# SPDX-License-Identifier: MIT
"""Observe this exact original launcher, then collect once; never restart work."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');want=(H/'window-plan.sha256').read_text().strip();assert sha(H/'window-plan.json')==want
assert p['label']=='lie-q8-normal-delivery-model256k-20261108-r888'
assert not(H/'automatic-collection-result.json').exists()
launcher_pid=775992;launcher_start=32381882

def identity(pid):
 try:fields=Path('/proc',str(pid),'stat').read_text().rsplit(') ',1)[1].split()
 except(FileNotFoundError,ProcessLookupError):return None
 return None if fields[0]in('Z','X')else int(fields[19])

assert identity(launcher_pid)==launcher_start,'Original launcher is not live; do not assume a wait'
start=time.monotonic();deadline=start+p['whole_seconds']+1200
source_pins={n:sha(H/n)for n in ['window-plan.json','window-plan.sha256','collect.py','safe-extraction.py','external-check.py']}
(H/'automatic-collection-start.json').write_text(json.dumps(dict(pid=os.getpid(),start_ticks=identity(os.getpid()),
 observed_original_launcher_pid=launcher_pid,observed_original_launcher_start_ticks=launcher_start,
 plan_sha256=want,source_sha256=source_pins,new_GPU_work=False,restart=False,future_grant=False),indent=2)+'\n')
next_beat=start
while not(H/'actual-window-driver-result.json').is_file():
 now=time.monotonic()
 if now>deadline:raise TimeoutError('Original terminal receipt deadline; no restart or collection')
 live=identity(launcher_pid)
 if live is not None and live!=launcher_start:raise RuntimeError('Original launcher PID reused; no restart')
 if now>=next_beat:print(json.dumps(dict(event='waiting_for_original_terminal_receipt',original_launcher_live=live==launcher_start,elapsed_s=now-start)),flush=True);next_beat=now+60
 time.sleep(2)
for n,pin in source_pins.items():assert sha(H/n)==pin,n
assert sha(H/'collect.py')==p['analysis_source_sha256'][str((H/'collect.py').relative_to(R))]
driver=read(H/'actual-window-driver-result.json')
assert driver['identity']['pid']==launcher_pid and driver['identity']['start_ticks']==launcher_start
while identity(launcher_pid)==launcher_start:
 if time.monotonic()>deadline:raise TimeoutError('Original launcher retirement deadline')
 time.sleep(.2)
argv=[sys.executable,'-B',str(R/'tools/thermal-run.py'),'--output',str(H/'automatic-collection-thermal'),
 '--limit-c','98','--timeout','1800','--',sys.executable,'-B',str(H/'collect.py')]
with(H/'automatic-collection.stdout').open('xb')as out,(H/'automatic-collection.stderr').open('xb')as err:
 code=subprocess.run(argv,cwd=R,stdout=out,stderr=err,timeout=1830).returncode
record=dict(actual_collection_wrapper_exit_code=code,original_driver_exit_code=driver['actual_child_exit_code'],
 plan_sha256=want,elapsed_s=time.monotonic()-start,new_GPU_work=False,restart=False,future_grant=False)
(H/'automatic-collection-result.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
raise SystemExit(code)
