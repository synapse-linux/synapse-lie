# SPDX-License-Identifier: MIT
"""Foreground heartbeat and exact child status for one frozen GPU-masked build."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent

def proc_start(pid):
 try:return int(Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()[19])
 except FileNotFoundError:return None

def supervise(argv,stem,timeout,heartbeat=20):
 started=time.monotonic();rows=[];error=None;timed_out=False
 with (H/(stem+'-stdout.log')).open('xb')as out,(H/(stem+'-stderr.log')).open('xb')as err:
  child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
  identity=proc_start(child.pid);next_beat=started
  try:
   while child.poll()is None:
    now=time.monotonic()
    if now-started>=timeout:timed_out=True;raise TimeoutError('owned launcher deadline')
    if now>=next_beat:
     row=dict(event='local_launcher_active',pid=child.pid,start_ticks=identity,elapsed_s=round(now-started,3));rows.append(row);print(json.dumps(row),flush=True);next_beat=now+heartbeat
    time.sleep(.2)
  except BaseException as exc:error=repr(exc)
  finally:
   if child.poll()is None:
    if proc_start(child.pid)!=identity or os.getpgid(child.pid)!=child.pid:raise RuntimeError('owned child identity changed')
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:
     if proc_start(child.pid)!=identity:raise RuntimeError('owned child identity changed before kill')
     os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
   child.wait()
  result=dict(actual_child_exit_code=child.returncode,timeout=timed_out,error=error,elapsed_s=time.monotonic()-started,identity=dict(pid=child.pid,start_ticks=identity),heartbeats=len(rows),future_grant=False)
  (H/(stem+'-driver-result.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
  return result

def interrupted(number,_):raise RuntimeError(f'local driver received signal {number}')

if __name__=='__main__':
 for sig in [signal.SIGHUP,signal.SIGTERM,signal.SIGINT]:signal.signal(sig,interrupted)
 p=json.loads((H/'masked-build-plan.json').read_text());saved=json.loads((H/'launcher-inputs.json').read_text())
 for name,want in saved.items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==want,name
 assert hashlib.sha256((H/'masked-build-plan.json').read_bytes()).hexdigest()==(H/'masked-build-plan.sha256').read_text().strip()
 if sys.argv[1:]==['--check-plan']:
  print(json.dumps(dict(passed=True,GPU_used=False,plan_only=True)));raise SystemExit(0)
 assert not sys.argv[1:]
 result=supervise([sys.executable,'-B',str(H/'launch-build.py')],'actual-masked-build',p['whole_seconds']+600)
 raise SystemExit(124 if result['timeout']else 1 if result['error']else result['actual_child_exit_code'])
