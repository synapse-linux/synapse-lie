# SPDX-License-Identifier: MIT
"""Bounded, read-only progress from this original run; never a result gate."""
import datetime,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
code='''import hashlib,json,os,signal,stat
from pathlib import Path
signal.alarm(25)
p=PLAN;want=WANT
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
events=[json.loads(x) for x in (r/'keeper-progress.jsonl').read_text().splitlines()]
done=[x for x in events if x['event']=='case_complete'];index=len(done)
assert [x['index'] for x in done]==list(range(index))
current=p['case_specs'][index] if index<len(p['case_specs']) else None
frontier=None;read_bytes=0;offset=None;partial_last_line=False
if current:
 f=r/(str(index)+'-'+current['name']+'.jsonl')
 if f.exists():
  fd=os.open(f,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
  try:
   info=os.fstat(fd);assert stat.S_ISREG(info.st_mode)
   offset=max(0,info.st_size-3*1024*1024);os.lseek(fd,offset,os.SEEK_SET)
   raw=os.read(fd,3*1024*1024);read_bytes=len(raw);partial_last_line=not raw.endswith(b'\\n')
  finally:os.close(fd)
  lines=raw.splitlines()
  if offset and lines:lines=lines[1:]
  if partial_last_line and lines:lines=lines[:-1]
  for line in reversed(lines):
   if b'"walk_point"' not in line[:80]:continue
   row=json.loads(line);assert row['event']=='walk_point'
   n=row['prompt_tokens'];assert type(n) is int and 2048<=n<=262144 and n%2048==0
   frontier=dict(context=n,point=row['point'],output_tokens=row['output_tokens'],
      warmup=current['warmup'],measured=current['measured']);break
owned=[]
for item in Path('/sys/class/kfd/kfd/proc').iterdir():
 try:
  exe=Path('/proc')/item.name/'exe'
  if current and os.readlink(exe)==str(r/current['binary']):
   fields=(Path('/proc')/item.name/'stat').read_text().rsplit(') ',1)[1].split()
   owned.append(dict(pid=int(item.name),start_ticks=int(fields[19]),executable=str(r/current['binary'])))
 except FileNotFoundError:pass
print(json.dumps(dict(plan_sha256=want,current_case=current['name'] if current else None,
 completed_cases=done,latest_complete_frontier_in_bounded_tail=frontier,
 bytes_read=read_bytes,tail_offset=offset,partial_last_line=partial_last_line,
 actual_owned_GPU_clients=owned,performance_result_claimed=False,restarted=False,
 release_present=(r/'release.json').exists())))
'''.replace('PLAN',repr(p)).replace('WANT',repr(want))
q=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
    'paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=40)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H/('frontier-observation-'+stamp+'.json')).write_text(json.dumps(dict(actual_exit_code=q.returncode,stdout=q.stdout.decode(errors='replace'),stderr=q.stderr.decode(errors='replace'),metadata_only=True),indent=2)+'\n')
print(q.stdout.decode());print(q.stderr.decode());raise SystemExit(q.returncode)
