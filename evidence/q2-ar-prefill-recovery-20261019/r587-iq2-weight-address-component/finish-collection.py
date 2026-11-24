# SPDX-License-Identifier: MIT
"""Resume metadata transport only; retain failed gzip and exact full-array replay."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

p=read(H/'window-plan.json');want=sha(H/'window-plan.json')
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'collection-replay-thermal/result.json')['child_exit_code']==1
assert 'timed out after 180 seconds'in(H/'collection-replay-thermal/command.log').read_text()
assert not(H/'metadata-transfer-exit.json').exists()and not(H/'external-check.json').exists()
put(H/'initial-metadata-timeout.json',dict(actual_collection_exit_code=1,
    reason='gzip metadata transport exceeded180s after all GPUcommands/review/keeper0',
    original_collector_sha256=sha(H/'collect.py'),partial_archive_bytes=(H/'metadata.tar.gz').stat().st_size,
    partial_archive_sha256=sha(H/'metadata.tar.gz'),partial_archive_is_not_qualification_evidence=True,
    original_error_and_partial_retained=True,new_GPU_work=False))
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
code='''from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time
root=Path(ROOT);plan=json.loads((root/'plan.json').read_text())
assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==WANT
assert json.loads((root/'release.json').read_text())['future_grant']is False
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
old=['tar','--hard-dereference','-czf','-','--exclude=arrays.bin.gz','-C',str(root.parent),root.name]
for path in Path('/proc').glob('[0-9]*'):
 try:assert(path/'cmdline').read_bytes().decode().rstrip('\\0').split('\\0')!=old,'Prior exact archive process still live'
 except(OSError,UnicodeDecodeError):pass
sensors=[x for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for x in d.glob('temp*_input')]
assert sensors
peak=0
def sample():
 global peak
 values=[int(x.read_text())/1000 for x in sensors];assert all(-20<v<=100 for v in values),'CPU100Cbound';peak=max(peak,*values)
def stop(number,frame):raise RuntimeError('Owned metadata supervisor signal'+str(number))
for sig in [signal.SIGHUP,signal.SIGTERM,signal.SIGALRM]:signal.signal(sig,stop)
signal.alarm(350);sample();started=time.monotonic()
argv=['nice','-n','10','tar','--hard-dereference','-I','/usr/bin/zstd -q -T1 -1 --long=27','-cf','-','--exclude=arrays.bin.gz','-C',str(root.parent),root.name]
child=subprocess.Popen(argv,stdout=sys.stdout.buffer,stderr=subprocess.PIPE,start_new_session=True,env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1'))
identity=int(Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()[19]);error=None
print(json.dumps(dict(event='owned_metadata_archive_started',pid=child.pid,start_ticks=identity,argv=argv)),file=sys.stderr,flush=True)
try:
 while child.poll()is None:
  sample()
  if time.monotonic()-started>300:raise TimeoutError('Owned metadata300sbound')
  time.sleep(.5)
except BaseException as exc:error=repr(exc)
finally:
 if child.poll()is None:
  assert int(Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()[19])==identity
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
 _,err=child.communicate();signal.alarm(0)
 print(json.dumps(dict(event='owned_metadata_archive_complete',actual_exit_code=child.returncode,error=error,CPU_peak_C=peak,elapsed_s=time.monotonic()-started,stderr=err.decode(errors='replace'))),file=sys.stderr,flush=True)
sys.exit(1 if error else child.returncode)
'''.replace('ROOT',repr(remote)).replace('WANT',repr(want))
with(H/'metadata.tar.zst').open('xb')as out:
    transfer=subprocess.run(ssh+['python3 -B -'],input=code.encode(),stdout=out,stderr=subprocess.PIPE,timeout=390)
with(H/'metadata-zstd-transfer.stderr').open('xb')as f:f.write(transfer.stderr)
put(H/'metadata-zstd-transfer-exit.json',dict(actual_exit_code=transfer.returncode,new_GPU_work=False,raw_arrays_collected=False))
assert transfer.returncode==0,transfer.stderr
decoder=subprocess.Popen(['/usr/bin/zstd','-q','-d','-c',str(H/'metadata.tar.zst')],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
try:
    with tarfile.open(fileobj=decoder.stdout,mode='r|')as archive:
        for member in archive:
            assert member.name==p['label']or member.name.startswith(p['label']+'/')
            assert '..'not in Path(member.name).parts and(member.isfile()or member.isdir())
            assert not member.issym()and not member.islnk()
            archive.extract(member,H,filter='data')
    while decoder.stdout.read(1024*1024):pass
    decoder.stdout.close();stderr=decoder.stderr.read();assert decoder.wait()==0,stderr
finally:
    if decoder.poll()is None:decoder.terminate();decoder.wait(timeout=10)
# Keep the exact already-reviewed metadata verification and independent full CPU
# replay. The only text substitution is the new transport archive filename.
source=(H/'collect.py').read_text();at=source.index("root=H/p['label'];strong,release=")
fragment=source[at:].replace("H/'metadata.tar.gz'","H/'metadata.tar.zst'")
put(H/'metadata-resume-contract.json',dict(passed=True,original_collector_sha256=sha(H/'collect.py'),
    original_GPU_commands_and_frozen_reviewer_unchanged=True,only_transport_and_archive_filename_changed=True,
    exact_full_array_replay_body_reused=True,new_GPU_work=False,raw_arrays_retained_remote=True))
exec(compile(fragment,str(H/'collect.py')+':post-transport-unchanged-replay','exec'),globals())
