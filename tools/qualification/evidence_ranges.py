# SPDX-License-Identifier: MIT
"""Resumable, hash-verified read-only evidence transfer; no workload rerun."""
import concurrent.futures,hashlib,json,os,shlex,signal,struct,subprocess,threading,time,sys
from pathlib import Path
CHUNK=1048576

def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

class Sink:
 def __init__(self,path,state,identity,size):
  self.path=Path(path);self.state=Path(state);self.identity=identity;self.size=size
  self.lock=threading.Lock();self.done={};self.invalidated=[]
  if self.path.is_symlink()or self.state.is_symlink():raise ValueError('Symlink evidence receiver')
  if any(p.exists()and not p.is_file()for p in [self.path,self.state]):raise ValueError('Nonregular evidence receiver')
  self.fd=os.open(self.path,os.O_RDWR|os.O_CREAT|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
  if self.state.exists():
   x=json.loads(self.state.read_text())
   if x['identity']!=identity or x['size']!=size or x['chunk_bytes']!=CHUNK:
    os.close(self.fd);raise ValueError('Receiver identity differs')
   for key,value in x['chunks'].items():
    index=int(key);n=min(CHUNK,size-index*CHUNK)
    if index<0 or n<=0:
     os.close(self.fd);raise ValueError('Invalid checkpoint range')
    if hashlib.sha256(os.pread(self.fd,n,index*CHUNK)).hexdigest()==value:self.done[index]=value
    else:self.invalidated.append(index)
 def save(self):
  os.fsync(self.fd);tmp=self.state.with_name(self.state.name+'.new-'+str(time.time_ns()))
  with tmp.open('x')as f:json.dump(dict(identity=self.identity,size=self.size,chunk_bytes=CHUNK,chunks=self.done,invalidated_chunks=self.invalidated),f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
  os.replace(tmp,self.state)
 def accept(self,offset,digest,data,allowed):
  index=offset//CHUNK;n=min(CHUNK,self.size-offset)
  if offset%CHUNK or index not in allowed or len(data)!=n or n<=0 or hashlib.sha256(data).digest()!=digest:raise ValueError('Range/frame/digest differs')
  with self.lock:
   if index in self.done:raise ValueError('Duplicate range')
   written=os.pwrite(self.fd,data,offset)
   if written!=n:raise ValueError('Short evidence write')
   self.done[index]=digest.hex()
   if len(self.done)%8==0:self.save()
 def close(self):
  with self.lock:self.save();os.close(self.fd)

def remote_source(root,identity,indices,seconds):
 return '''import hashlib,json,os,signal,struct,sys
from pathlib import Path
os.environ.update(ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
root=Path(ROOT);expected=IDENTITY;indices=INDICES
signal.alarm(SECONDS)
fd=os.open(root/'arrays.bin.gz',os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
def stat():
 s=os.fstat(fd);return dict(bytes=s.st_size,device=s.st_dev,inode=s.st_ino,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
assert stat()==expected['source_stat']
assert hashlib.sha256((root/'strong-closure.json').read_bytes()).hexdigest()==expected['strong_sha256']
try:
 for index in indices:
  offset=index*1048576;n=min(1048576,expected['bytes']-offset);data=os.pread(fd,n,offset);assert len(data)==n
  sys.stdout.buffer.write(struct.pack('<QI32s',offset,n,hashlib.sha256(data).digest()));sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
 assert stat()==expected['source_stat']
finally:os.close(fd)
'''.replace('ROOT',repr(str(root))).replace('IDENTITY',repr(identity)).replace('INDICES',repr(indices)).replace('SECONDS',str(seconds))

def read_exact(stream,n):
 data=bytearray()
 while len(data)<n:
  block=stream.read(n-len(data))
  if not block:raise EOFError('Incomplete evidence frame')
  data.extend(block)
 return bytes(data)

def run(directory):
 H=Path(directory).resolve()
 p=json.loads((H/'window-plan.json').read_text());root=H/p['label'];strong=json.loads((root/'strong-closure.json').read_text())
 meta=json.loads((H/'bulk-source-identity.json').read_text());source=meta['source_files']['arrays.bin.gz'];size=source['bytes'];want=strong['artifact_hashes']['arrays.bin.gz']
 identity=dict(source_stat=source,strong_sha256=meta['strong_sha256'],sha256=want,bytes=size,label=p['label'])
 assert sha(root/'strong-closure.json')==identity['strong_sha256']and json.loads((H/'metadata-verification.json').read_text())['passed']
 final=root/'arrays.bin.gz'
 if final.exists():
  assert not final.is_symlink()and final.stat().st_size==size and sha(final)==want
  print(json.dumps(dict(passed=True,complete=True,already_verified=True)));return 0
 sink=Sink(root/'arrays.bin.gz.part',H/'range-checkpoint.json',identity,size)
 indices=[i for i in range((size+CHUNK-1)//CHUNK)if i not in sink.done];initial=sum(min(CHUNK,size-i*CHUNK)for i in sink.done)
 children=[];children_lock=threading.Lock();records=[];started=time.monotonic();seconds=900
 def worker(index,work):
  if not work:return dict(worker=index,actual_exit_code=0,frames=0)
  code=remote_source(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label'],identity,work,seconds)
  argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','IPQoS=none','-o','Compression=no','-c','aes128-gcm@openssh.com','paperboy@192.168.5.157','python3 -B -c '+shlex.quote(code)]
  frames=0;error=None;allowed=set(work)
  with (H/('range-worker-'+str(index)+'-'+str(time.time_ns())+'.stderr')).open('xb')as err:
   child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=err)
   with children_lock:children.append(child)
   try:
    for expected_index in work:
     offset,n,digest=struct.unpack('<QI32s',read_exact(child.stdout,44))
     if offset!=expected_index*CHUNK or n!=min(CHUNK,size-offset):raise ValueError('Unexpected frame range')
     data=read_exact(child.stdout,n);sink.accept(offset,digest,data,allowed);frames+=1
    if child.stdout.read(1):raise ValueError('Trailing transport bytes')
   except BaseException as exc:error=repr(exc)
   finally:
    if child.poll()is None and error:child.terminate()
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
  return dict(worker=index,actual_exit_code=child.returncode,frames=frames,error=error)
 with concurrent.futures.ThreadPoolExecutor(max_workers=8)as pool:
  futures=[pool.submit(worker,i,indices[i::8])for i in range(8)];next_report=started
  while not all(f.done()for f in futures):
   now=time.monotonic()
   if now>=next_report:
    with sink.lock:done_bytes=sum(min(CHUNK,size-i*CHUNK)for i in sink.done);count=len(sink.done)
    print(json.dumps(dict(event='range_collection_active',elapsed_s=round(now-started,3),verified_bytes=done_bytes,total_bytes=size,verified_chunks=count,new_bytes=done_bytes-initial)),flush=True);next_report=now+20
   if now-started>seconds+40:
    with children_lock:
     for child in children:
      if child.poll()is None:child.terminate()
   time.sleep(.5)
  records=[f.result()if not f.exception()else dict(error=repr(f.exception()),actual_exit_code=None)for f in futures]
 completed=len(sink.done)==(size+CHUNK-1)//CHUNK;sink.close()
 passed=completed and sha(sink.path)==want
 if passed:os.rename(sink.path,final)
 result=dict(passed=passed,complete=completed,bytes_verified=sum(min(CHUNK,size-i*CHUNK)for i in sink.done),total_bytes=size,new_bytes=sum(min(CHUNK,size-i*CHUNK)for i in sink.done)-initial,seconds=time.monotonic()-started,workers=records,whole_sha256=sha(final)if passed else None,expected_sha256=want,GPU_used=False,workload_rerun=False)
 output=H/('range-pass-'+str(time.time_ns())+'.json');output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result),flush=True);return 0 if passed else 3
if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit(2)
 raise SystemExit(run(sys.argv[1]))
