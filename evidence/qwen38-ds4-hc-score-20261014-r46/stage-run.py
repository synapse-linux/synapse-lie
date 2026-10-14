import os,fcntl,json,hashlib,subprocess,tarfile,shutil
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark');job='qwen38-ds4-hc-score-20261014-r46';out=root/'evidence'/job;source=root/'capsules'/job
assert not out.exists() and not source.exists()
fd=os.open(root/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW);st=os.fstat(fd);assert(st.st_dev,st.st_ino)==(66306,35395086);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
st=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf').stat();assert(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(66306,34742053,147207127040,1789830972390000000)
os.close(fd)
archive=root/'evidence'/(job+'.tar.gz');assert hashlib.sha256(archive.read_bytes()).hexdigest()=='ce5af7be44d01c90b3632b437a0ac6c5a30d86349fe40cfdca32eed0e7222884'
out.mkdir()
with tarfile.open(archive) as t:t.extractall(out,filter='data')
assert hashlib.sha256((out/'plan.json').read_bytes()).hexdigest()=='36cd90edbe5414d4192bae7ee985895257d911f14c897960c0f170a543bfb059'
p=json.loads((out/'plan.json').read_text())
for n,h in p['sha256'].items():assert hashlib.sha256((out/n).read_bytes()).hexdigest()==h,n
subprocess.run(['cp','-a','--reflink=auto',str(root/'capsules'/p['base_capsule']),str(source)],check=True)
for n in p['source_overrides']:
 dest=source/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(out/'patch'/n,dest)
for n,v in json.loads((out/'source-manifest.json').read_text()).items():
 f=source/n
 if 'sha256' in v:assert hashlib.sha256(f.read_bytes()).hexdigest()==v['sha256'],n
 else:assert f.is_symlink(),n
window=out/'window';window.mkdir();shutil.copy2(out/'check.sh',window/'check.sh')
for i in range(3):shutil.copy2(out/f'case-{i}.ids',window/f'case-{i}.ids')
print('Verified source and preflight; starting bounded r46',flush=True)
r=subprocess.run(['python3',str(out/'window.py')]);post=subprocess.run(['python3',str(out/'postflight.py')])
print('runner_exit',r.returncode,'postflight_exit',post.returncode,flush=True)
print((window/'command.log').read_text()[-4000:],flush=True)
raise SystemExit(r.returncode or post.returncode)
