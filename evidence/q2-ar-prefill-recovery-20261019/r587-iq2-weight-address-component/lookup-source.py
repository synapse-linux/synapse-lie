# SPDX-License-Identifier: MIT
import hashlib,json,shutil,signal,subprocess,os
from pathlib import Path
signal.alarm(35)
raw=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl').read_bytes();tail=json.loads(raw.splitlines()[-1]);r=Path(tail['receipt']);s=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf').stat()
env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
version=subprocess.run(['/opt/rocm/bin/rocprofv3','--version'],env=env,capture_output=True,text=True,timeout=15)
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=hashlib.sha256(raw).hexdigest(),tail=tail,release_sha256=sha(r),strong_sha256=sha(r.parent/'strong-closure.json'),kfd=[q.name for q in Path('/sys/class/kfd/kfd/proc').iterdir()],model_stat=dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(str(r.parent)).free,CPU_mC=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')],CPU=Path('/proc/cpuinfo').read_text().split('model name')[1].splitlines()[0],numpy_version=__import__('numpy').__version__,profiler_exit=version.returncode,profiler_version=version.stdout+version.stderr,installed_files=[dict(path=x,sha256=sha(x))for x in ['/opt/rocm/bin/rocprofv3','/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0']])))
