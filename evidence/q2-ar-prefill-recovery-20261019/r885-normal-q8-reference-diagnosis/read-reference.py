# SPDX-License-Identifier: MIT
"""Read-only CMake source/hash projection; no target files, build or GPU use."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
E = H.parent
old = E / 'r874-q8-weight-hint-normal-build'
raw = (old / 'masked-build-plan.json').read_bytes()
plan, want = json.loads(raw), hashlib.sha256(raw).hexdigest()
p = {k: plan[k] for k in ('label', 'boot_id', 'registry_path')}
source = r'''import hashlib,json,os,signal,subprocess,time
from pathlib import Path
p=PARAMETERS;want=WANT
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==want
registry=Path(p['registry_path']).read_bytes();tail=json.loads(registry.splitlines()[-1])
assert tail['event']=='window_release'and tail['label']==p['label']
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
w=root/'workspace'
test=w/'tests/qwen_attention_tagged_model_recipe.cmake'
raw=test.read_bytes();marker=b'string(SHA256 native_reference_sha'
assert raw.count(marker)==1
prefix=raw.split(marker)[0]
suffix=r"""
string(SHA256 code_sha "${code}")
string(SHA256 reference_sha "${restored}")
message(STATUS "LIE_REFERENCE_CODE_SHA=${code_sha}")
message(STATUS "LIE_REFERENCE_BEFORE_SHA=${reference_sha}")
string(REPLACE "    auto kv = lie_gufo::unbound_matrix_view(l.attn_qkv);\n" "    auto kv = l.attn_qkv;\n" historic "${restored}")
string(REPLACE "  DeviceTensor view = lie_gufo::unbound_matrix_view(model_->output());\n" "  DeviceTensor view = model_->output();\n" historic "${historic}")
string(SHA256 historic_sha "${historic}")
message(STATUS "LIE_REFERENCE_THREE_VIEWS_REVERSED_SHA=${historic_sha}")
"""
script=prefix+suffix.encode()
fd=os.memfd_create('owned-readonly-reference',0)
os.write(fd,script);os.lseek(fd,0,os.SEEK_SET)
argv=['/usr/bin/cmake','-DREPOSITORY='+str(w),'-P','/proc/self/fd/'+str(fd)]
child=subprocess.Popen(argv,pass_fds=(fd,),stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,
 env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',LC_ALL='C'))
fields=Path('/proc',str(child.pid),'stat').read_text().rsplit(') ',1)[1].split()
owned=dict(pid=child.pid,start_ticks=int(fields[19]),group=int(fields[2]))
start=time.monotonic();peak=0;error=None
try:
 while child.poll()is None:
  sensors=[int(f.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')
    if(d/'name').read_text().strip()=='k10temp'for f in d.glob('temp*_input')]
  assert sensors and max(sensors)<=98000
  peak=max(peak,*sensors)
  assert time.monotonic()-start<180
  time.sleep(.2)
except BaseException as exc:error=type(exc).__name__
finally:
 if child.poll()is None:
  fields=Path('/proc',str(child.pid),'stat').read_text().rsplit(') ',1)[1].split()
  assert int(fields[19])==owned['start_ticks']and int(fields[2])==owned['group']==child.pid
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 output,stderr=child.communicate();os.close(fd)
assert Path(p['registry_path']).read_bytes()==registry
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
values={}
for line in output.decode().splitlines():
 if line.startswith('-- LIE_REFERENCE_'):
  key,value=line[3:].split('=',1)
  assert len(value)==64 and all(c in'0123456789abcdef'for c in value)
  values[key]=value
print(json.dumps(dict(actual_CMake_source_query_exit_code=child.returncode,error=error,
 source_recipe_sha256=hashlib.sha256(raw).hexdigest(),query_sha256=hashlib.sha256(script).hexdigest(),
 values=values,stdout_sha256=hashlib.sha256(output).hexdigest(),stderr_sha256=hashlib.sha256(stderr).hexdigest(),
 CPU_peak_mc=peak,elapsed_s=time.monotonic()-start,owned_child=owned,
 target_file_written=False,model_payload_read_or_hashed=False,GPU_used=False,build=False,
 registry_unchanged=True,future_grant=False)))
raise SystemExit(child.returncode if not error else 1)
'''.replace('PARAMETERS', repr(p)).replace('WANT', repr(want))
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=210)
record = dict(actual_exit_code=result.returncode, local_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              remote_source_sha256=hashlib.sha256(source.encode()).hexdigest(), future_grant=False)
if result.returncode == 0: record['observed'] = json.loads(result.stdout)
else: record['stderr'] = result.stderr.decode(errors='replace')
(H / 'actual-reference-query.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
raise SystemExit(result.returncode)
