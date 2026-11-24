# SPDX-License-Identifier: MIT
"""Read retained build/SDK inputs after Mini retirement; never stage or build."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[1]
K = R / 'evidence/q2-ar-prefill-recovery-20261019/r894-ssm-weight-stream-build-kit'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(H / 'actual-mini-predecessor.json') == 'dc423c5f42fe1bf8dc7e6c936cce989e3712998dcab0bab7b5439dd7dad14430'
prior = read(H / 'actual-mini-predecessor.json')
assert prior['original_tasks'] == 19 and prior['native_failures_preserved'] and not prior['quality_promoted']
inputs = read(H / 'explicit-build-inputs-current.json')['expected_file_inputs']
assert len(inputs) == 123 and all(len(v['expected_sha256']) == 64 for v in inputs.values())
expected = {n: v['expected_sha256'] for n, v in inputs.items()}
preparation = read(K / 'preparation.json')
assert sha(K / 'validation-fixture.json') == preparation['source_sha256']['validation-fixture.json']
installed = {r['path']: r['sha256'] for r in read(K / 'validation-fixture.json')['installed_files']}
for name in ('/usr/bin/ar', '/usr/bin/readelf', '/usr/bin/nm', '/usr/bin/objcopy'):
    expected.setdefault(name, installed.get(name))
for name in ('/opt/rocm/lib/libamdhip64.so', '/opt/rocm/lib/libhipblas.so',
             '/opt/rocm/lib/libhipblaslt.so', '/opt/rocm/lib/libhsa-runtime64.so',
             '/opt/rocm/lib/librocblas.so'):
    expected.setdefault(name, installed.get(name))
tree = ast.parse((K / 'build-controller.py').read_text())
helpers = next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and
               any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets))
selected = ('digest', 'sha_file', 'stat', 'kfd', 'group_members', 'thermal')
functions = {n.name: ast.get_source_segment(helpers, n) for n in ast.parse(helpers).body
             if isinstance(n, ast.FunctionDef) and n.name in selected}
assert set(functions) == set(selected)
source = 'import hashlib,json,os,shutil,subprocess,time\nfrom pathlib import Path\n'
source += '\n\n'.join(functions[n] for n in selected)
source += '\nPRIOR=' + repr(prior) + '\nEXPECTED=' + repr(expected) + '\n'
source += r'''
started=time.monotonic()
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==PRIOR['boot_id']
raw=Path(PRIOR['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==PRIOR['registry_tail']
assert sha_file(Path(PRIOR['remote_root'])/'release.json')==PRIOR['release_sha256']
assert sha_file(Path(PRIOR['remote_root'])/'strong-closure.json')==PRIOR['strong_sha256']
assert not kfd()
assert all(not group_members(r['process_group'])for r in PRIOR['owned_identities'])
for asset in PRIOR['model_assets'].values():assert stat(asset['path'])==asset['stat']
thermal(100000)
queries=[]
environment=os.environ.copy()
for name in ('LD_PRELOAD','LD_LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','LIBRARY_PATH',
             'CPATH','CPLUS_INCLUDE_PATH','C_INCLUDE_PATH','CC','CXX','CFLAGS','CXXFLAGS','CPPFLAGS','LDFLAGS'):
 environment.pop(name,None)
environment.update(PATH='/usr/bin:/bin:/opt/rocm/bin:/opt/rocm/llvm/bin',LC_ALL='C',
 HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
for compiler,options in [('/usr/bin/c++',['-print-prog-name=cc1plus','-print-prog-name=collect2','-print-prog-name=ld','-print-prog-name=as','-print-libgcc-file-name']),('/usr/bin/cc',['-print-prog-name=cc1'])]:
 for option in options:
  r=subprocess.run([compiler,option],env=environment,capture_output=True,text=True,timeout=15)
  queries.append(dict(argv=[compiler,option],actual_exit_code=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr))
  assert r.returncode==0
  value=r.stdout.strip();path=Path(value)if Path(value).is_absolute()else Path(shutil.which(value,path=environment['PATH'])or'')
  assert path.is_absolute()and path.is_file()
  EXPECTED.setdefault(str(path),None)
observed={};errors=[];bytes_read=0
for name,pin in sorted(EXPECTED.items()):
 assert time.monotonic()-started<150
 path=Path(name)
 assert path.is_absolute()and not any(part in('.aws','.ssh','.git')for part in path.parts)
 assert path.suffix.lower()not in('.gguf','.safetensors')
 assert any(path.resolve().is_relative_to(Path(prefix))for prefix in('/usr','/opt/rocm','/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run'))
 if not path.is_file():errors.append(dict(path=name,error='missing'));continue
 before=stat(path);resolved=str(path.resolve());assert 0<=before['bytes']<=512*1024**2
 bytes_read+=before['bytes'];assert bytes_read<=4*1024**3
 thermal(100000);value=sha_file(path)
 if stat(path)!=before or str(path.resolve())!=resolved:errors.append(dict(path=name,error='changed_during_read'))
 observed[name]=dict(**before,sha256=value,resolved_path=resolved,expected_sha256=pin,
  matched_historical_pin=(value==pin)if pin is not None else None)
 if pin is not None and value!=pin:errors.append(dict(path=name,error='historical_hash_mismatch'))
assert Path(PRIOR['registry_path']).read_bytes()==raw and not kfd()
for asset in PRIOR['model_assets'].values():assert stat(asset['path'])==asset['stat']
result=dict(passed=not errors,read_only=True,previous_registry_sha256=digest(raw),
 registry_tail=PRIOR['registry_tail'],boot_id=PRIOR['boot_id'],observed_files=observed,
 compiler_queries=queries,errors=errors,bytes_hashed=bytes_read,temperatures=thermal(100000),
 available_memory_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),
 disk_free_bytes=shutil.disk_usage(Path(PRIOR['remote_root']).parent).free,
 original_rocblas_full_hash_read=True,remote_stage=False,admitted=False,GPU_used=False,model_payload_read=False,future_grant=False)
print(json.dumps(result))
raise SystemExit(0 if result['passed']else 1)
'''
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
completed = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=170)
record = dict(actual_exit_code=completed.returncode, read_only=True,
              source_sha256=sha(Path(__file__)), remote_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
              predecessor_sha256=sha(H / 'actual-mini-predecessor.json'),
              reused_helper_sha256={n: hashlib.sha256(functions[n].encode()).hexdigest() for n in selected},
              stderr=completed.stderr.decode(errors='replace'), remote_stage=False, admitted=False,
              GPU_used=False, model_payload_read=False, future_grant=False)
try:
    record['observation'] = json.loads(completed.stdout)
except json.JSONDecodeError:
    record['stdout'] = completed.stdout.decode(errors='replace')
with (H / 'fresh-build-inputs-read.json').open('x') as output:
    json.dump(record, output, indent=2);output.write('\n')
observation = record.get('observation', {})
print(json.dumps(dict(actual_exit_code=completed.returncode, passed=observation.get('passed'),
    observed_file_count=len(observation.get('observed_files', {})), errors=observation.get('errors'),
    bytes_hashed=observation.get('bytes_hashed'), read_only=True, remote_stage=False,
    admitted=False, GPU_used=False, future_grant=False)))
raise SystemExit(completed.returncode)
