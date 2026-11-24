# SPDX-License-Identifier: MIT
"""Replay closed R621 data on CPU with the narrowly corrected schema reader."""
import base64,hashlib,json,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
manifest=json.loads((D/'manifest.json').read_bytes())
files={name:base64.b64encode((D/name).read_bytes()).decode() for name in manifest['source_sha256']}
assert all(hashlib.sha256(base64.b64decode(files[n])).hexdigest()==s for n,s in manifest['source_sha256'].items())
code=r'''import base64,hashlib,importlib.util,json,os,resource,signal,time,traceback
from pathlib import Path
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.nice(10);resource.setrlimit(resource.RLIMIT_CPU,(600,600));signal.alarm(700)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-ssm-lds-colour-20261030-r621')
d=r.with_name(r.name+'-cpu-review-recovery');d.mkdir()
manifest=MANIFEST
files=FILES
for name,data in files.items():
 raw=base64.b64decode(data);assert hashlib.sha256(raw).hexdigest()==manifest['source_sha256'][name]
 (d/name).write_bytes(raw)
(d/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
peaks={}
def temp(*args):
 for hw in Path('/sys/class/hwmon').glob('hwmon*'):
  if (hw/'name').exists() and (hw/'name').read_text().strip()=='k10temp':
   for p in hw.glob('temp*_input'):
    v=int(p.read_text());peaks[str(p)]=max(v,peaks.get(str(p),0));assert v<=100000,'CPU temperature limit'
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1);temp()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
want=manifest['frozen_plan_sha256'];assert sha(r/'plan.json')==want
strong=json.loads((r/'strong-closure.json').read_bytes());release=json.loads((r/'release.json').read_bytes())
assert sha(r/'strong-closure.json')=='8ef3bd4205180b9385875c644f7ed8e6105d1839859e6d59f026984549f94b98'
assert sha(r/'release.json')=='f86db00b27b0d737ef036693132c1baa5d4129705b8157c23d82be643cc94097'
assert release['strong_closure_sha256']==sha(r/'strong-closure.json')
for name,w in strong['artifact_hashes'].items():assert sha(r/name)==w,name
assert strong['independent_review_exit_code']==1
saved=(r/'independent-review.json').read_bytes();assert json.loads(saved)['passed'] is False
out=dict(passed=False,GPU_used=False,frozen_plan_sha256=want,frozen_review_exit_code=1,frozen_review_preserved=True,source_sha256=manifest['source_sha256'])
started=time.monotonic()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
try:
 old=load('frozen_R621',r/'review.py')
 try:old.check(r,want)
 except AssertionError as exc:
  tb=traceback.extract_tb(exc.__traceback__);assert Path(tb[-1].filename)==r/'review-ssm-wave16.py' and tb[-1].lineno==271
  out['frozen_failure_reproduced']=dict(error=repr(exc),file='review-ssm-wave16.py',line=271)
 else:raise AssertionError('Original frozen failure was not reproduced')
 corrected=load('corrected_R621_CPU',d/'review.py');result=corrected.check(r,want)
 assert result['passed'] is True and result['full_array_pairs']==22 and result['FP64_witness_pairs']==44
 q=result['case_results']['numerical']
 assert q['full_array_pairs']==22 and q['negative_controls']==22
 assert len(q['timing']['pairs'])==8 and q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
 assert q['changed_graph_coefficients_independently_checked']['coefficient_values']==122880
 for name,w in strong['artifact_hashes'].items():assert sha(r/name)==w,name
 assert (r/'independent-review.json').read_bytes()==saved
 for name,w in manifest['source_sha256'].items():assert sha(d/name)==w,name
 temp();out.update(passed=True,artifact_hashes_verified=strong['artifact_hashes'],artifact_hashes_reverified_after_replay=True,
   frozen_artifacts_unchanged=True,full_array_cpu_replay=result,numerical_oracles_unchanged=True)
except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
finally:
 out.update(elapsed_s=time.monotonic()-started,peak_cpu_mc=peaks)
 (d/'CPU-recovery-result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
'''.replace('MANIFEST',repr(manifest)).replace('FILES',repr(files))
(D/'remote-recovery-source.py').write_text(code)
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
started=time.monotonic()
p=subprocess.run(ssh+['/usr/bin/python3 -B -'],input=code.encode(),capture_output=True,timeout=720)
(D/'CPU-recovery-result.json').write_bytes(p.stdout);(D/'CPU-recovery.stderr').write_bytes(p.stderr)
(D/'CPU-recovery-exit.json').write_text(json.dumps(dict(actual_exit_code=p.returncode,elapsed_s=time.monotonic()-started,GPU_used=False))+'\n')
if p.returncode:print(p.stderr.decode());print(p.stdout.decode()[:4000])
else:
 result=json.loads(p.stdout);print(json.dumps({k:result[k]for k in ('passed','GPU_used','elapsed_s','peak_cpu_mc','frozen_failure_reproduced','frozen_artifacts_unchanged')}))
raise SystemExit(p.returncode)
