# SPDX-License-Identifier: MIT
"""Post-release read-only CPU replay; no profile or model request."""
from pathlib import Path
import hashlib,json,subprocess
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
source=r'''import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(90);resource.setrlimit(resource.RLIMIT_CPU,(75,75));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path(ROOT);want=WANT
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(r/'plan.json')==want
p=json.loads((r/'plan.json').read_bytes());s=json.loads((r/'strong-closure.json').read_bytes())
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
tail=json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1]);assert tail['event']=='window_release'and tail['label']==p['label']and tail['receipt_sha256']==sha(r/'release.json')
def thermal():
 rows=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
 assert rows and max(rows)<=100000
thermal()
for n,d in s['artifact_hashes'].items():assert sha(r/n)==d,n
spec=importlib.util.spec_from_file_location('q8_saved_model_review',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,want);saved=json.loads((r/'independent-review.json').read_bytes());assert result==saved
for n,d in s['artifact_hashes'].items():assert sha(r/n)==d,n
thermal()
print(json.dumps(dict(passed=True,GPU_used=False,new_model_or_profile_request=False,identical_to_frozen_review=True,artifact_hashes_verified=len(s['artifact_hashes']),model_Q8_hint_launch_verified=result['actual_model_hint_launch_verified'],unchanged_other_dispatch=result['all_other_kernel_counts_geometry_unchanged'])))
'''.replace('ROOT',repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label'])).replace('WANT',repr(want))
(H/'replay-source.py').write_text('# SPDX-License-Identifier: MIT\n'+source)
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=source.encode(),capture_output=True,timeout=100)
(H/'saved-CPU-replay.json').write_bytes(r.stdout);(H/'saved-CPU-replay.stderr').write_bytes(r.stderr);(H/'saved-CPU-replay-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode))+'\n')
print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
