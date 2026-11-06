# SPDX-License-Identifier: MIT
"""Read the unchanged original task configuration as exact bytes."""
from pathlib import Path
import hashlib,json,subprocess
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
M=ROOT/'evidence/halo-q2-mini-nothink-mtp-20261106-r792'
p=json.loads((M/'window-plan.json').read_bytes());want=hashlib.sha256((M/'window-plan.json').read_bytes()).hexdigest()
expected=json.loads((H/'capture-manifest.json').read_bytes())['config_sha256']
source=r'''from pathlib import Path
import hashlib,json
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
raw=(r/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==WANT
p=json.loads(raw);f=r/'q2/benchmark/.runner/configs'/(p['evaluation']['jobs'][0]['job_name']+'.json')
assert f.stat().st_size<1024**2
raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED
print(json.dumps(dict(text=raw.decode(),sha256=hashlib.sha256(raw).hexdigest())))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want)).replace('EXPECTED',repr(expected))
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],input=source.encode(),capture_output=True,timeout=40)
(H/'config-read-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stderr=r.stderr.decode(),read_only=True))+'\n')
assert r.returncode==0,r.stderr.decode();d=json.loads(r.stdout);raw=d['text'].encode()
assert hashlib.sha256(raw).hexdigest()==expected==d['sha256']
with(H/'original-config-native.json').open('xb')as f:f.write(raw)
print(json.dumps(dict(passed=True,original_config_sha256=expected,read_only=True,GPU_used=False)))
