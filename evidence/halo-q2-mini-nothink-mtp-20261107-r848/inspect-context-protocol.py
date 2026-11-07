# SPDX-License-Identifier: MIT
"""Read installed client error handling without importing or patching the client."""
import base64
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
raw=(H/'window-plan.json').read_bytes();plan=json.loads(raw)
parameters=dict(label=plan['label'],plan_sha256=hashlib.sha256(raw).hexdigest(),
    boot_id=plan['boot_id'],harbor_root=plan['harbor_original_source_root'],
    harbor_pins=plan['harbor_original_sources'])
source='P='+repr(parameters)+'\n'+r'''import base64,datetime,hashlib,json
from pathlib import Path
run=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
assert hashlib.sha256((run/'plan.json').read_bytes()).hexdigest()==P['plan_sha256']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
root=Path(P['harbor_root']);site=root.parent
for name,wanted in P['harbor_pins'].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==wanted
names=['harbor/agents/terminus_2/terminus_2.py','harbor/llms/lite_llm.py',
       'harbor/llms/chat.py','harbor/llms/base.py','litellm/exceptions.py',
       'litellm/litellm_core_utils/exception_mapping_utils.py']
files=[];total=0
for name in names:
 path=site/name
 assert path.is_file()and not path.is_symlink()and path.resolve().is_relative_to(site.resolve())
 assert path.stat().st_size<=2*1024**2
 raw=path.read_bytes();total+=len(raw);assert total<=6*1024**2
 files.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode()))
versions={}
for package in ('harbor','litellm','openai'):
 found=list(site.glob(package+'-*.dist-info/METADATA'));assert len(found)==1
 text=found[0].read_text();versions[package]=next(line[9:]for line in text.splitlines()if line.startswith('Version: '))
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=P['plan_sha256'],original_pinned_Harbor_files_unchanged=True,versions=versions,
 files=files,read_only=True,client_imported=False,harness_patched=False,new_GPU_work=False)))
'''
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
      '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
      'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
destination=H/'context-protocol-reference';destination.mkdir(exist_ok=False)
(destination/'transport.stderr').write_bytes(r.stderr)
(destination/'transport-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode))+'\n')
assert r.returncode==0,r.stderr.decode(errors='replace')
value=json.loads(r.stdout)
for entry in value['files']:
 relative=Path(entry['path']);assert not relative.is_absolute()and'..'not in relative.parts
 data=base64.b64decode(entry.pop('base64'),validate=True)
 assert len(data)==entry['bytes']and hashlib.sha256(data).hexdigest()==entry['sha256']
 target=destination/'original'/relative;target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('xb')as f:f.write(data)
value['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(destination/'reference-read-receipt.json').write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps(value,indent=2))
