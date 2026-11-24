# SPDX-License-Identifier: MIT
"""Execute CPU-only source checks from the exact isolated build export."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

H=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
read=lambda p:json.loads(p.read_bytes())
sha=lambda raw:hashlib.sha256(raw).hexdigest()
export=read(H/'masked-build-export.json')
assert sha((H/'masked-build-inputs.json').read_bytes())==export['inventory_sha256']
assert sha((H/'masked-build-workspace.tar.gz').read_bytes())==export['package_sha256']
inventory=read(H/'masked-build-inputs.json');commands=[]
with tempfile.TemporaryDirectory(prefix='ssm-export-check-',dir=H)as temp:
    root=Path(temp)
    with tarfile.open(H/'masked-build-workspace.tar.gz','r:gz')as archive:
        assert set(archive.getnames())==set(inventory)
        assert all(m.isfile()and not Path(m.name).is_absolute()and '..'not in Path(m.name).parts for m in archive.getmembers())
        archive.extractall(root,filter='data')
    for name,row in inventory.items():
        raw=(root/name).read_bytes();assert len(raw)==row['bytes']and sha(raw)==row['sha256'],name
    ast.parse((root/'build-ssm.py').read_bytes())
    q=root/'tools/qualification'
    tasks=[('source-composer',[sys.executable,'-B',str(q/'ssm-cu-mode-compose.py'),str(root/'source-generated')]),
        ('qualification-composer',[sys.executable,'-B',str(q/'ssm-cu-mode-qualification-compose.py'),str(root/'qualifier-generated')])]
    tasks.extend((name,[sys.executable,'-B',str(q/(name+'.py'))])for name in
        ('test-ssm-cu-mode-compose','test-ssm-cu-mode-qualification','test-ssm-cu-mode-audit'))
    for name,argv in tasks:
        run=subprocess.run(argv,cwd=root,capture_output=True,timeout=60)
        commands.append(dict(name=name,argv=argv,actual_exit_code=run.returncode,
            stdout=run.stdout.decode(),stderr=run.stderr.decode()))
        (H/'build-input-check-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if run.returncode:raise RuntimeError(name+' failed:'+str(run.returncode))
result=dict(passed=True,scope='CPU-only exact exported workspace replay',
    inventory_sha256=export['inventory_sha256'],package_sha256=export['package_sha256'],
    input_files=len(inventory),actual_CPU_programs=len(commands),actual_exit_codes=[r['actual_exit_code']for r in commands],
    both_composers_executed=True,native_archives_unchanged=True,
    actual_HIP_configure_or_build=False,GPU_tested=False,GPU_admission=False,
    performance_measured=False,future_grant=False)
(H/'build-input-check-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
