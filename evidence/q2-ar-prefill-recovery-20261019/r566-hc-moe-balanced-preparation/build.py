# SPDX-License-Identifier: MIT
"""Build one value-ownership axis without changing the selected HC sources."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-hc-moe-balanced-r566'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
old=H.parent/'r500-hc-moe-issue-fence-preparation'
selected=read(old/'static-result.json')
for name,digest in selected['source_sha256'].items():assert sha(R/name)==digest,name
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,argv):
    argv=list(map(str,argv))
    with (H/(label+'.log')).open('xb')as out:
        p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,p.returncode,flush=True)
    if p.returncode:raise SystemExit(p.returncode)
run('configure',['cmake','-G','Ninja','-S','tools/qualification/hc_moe_balanced','-B',B/'host',
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DPython3_EXECUTABLE=/usr/bin/python3'])
run('build-host',['cmake','--build',B/'host','--parallel','2'])
run('CTest',['ctest','--test-dir',B/'host','-V','--output-on-failure'])
recipe=read(old/'compile.json')['argv']
recipe[recipe.index('-o')+1]=str(B/'candidate.o')
recipe[-1]=str(R/'tools/qualification/hc-moe-balanced-probe.hip')
recipe+=['-I'+str(B/'host')]
run('compile-candidate',recipe)
record=dict(passed=True,GPU_used=False,normal_default_changed=False,
    source_composition=read(B/'host/source-proof.json'),actual_CTests=8,
    candidate=dict(path=str((B/'candidate.o').relative_to(R)),sha256=sha(B/'candidate.o')),
    selected_parent=selected['object'],selected_parent_image=selected['image'],commands=commands,
    source_sha256={n:sha(R/n)for n in ['tools/qualification/hc-moe-balanced-map.h',
        'tools/qualification/hc-moe-balanced-prepare.inc','tools/qualification/hc-moe-balanced-probe.h',
        'tools/qualification/hc-moe-balanced-probe.hip','tools/qualification/prepare-hc-moe-balanced.py',
        'tools/qualification/test-hc-moe-balanced-map.c','tools/qualification/hc_moe_balanced/CMakeLists.txt',
        *selected['source_sha256']]},
    GPU_numerics_qualified=False,performance_measured=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CTests=8,candidate=record['candidate'])),flush=True)
