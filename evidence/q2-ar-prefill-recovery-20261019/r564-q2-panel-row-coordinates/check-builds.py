# SPDX-License-Identifier: MIT
"""The exact-object fixture must refuse a different target, path or digest."""
import json
import os
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent
R=H.parents[2]
result=json.loads((H/'qualifier-result.json').read_text())
assert result['passed'] and all(os.environ.get(k)=='-1' for k in (
    'HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
base=next(c['argv'] for c in result['commands'] if c['label']=='configure');rows=[]
for name,prefix,value,message in [
    ('arch','-DCMAKE_HIP_ARCHITECTURES=','gfx1100','requires gfx1151'),
    ('relative','-DLIE_Q2_CANDIDATE_OBJECT=','candidate.o','Pin each complete numerical object'),
    ('pack-digest','-DLIE_Q2_PACK_SHA256=','0'*64,'A numerical object differs')]:
    argv=base.copy();argv[argv.index('-B')+1]+='-refuse-'+name
    at=next(i for i,s in enumerate(argv) if s.startswith(prefix));argv[at]=prefix+value
    with (H/('reject-'+name+'.log')).open('xb') as f:
        p=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=120)
    rows.append(dict(case=name,argv=argv,actual_exit_code=p.returncode,expected_exit_code=1))
    assert p.returncode==1 and message in (H/('reject-'+name+'.log')).read_text(),name
(H/'build-refusals.json').write_text(json.dumps(dict(passed=True,GPU_used=False,cases=rows),indent=2)+'\n')
print('Three actual CMake object/target refusals pass; no GPU use.')
