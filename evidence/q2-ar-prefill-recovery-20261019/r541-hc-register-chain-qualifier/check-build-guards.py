# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,os,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-hc-register-chain-qualifier-r541'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
os.environ['TMPDIR']=str(B/'tmp')
base=json.loads((H/'verified-commands.json').read_text())[0]['argv'];rows=[]
for label,prefix,value,message in [('arch','-DCMAKE_HIP_ARCHITECTURES=','gfx1100','requires gfx1151'),('relative','-DLIE_HCR_HC_OBJECT=','candidate.o','Pin the absolute audited HC'),('digest','-DLIE_HCR_HC_SHA256=','0'*64,'HC object SHA256 differs'),('short-digest','-DLIE_HCR_HC_SHA256=','0'*63,'Pin the absolute audited HC'),('symbol','-DLIE_HCR_NATIVE_SYMBOL=','not_a_mangled_symbol','Pin the NATIVE symbol')]:
 argv=base.copy();argv[argv.index('-B')+1]=str(B/('invalid-'+label))
 at=next(i for i,v in enumerate(argv)if v.startswith(prefix));argv[at]=prefix+value
 with(H/('reject-'+label+'.log')).open('x')as out:
  p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=120)
 assert p.returncode==1 and message in(H/('reject-'+label+'.log')).read_text(),label
 rows.append(dict(case=label,argv=argv,actual_exit_code=p.returncode,required_failure=message))
print('All five wrong-build configurations refused;no object recompiled.',flush=True)
(H/'build-refusals.json').write_text(json.dumps(rows,indent=2)+'\n')
