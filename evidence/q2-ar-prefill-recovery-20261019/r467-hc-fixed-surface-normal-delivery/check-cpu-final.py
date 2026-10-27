# SPDX-License-Identifier: MIT
import json,os,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/hc-fixed-surface-normal-tests-r467'
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
commands=[['cmake','-S',str(R/'tools/qualification/hc_fixed_surface_selection'),'-B',str(B),'-DCMAKE_BUILD_TYPE=Debug'],['cmake','--build',str(B),'--parallel','2'],['ctest','--test-dir',str(B),'--output-on-failure']]
rows=[]
for i,argv in enumerate(commands):
 start=time.monotonic()
 with(H/('cpu-final-'+str(i)+'.log')).open('xb')as out:result=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=240)
 rows.append(dict(argv=argv,actual_exit_code=result.returncode,elapsed_s=time.monotonic()-start));(H/'cpu-final-commands.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows[-1]),flush=True)
 if result.returncode:raise SystemExit(result.returncode)
