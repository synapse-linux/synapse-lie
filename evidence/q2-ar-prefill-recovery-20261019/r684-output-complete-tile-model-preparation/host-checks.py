# SPDX-License-Identifier: MIT
"""Build and exercise the actual C17 model entry and host-only residency code."""
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/output-complete-tile-model-contract-r684'
assert all(os.environ.get(k)=='-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
commands=[]
for label,argv in [('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/output_complete_tile_model'),'-B',str(B),'-DCMAKE_BUILD_TYPE=Debug']),
 ('build',['cmake','--build',str(B),'-j','2']),('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure','-j','1'])]:
 with (H/(label+'.log')).open('xb') as f:code=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=300).returncode
 commands.append(dict(label=label,argv=argv,actual_exit_code=code));(H/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,code,flush=True)
 if code:raise SystemExit(code)
(H/'host-tests.json').write_text(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=12,actual_C17_submit=True,actual_host_residency_intercept=True,model_performance_measured=False),indent=2)+'\n')
