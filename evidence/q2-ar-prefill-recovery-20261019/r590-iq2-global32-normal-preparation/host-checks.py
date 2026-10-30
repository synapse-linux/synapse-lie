# SPDX-License-Identifier: MIT
"""Bounded GPU-masked C17/actual-entry recorder and sanitizer checks."""
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-iq2-global32-normal-r590/host'
assert all(os.environ.get(k)=='-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not (H/'host-commands.json').exists()
rows=[]
for label,argv in [
 ('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/iq2_global32_model'),'-B',str(B),'-DCMAKE_BUILD_TYPE=RelWithDebInfo']),
 ('build',['cmake','--build',str(B),'--parallel','2']),
 ('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]:
 with (H/(label+'.log')).open('xb') as f:code=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
 rows.append(dict(label=label,argv=argv,actual_exit_code=code))
 (H/'host-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if code:raise SystemExit(code)

summary=(H/'CTest.log').read_text()
assert '100% tests passed out of 38' in summary,summary[-2000:]
assert summary.count('GPU_used')>=30
record=dict(passed=True,GPU_used=False,unique_CTests_passed=38,
 normal_and_sanitized=True,actual_12_argument_enqueue_verified=True,
 normal_ignores_private_environment=True,sticky_failure_verified=True,
 normal_C17_scope_and_shape_contracts_retained=True,model_inference=False,
 selected_normal_changed=False,actual_normal_GPU_gate_pending=True)
(H/'host-final-checks.json').write_text(json.dumps(record,indent=2)+'\n')
