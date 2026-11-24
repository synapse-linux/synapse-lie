# SPDX-License-Identifier: MIT
"""Bounded GPU-masked C17/actual-entry recorder and sanitizer checks."""
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-iq2-global32-composition-r592/host'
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
assert '100% tests passed out of 58' in summary,summary[-2000:]
assert summary.count('GPU_used')>=50
record=dict(passed=True,GPU_used=False,unique_CTests_passed=58,
 normal_and_sanitized=True,actual_12_argument_enqueue_verified=True,
 normal_ignores_private_environment=True,sticky_failure_verified=True,
 normal_C17_scope_and_shape_contracts_retained=True,model_inference=False,
 selected_normal_changed=False,actual_normal_GPU_gate_pending=True)
(H/'host-base-checks.json').write_text(json.dumps(record,indent=2)+'\n')

# These are compile-only refusal cases; no model or GPU invocation.
probe=R/'build/q2-iq2-global32-composition-r592/header-refusals'
probe.mkdir(exist_ok=False)
(probe/'empty.cpp').write_text('// SPDX-License-Identifier: MIT\nint main(){return 0;}\n')
base=['-DLIE_IQ2_PRIVATE_MODEL_COMPOSITION_QUALIFICATION=1',
 '-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=1','-DLIE_IQ2_GLOBAL32_COMPOSITION_ARM=1']
cases=[('not-private',[x for x in base if 'PRIVATE_MODEL'not in x],'explicit private qualification'),
 ('wrong-entry',[x.replace('GLOBAL32_ENABLED=1','GLOBAL32_ENABLED=0')for x in base],'normal global32 entry'),
 ('private-env',base+['-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=1'],'normal global32 entry'),
 ('invalid-arm',[x.replace('COMPOSITION_ARM=1','COMPOSITION_ARM=2')for x in base],'exactly zero or one'),
 ('missing-arm',[x for x in base if 'COMPOSITION_ARM'not in x],'exactly zero or one')]
refused=[]
for name,defs,diagnostic in cases:
 argv=['c++','-std=c++20','-I'+str(R/'include'),'-include',str(R/'tools/qualification/iq2-global32-composition-control.hpp'),
  *defs,'-c',str(probe/'empty.cpp'),'-o',str(probe/(name+'.o'))]
 process=subprocess.run(argv,cwd=R,capture_output=True,timeout=30)
 (H/(name+'-refusal.stdout')).write_bytes(process.stdout);(H/(name+'-refusal.stderr')).write_bytes(process.stderr)
 assert process.returncode==1 and diagnostic in process.stderr.decode(),(name,process.returncode,process.stderr)
 refused.append(dict(case=name,actual_exit_code=process.returncode,expected_refusal=True,argv=argv))
record.update(private_header_compile_refusals=refused,composition_OFF_ON_entry_contract_verified=True)
(H/'host-final-checks.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CTests=58,compile_refusals=len(refused))),flush=True)
