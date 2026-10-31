# SPDX-License-Identifier: MIT
"""Bounded CPU-only checks of the actual shared normal SSM delivery boundary."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
R=H.parents[2]
B=R/'build/ssm-grid4-normal-host-r654'
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert not B.exists()
commands=[]
def run(label,argv):
    with (H/(label+'.log')).open('xb') as stream:
        p=subprocess.run(list(map(str,argv)),cwd=R,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=label,argv=list(map(str,argv)),actual_exit_code=p.returncode))
    (H/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(commands[-1]),flush=True)
    if p.returncode:
        print((H/(label+'.log')).read_text()[-6000:],flush=True)
        raise SystemExit(p.returncode)
run('configure',['cmake','-G','Ninja','-S',R/'tools/qualification/ssm_q8_buffer_model','-B',B])
run('build',['cmake','--build',B,'-j','2'])
run('CTest',['ctest','--test-dir',B,'--output-on-failure','-j','1'])
run('composition',[sys.executable,'-B',R/'tools/qualification/test-ssm-grid4-fixed-compose.py'])
run('SSM-HC-binding',[sys.executable,'-B',R/'tests/test_ssm_lds_build_binding.py',H/'binding-cases'])
run('retained-HC-binding',[sys.executable,'-B',R/'tests/test_hc_up_panel_build_binding.py',H/'HC-binding-cases'])
sources=['include/lie/qwen_f16_projection.h','include/lie/qwen_ssm_component.h',
    'src/models/qwen_ssm_component.c','kernels/hip/qwen_flash/ssm_q8_model_entry.inc',
    'kernels/hip/qwen_flash/f16_projection.hip','tools/qualification/ssm-grid4-fixed-compose.py',
    'tools/qualification/ssm-grid4-fixed-probe.hip','cmake/qwen-ssm-delivery.cmake',
    'cmake/gufo-runtime/CMakeLists.txt','cmake/qwen-matrix.cmake',
    'tests/test_ssm_q8_model_entry.cpp','tests/test_ssm_lds_build_binding.py',
    'tools/qualification/ssm_q8_buffer_model/CMakeLists.txt']
out=dict(passed=True,CPU_only=True,GPU_used=False,HIP_compilation_executed=False,
    no_new_model_or_performance_evidence=True,commands=commands,
    source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in sources},
    normal_GPU_caller_qualification_pending=True,normal_R648_selected=True,MTP_paused=True,future_grant=False)
(H/'host-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_only=True,commands=len(commands))),flush=True)
