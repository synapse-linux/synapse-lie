# SPDX-License-Identifier: MIT
"""Execute CPU-only contracts of the actual shared IQ2 header-reuse entry."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

H=Path(__file__).resolve().parent
R=H.parents[2]
B=R/'build/iq2-header-reuse-model-contract-r674'
assert all(os.environ.get(k)=='-1' for k in
           ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
def run(label,args):
    with (H/(label+'.log')).open('xb') as log:
        code=subprocess.run(list(map(str,args)),cwd=R,stdout=log,
                            stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=list(map(str,args)),actual_exit_code=code))
    (H/'integration-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,code,flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-2400:],flush=True)
        raise SystemExit(code)
run('integration-configure',['cmake','-S',R/'tools/qualification/iq2_header_reuse_model',
    '-B',B,'-G','Ninja','-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
run('integration-build',['cmake','--build',B,'--parallel','1'])
run('integration-ctest',['ctest','--test-dir',B,'--parallel','1',
    '--output-on-failure','--output-junit',H/'integration-junit.xml'])
root=ET.parse(H/'integration-junit.xml').getroot()
assert len(root.findall('testcase'))==3
assert root.get('failures')=='0'
tests=[]
for case in root.findall('testcase'):
    assert case.get('status')=='run' and case.find('failure') is None
    tests.append(dict(name=case.get('name'),seconds=float(case.get('time')),
                      output=case.findtext('system-out')))
source_files=['include/lie/hip_qwen_iq2_header_reuse_model.h','src/models/qwen_iq2_header_reuse_submit.c',
    'kernels/hip/qwen_flash/iq2_header_reuse_residency.hip','tests/test_qwen_iq2_header_reuse_model.c',
    'tests/qwen_iq2_header_reuse_model_recipe.cmake','tools/qualification/iq2_header_reuse_model/CMakeLists.txt',
    'adapters/gufo-state/qwen-iq2-header-reuse-model-entry-edits.json','cmake/qwen-iq2-header-reuse-model.cmake',
    'cmake/provider/Source.cmake','cmake/provider/Build.cmake','cmake/gufo-runtime/CMakeLists.txt',
    'cmake/qwen-matrix.cmake']
result=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,tests=tests,
    source_sha256={p:hashlib.sha256((R/p).read_bytes()).hexdigest()for p in source_files})
(H/'integration-tests.json').write_text(json.dumps(result,indent=2)+'\n')
