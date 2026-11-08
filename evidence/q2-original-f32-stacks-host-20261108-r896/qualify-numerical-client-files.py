# SPDX-License-Identifier: MIT
"""Execute actual client file/argument helpers, with GPU code discarded, on CPU."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
OUT = HOME/'numerical-client-file-controls'
OUT.mkdir(exist_ok=False)
assert all(os.environ.get(k)=='-1' for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
rows=[]
def run(name,argv):
    with (OUT/(name+'.stdout')).open('xb')as out,(OUT/(name+'.stderr')).open('xb')as err:
        result=subprocess.run(argv,cwd=ROOT,stdout=out,stderr=err,timeout=90)
    rows.append(dict(name=name,argv=list(map(str,argv)),actual_exit_code=result.returncode))
    (OUT/'commands.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert result.returncode==0,name

cc=shutil.which('cc');assert cc
flags=[cc,'-std=c17','-g','-Wall','-Wextra','-Werror','-fno-fast-math','-ffp-contract=off',
       '-ffunction-sections','-fdata-sections','-Iinclude','-Itools/qualification']
source='tests/test_qwen_f32_stack_client.c'
run('normal-compile',[*flags,'-O2',source,'-Wl,--gc-sections','-lm','-o',OUT/'client-normal'])
run('normal-run',[OUT/'client-normal'])
run('sanitized-compile',[*flags,'-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
    '-fno-pie','-no-pie',source,'-Wl,--gc-sections','-lm','-o',OUT/'client-sanitized'])
run('sanitized-run',[OUT/'client-sanitized'])
for name in('normal','sanitized'):
    run(name+'-undefined-symbols',['nm','-u',OUT/('client-'+name)])
    text=(OUT/(name+'-undefined-symbols.stdout')).read_text()
    assert not any('lie_'in line for line in text.splitlines()),'GPU APIs retained in CPU-only fixture'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
names=[source,'tools/qualification/qwen_f32_stack_gpu.c',
       'tools/qualification/qwen_f32_stack_oracle.h','CMakeLists.txt']
record=dict(schema='lie.original-F32-client-file-host-controls.v1',passed=True,
    commands=rows,source_sha256={n:sha(ROOT/n)for n in names},
    original_client_helpers_used=True,no_fake_GPU_functions=True,
    no_GPU_API_references_in_host_binaries=True,normal_and_ASan_UBSan_runs_passed=True,
    CTest_executed=False,cmake_executable=shutil.which('cmake'),
    ctest_executable=shutil.which('ctest'),original_model_payload_read=False,
    GPU_used=False,actual_GPU_client_linked=False,GPU_numerics_qualified=False,future_grant=False)
with(HOME/'numerical-client-file-host-controls.json').open('x')as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(passed=True,commands=len(rows),GPU_used=False,
                     original_client_helpers_used=True,no_fake_GPU_functions=True)))
