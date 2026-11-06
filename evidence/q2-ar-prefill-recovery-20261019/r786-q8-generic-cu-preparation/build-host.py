# SPDX-License-Identifier: MIT
"""Compile and run only the private enqueue recorder and real C17 planners."""
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
output=H/'host-build'
output.mkdir(exist_ok=False)
steps=[]
sources=['tools/qualification/q8-generic-cu-compose.py','tools/qualification/q8-generic-cu-entry.inc',
    'tools/qualification/q8-generic-cu-probe.h','tools/qualification/q8-generic-cu-probe.hip',
    'tools/qualification/test-q8-generic-cu-compose.py','tools/qualification/test-q8-generic-cu-entry.cpp',
    'tools/qualification/q8_generic_cu/CMakeLists.txt','src/models/qwen_vector.c','src/models/qwen_q8_planar.c']
pins={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()for name in sources}
try:
    for mode in ('plain','sanitized'):
        flags=['-O2','-g','-Wall','-Wextra','-Werror','-Iinclude']
        if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
        commands=[]
        for name in ('qwen_vector','qwen_q8_planar'):
            commands.append(['cc','-std=c17',*flags,'-c','src/models/'+name+'.c','-o',str(output/(name+'-'+mode+'.o'))])
        executable=output/('entry-'+mode)
        commands.append(['c++','-std=c++20',*flags,'-Itools/qualification',
            'tools/qualification/test-q8-generic-cu-entry.cpp',
            *[str(output/(name+'-'+mode+'.o'))for name in ('qwen_vector','qwen_q8_planar')],'-o',str(executable)])
        commands.append([str(executable)])
        for argv in commands:
            result=subprocess.run(argv,cwd=ROOT,capture_output=True,timeout=60)
            index=len(steps)
            (H/('host-step-'+str(index)+'.log')).write_bytes(result.stdout+result.stderr)
            steps.append(dict(argv=argv,actual_exit_code=result.returncode))
            assert result.returncode==0,steps[-1]
    result=dict(passed=True,steps=steps,source_sha256=pins,C17_and_CXX20=True,
        ASan_UBSan_LSan_enabled=True,GPU_compilation=False,GPU_used=False,
        GPU_numerics=False,performance_measured=False,CMake_or_CTest_available_locally=False)
except BaseException as error:
    result=dict(passed=False,steps=steps,source_sha256=pins,error=repr(error),GPU_used=False)
    raise
finally:
    (H/'host-build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,commands=len(steps),GPU_used=False)))
