# SPDX-License-Identifier: MIT
"""Host-only full-row encoded checker qualification, not GPU/kernel numerics."""
import hashlib,json,os
from pathlib import Path
import subprocess,tempfile
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
commands=[]
with tempfile.TemporaryDirectory(prefix='lie-r795-reference-')as directory:
    build=Path(directory)
    header=build/'header.cpp';header.write_text('#include "q8-encoded-fixture.h"\n')
    tests=[['c++','-std=c++20','-Wall','-Wextra','-Werror','-pedantic-errors','-Itools/qualification','-fsyntax-only',str(header)]]
    for mode in ('normal','sanitized'):
        flags=['-g','-O2','-Wall','-Wextra','-Werror','-pedantic-errors','-UNDEBUG']
        if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
        executable=str(build/('reference-'+mode))
        tests.append(['cc','-std=c17',*flags,'-Iinclude','-Itools/qualification',
            'tools/qualification/test-q8-encoded-reference.c','src/models/qwen_vector.c',
            *(['-no-pie']if mode=='sanitized'else[]),'-lm','-o',executable])
        tests.append([executable])
    for index,command in enumerate(tests):
        env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,timeout=120)
        row=dict(argv=command,actual_exit_code=result.returncode,stdout=result.stdout.decode(),stderr=result.stderr.decode())
        commands.append(row)
        (H/f'command-{index}.json').write_text(json.dumps(row,indent=2)+'\n')
        print(json.dumps(dict(command=index,actual_exit_code=result.returncode,stdout=row['stdout'],stderr=row['stderr'])),flush=True)
        assert result.returncode==0,row
proof=dict(passed=True,GPU_used=False,model_inference=False,HIP_compilation=False,CMake_CTest_executed=False,
    C17_and_CXX20_header_compiled=True,actual_commands=commands,ASan_UBSan_LSan_enabled=True,
    original_parent_or_device_arrays_qualified=False,
    exact_parent_GPU_gate_still_required=True,
    source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()for name in (
        'tools/qualification/q8-encoded-reference.h','tools/qualification/q8-encoded-fixture.h','tools/qualification/test-q8-encoded-reference.c',
        'tools/qualification/q8_generic_cu/CMakeLists.txt','src/models/qwen_vector.c')})
with (H/'producer-host-checks.json').open('x')as stream:json.dump(proof,stream,indent=2);stream.write('\n')
