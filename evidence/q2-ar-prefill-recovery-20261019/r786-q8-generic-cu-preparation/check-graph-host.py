# SPDX-License-Identifier: MIT
"""Actual CPU recorder/graph/span qualification; no HIP compilation or GPU use."""
import hashlib,json,os
from pathlib import Path
import subprocess,tempfile
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
commands=[]
with tempfile.TemporaryDirectory(prefix='lie-r786-graph-') as directory:
    build=Path(directory)
    header=build/'header.c'
    header.write_text('#include "q8-generic-cu-graph.h"\n')
    tests=[['cc','-std=c17','-Wall','-Wextra','-Werror','-Iinclude','-Itools/qualification','-fsyntax-only',str(header)]]
    for mode in ('normal','sanitized'):
        flags=['-g','-O1','-Wall','-Wextra','-Werror']
        if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
        objects=[]
        for name in ('qwen_vector','qwen_q8_planar'):
            obj=build/(name+'-'+mode+'.o');objects.append(str(obj))
            tests.append(['cc','-std=c17',*flags,'-Iinclude','-c','src/models/'+name+'.c','-o',str(obj)])
        executable=str(build/('entry-'+mode))
        tests.append(['c++','-std=c++20',*flags,'-UNDEBUG','-Iinclude','-Itools/qualification',
            'tools/qualification/test-q8-generic-cu-entry.cpp',*objects,
            *(['-no-pie']if mode=='sanitized'else[]),'-o',executable])
        tests.append([executable])
    for command in tests:
        env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,timeout=90)
        row=dict(argv=command,actual_exit_code=result.returncode,stdout=result.stdout.decode(),stderr=result.stderr.decode())
        commands.append(row)
        print(json.dumps(row),flush=True)
        assert result.returncode==0,row
proof=dict(passed=True,GPU_used=False,HIP_compilation=False,CMake_CTest_executed=False,
    C17_header_compiled=True,actual_commands=commands,ASan_UBSan_LSan_enabled=True,
    source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()for name in (
        'tools/qualification/q8-generic-cu-graph.h','tools/qualification/test-q8-generic-cu-entry.cpp',
        'tools/qualification/q8-generic-cu-entry.inc','tools/qualification/q8-k-row-pairs-binding.h',
        'src/models/qwen_vector.c','src/models/qwen_q8_planar.c')})
with (H/'graph-host-checks.json').open('x')as stream:json.dump(proof,stream,indent=2);stream.write('\n')
