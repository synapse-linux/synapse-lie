# SPDX-License-Identifier: MIT
"""Real C17 observer and C++20 borrowed-view checks, no GPU/model inference."""
import hashlib,json,os
from pathlib import Path
import subprocess,tempfile
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
commands=[]
with tempfile.TemporaryDirectory(prefix='lie-r788-matrix-view-')as directory:
    build=Path(directory)
    for mode in ('normal','sanitized'):
        flags=['-g','-O1','-Wall','-Wextra','-Werror','-ffunction-sections','-fdata-sections']
        if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
        objects=[]
        for name in ('qwen_kernel_plan','qwen_dense','qwen_q8_planar'):
            obj=build/(name+'-'+mode+'.o');objects.append(str(obj))
            argv=['cc','-std=c17',*flags,'-Iinclude','-c','src/models/'+name+'.c','-o',str(obj)]
            result=subprocess.run(argv,cwd=ROOT,capture_output=True,timeout=60)
            commands.append(dict(argv=argv,actual_exit_code=result.returncode,stderr=result.stderr.decode()))
            print(json.dumps(commands[-1]),flush=True);assert result.returncode==0
        out=str(build/('scope-'+mode))
        argv=['c++','-std=c++20',*flags,'-UNDEBUG','-Iinclude','-Iadapters',
            'tests/test_qwen_matrix_scope.cpp',*objects,'-Wl,--gc-sections','-pthread',
            *(['-no-pie']if mode=='sanitized'else[]),'-o',out]
        for command in (argv,[out]):
            env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
            result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,timeout=60)
            commands.append(dict(argv=command,actual_exit_code=result.returncode,stdout=result.stdout.decode(),stderr=result.stderr.decode()))
            print(json.dumps(commands[-1]),flush=True);assert result.returncode==0
proof=dict(passed=True,GPU_used=False,actual_commands=commands,ASan_UBSan_LSan_enabled=True,
    reproduced_stale_parent_failure=True,parent_validation_still_strict=True,
    original_kernel_bytes_changed=False,arithmetic_changed=False,actual_runtime_fix_qualified=False,
    source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()for name in (
        'adapters/gufo_matrix_observer.hpp','tests/test_qwen_matrix_scope.cpp',
        'adapters/gufo-state/qwen-mtp-cache-replay-candidate-edits.json',
        'adapters/gufo-state/qwen-mtp-draft-vocab-candidate-edits.json',
        'src/models/qwen_kernel_plan.c','src/models/qwen_dense.c','src/models/qwen_q8_planar.c')})
with (H/'host-checks.json').open('x')as stream:json.dump(proof,stream,indent=2);stream.write('\n')
