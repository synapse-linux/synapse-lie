# SPDX-License-Identifier: MIT
"""Compile original parser units against retained CPU helpers; no inference."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
sources = ['src/chat.c', 'src/chat_tools.c', 'src/tools.c', 'src/tool_arguments.c',
           'src/text.c', 'src/penalties.c', 'src/json_parse.c', 'src/dry.c',
           'src/binary64.c']
archive = R / 'build/q2-product-recovery-r372/liblie_core.a'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pins = {str(p.relative_to(R)): sha(p) for p in
        [H/'check.c', Path(__file__), *[R/n for n in sources], archive]}
cc = shutil.which('clang')
assert cc
rows = []
for mode in ['normal', 'sanitized']:
    executable = H / ('parser-' + mode)
    argv = [cc, '-std=c17', '-D_POSIX_C_SOURCE=200809L', '-DLIE_VISION=0', '-O1',
            '-g', '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
            '-I'+str(R/'include'), '-I'+str(R/'src'),
            '-I'+str(R/'third_party/ryu'), '-I/usr/include/json-c']
    if mode == 'sanitized':
        argv += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
    argv += [str(H/'check.c'), *[str(R/n) for n in sources], str(archive),
             '-ljson-c', '-luv', '-lpthread', '-lm', '-ldl', '-o', str(executable)]
    with (H/(mode+'-compile.log')).open('xb') as out:
        compiled = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, timeout=60)
    row = dict(mode=mode, compile_argv=argv, actual_compile_exit_code=compiled.returncode)
    rows.append(row)
    if compiled.returncode:
        (H/'result.json').write_text(json.dumps(dict(passed=False, rows=rows,
            source_sha256=pins, GPU_used=False, model_inference=False), indent=2)+'\n')
        raise SystemExit(compiled.returncode)
    with (H/(mode+'-run.log')).open('xb') as out:
        executed = subprocess.run([str(executable)], stdout=out,
            stderr=subprocess.STDOUT, timeout=20)
    row['actual_run_exit_code'] = executed.returncode
    if executed.returncode:
        (H/'result.json').write_text(json.dumps(dict(passed=False, rows=rows,
            source_sha256=pins, GPU_used=False, model_inference=False), indent=2)+'\n')
        raise SystemExit(executed.returncode)
    row['cells'] = [json.loads(x) for x in (H/(mode+'-run.log')).read_text().splitlines()]
    assert [x['messages'] for x in row['cells']] == [1, 1023, 1024, 1025]
    assert [x['accepted'] for x in row['cells']] == [True, True, True, False]
for name, digest in pins.items():
    assert sha(R/name) == digest, name
result = dict(passed=True, rows=rows, source_sha256=pins,
    interpretation='Current unchanged parser rejects short 1025-message bodies. '
        'This CPU boundary result alone does not prove the live HTTP rejection cause.',
    changed_product_source=False, changed_Mini=False, changed_Harbor=False,
    old_CPU_helper_archive_used=True, all_dependencies_instrumented=False,
    GPU_used=False, model_inference=False, future_grant=False)
(H/'result.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
