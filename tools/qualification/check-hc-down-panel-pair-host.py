# SPDX-License-Identifier: MIT
"""Run actual C17/C++20 host controls without requiring CMake or ROCm locally.

This does not compile HIP, emulate WMMA or establish GPU numerical parity.
Use an outer thermal-run.py guard. Existing outputs are never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in [
        *HERE.glob('*hc-down-panel-pair*.*'),
        *HERE.glob('hc_down_panel_pair/*'), *HERE.glob('hc_down_panel_pair_component/*'),
        ROOT/'kernels/hip/qwen_flash/hc_down_panel_pair.hpp',
        ROOT/'kernels/hip/qwen_flash/hc_down_fixed_surface.hip',
        ROOT/'kernels/hip/qwen_flash/hc_down_f16.hip',
        ROOT/'kernels/hip/qwen_flash/hc_down_f16_body.inc',
        HERE/'hc-down-chain-gpu.cpp', HERE/'review-hc-down-chain.py',
        HERE/'test-hc-down-buffer-entry.cpp', HERE/'hc-down-fixed-surface-graph.h',
        HERE/'hc-down-half-only-graph.h', ROOT/'include/lie/qwen_hc.h',
        ROOT/'src/models/qwen_hc.c', ROOT/'src/models/qwen_hc_state.c',
        ROOT/'src/models/qwen_token_ops.c'] if p.is_file()}
    (out/'inputs.json').write_text(json.dumps(inputs, indent=2)+'\n')
    cc = shutil.which('gcc')
    cxx = shutil.which('g++')
    if not cc or not cxx:
        raise RuntimeError('The existing GCC/G++ host toolchain is required')
    env = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
               CUDA_VISIBLE_DEVICES='-1', ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
               UBSAN_OPTIONS='halt_on_error=1')

    def run(label, argv):
        start = time.monotonic()
        with (out/(label+'.log')).open('wb') as log:
            try:
                result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=120)
                code, timed_out = result.returncode, False
            except subprocess.TimeoutExpired:
                code, timed_out = 124, True
        row = dict(label=label, argv=list(map(str, argv)), actual_exit_code=code,
                   timed_out=timed_out, elapsed_s=time.monotonic()-start,
                   log_sha256=sha(out/(label+'.log')))
        records.append(row)
        (out/'commands.json').write_text(json.dumps(records, indent=2)+'\n')
        print(json.dumps(row), flush=True)
        if code:
            raise RuntimeError('Host control failed: '+label)

    try:
        run('composition', ['python3','-B',str(HERE/'test-hc-down-panel-pair-compose.py')])
        run('compose-entry', ['python3','-B',str(HERE/'hc-down-panel-pair-fixture-compose.py'),
                             'entry-test', str(HERE/'test-hc-down-buffer-entry.cpp'),
                             str(out/'entry.cpp')])
        run('compose-numerical', ['python3','-B',str(HERE/'hc-down-panel-pair-compose.py'),
                                 str(ROOT/'kernels/hip/qwen_flash/hc_down_f16_body.inc'),
                                 str(out/'hc-down-panel-pair-body.inc')])
        run('compose-reader', ['python3','-B',str(HERE/'hc-down-panel-pair-fixture-compose.py'),
                              'reader-base', str(HERE/'review-hc-down-chain.py'),
                              str(out/'review-hc-down-panel-pair-base.py')])
        shutil.copyfile(HERE/'review-hc-down-panel-pair.py', out/'review-hc-down-panel-pair.py')
        run('reader-controls', ['python3','-B',str(HERE/'test-hc-down-panel-pair-review.py'),
                               '--reader', str(out/'review-hc-down-panel-pair.py')])
        for mode in ['normal', 'sanitized']:
            flags = ['-O2','-UNDEBUG','-Wall','-Wextra','-Werror',
                     '-I'+str(ROOT/'include'),'-I'+str(HERE)]
            link_flags = []
            if mode == 'sanitized':
                flags += ['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
                link_flags = ['-fsanitize=address,undefined','-no-pie']
            objects = []
            for name in ['qwen_hc', 'qwen_hc_state', 'qwen_token_ops']:
                target = out/(name+'-'+mode+'.o')
                run(name+'-'+mode, [cc,'-std=c17',*flags,'-c',
                                   str(ROOT/'src/models'/(name+'.c')),'-o',str(target)])
                objects.append(str(target))
            graph = out/('graph-'+mode)
            run('build-graph-'+mode, [cc,'-std=c17',*flags,
                str(HERE/'test-hc-down-panel-pair.c'),*objects,*link_flags,'-o',str(graph)])
            entry = out/('entry-'+mode)
            run('build-entry-'+mode, [cxx,'-std=c++20',*flags,
                str(out/'entry.cpp'),*objects,*link_flags,'-o',str(entry)])
            run('graph-'+mode, [str(graph)])
            run('entry-'+mode, [str(entry)])
        assert inputs == {name:sha(ROOT/name) for name in inputs}
        result = dict(passed=True, CPU_only=True, GPU_compiled=False, GPU_used=False,
            commands=len(records), actual_host_binaries=4, CMake_CTest_executed=False,
            C_standard=17, CXX_standard=20, sanitizer='ASan/UBSan/LSan enabled',
            compiler_sha256={cc:sha(Path(cc).resolve()), cxx:sha(Path(cxx).resolve())},
            exact_inputs_unchanged=True, performance_or_quality_assessed=False,
            future_grant=False)
    except Exception as error:
        result = dict(passed=False, CPU_only=True, GPU_compiled=False, GPU_used=False,
                      commands=len(records), error=str(error), future_grant=False)
        (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        raise
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
