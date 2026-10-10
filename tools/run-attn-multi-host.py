# SPDX-License-Identifier: MIT
"""Focused HOST metadata/order controls for the multi attention candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--san', action='store_true')
    a = p.parse_args(); root = Path(__file__).resolve().parents[1]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False); commands = []
    configurations = [('san', 'gcc', 'Debug')] if a.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    for name, compiler, kind in configurations:
        build = root/'build'/('attention-multi-'+name+'-'+out.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if a.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        argv = [['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
                 '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] +
                 (['-DLIE_SANITIZERS=ON'] if a.san else []),
                ['cmake', '--build', str(build), '--target', 'test-attn-multi', 'test-attn-prep', 'test-attention', 'test-qsa-score', '-j', '4'],
                ['ctest', '--test-dir', str(build), '--output-on-failure', '-R',
                 '^(attn-multi|attn-prep|attention|qsa-score)-contract-cpu$']]
        for i, call in enumerate(argv):
            with (out/(name+'-'+str(i)+'.log')).open('xb') as log:
                r = subprocess.run(call, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            commands.append(dict(configuration=name, argv=call, exit_code=r.returncode))
            if r.returncode:
                break
        if commands[-1]['exit_code']:
            break
    sources = ['include/lie/cuda_attn_multi.h', 'src/cuda_attn_multi_internal.h', 'src/cuda_attn_multi.c',
               'src/cuda_attn_multi_contract.c', 'tests/test_attn_multi.c', 'kernels/cuda/attn_multi_tables.cuh',
               'kernels/cuda/attn_prep.cu', 'kernels/cuda/qsa_score.cu', 'kernels/cuda/attention.cu', 'CMakeLists.txt']
    proof = dict(commands=commands, exit_code=commands[-1]['exit_code'], cpu_metadata_only=True,
        source_sha256={p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources})
    (out/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
