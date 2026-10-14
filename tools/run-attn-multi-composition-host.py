# SPDX-License-Identifier: MIT
"""Focused HOST contracts/order controls for multi attention block/layer composition."""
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
        build = root/'build'/('attention-multi-composition-'+name+'-'+out.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if a.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        argv = [['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
                 '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] +
                 (['-DLIE_SANITIZERS=ON'] if a.san else []),
                ['cmake', '--build', str(build), '--target', 'test-attn-multi-composition', 'test-attn-multi', 'test-attn-layer', 'test-attn-block', '-j', '4'],
                ['ctest', '--test-dir', str(build), '--output-on-failure', '-R',
                 '^(attn-multi-composition|attn-multi|attn-layer|attn-block)-contract-cpu$']]
        for i, call in enumerate(argv):
            with (out/(name+'-'+str(i)+'.log')).open('xb') as log:
                r = subprocess.run(call, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            commands.append(dict(configuration=name, argv=call, exit_code=r.returncode))
            if r.returncode:
                break
        if commands[-1]['exit_code']:
            break
    sources = ['include/lie/cuda_attn_multi.h', 'include/lie/cuda_attn_block.h', 'include/lie/cuda_attn_layer.h',
               'src/cuda_attn_multi_internal.h', 'src/cuda_attn_multi.c', 'src/cuda_attn_multi_contract.c',
               'src/cuda_attn_internal.h', 'src/cuda_attn_block_multi_contract.c', 'src/cuda_attn_block_multi.c',
               'src/cuda_attn_layer_contract.c', 'src/cuda_attn_layer_multi.c', 'tests/test_attn_multi_composition.c',
               'tests/test_attn_multi.c', 'tests/test_attn_block.c', 'tests/test_attn_layer.c', 'CMakeLists.txt']
    proof = dict(commands=commands, exit_code=commands[-1]['exit_code'], cpu_metadata_only=True,
        source_sha256={p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources})
    (out/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
