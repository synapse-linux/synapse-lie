# SPDX-License-Identifier: MIT
"""Focused HOST-only ownership controls for original multi Qwen graph tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--san', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = [
        'include/lie/cuda_qwen_graph.h', 'src/cuda_qwen_graph_internal.h',
        'src/cuda_qwen_graph_tables.c', 'src/cuda_qwen_graph_contract.c',
        'src/cuda_qwen_graph.c', 'src/cuda_qwen_session.c',
        'tests/cuda_graph_stub/cuda_runtime_api.h', 'tests/test_qwen_graph_owner.c',
        'tests/cuda_session_stub/runtime.c', 'tests/test_cuda_qwen_session.c',
        'tests/test_attn_multi_composition.c', 'tests/test_attn_multi.c',
        'tests/test_row_tables.c', 'tests/test_attn_layer.c', 'tests/test_attn_block.c',
        'CMakeLists.txt', 'tools/run-qwen-multi-graph-host.py',
    ]
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources}
    commands = []
    configurations = [('san', 'gcc', 'Debug')] if args.san else [
        ('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    for name, compiler, kind in configurations:
        build = root/'build'/('qwen-multi-graph-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='',
                   HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
                       UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
             '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] +
            (['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', 'test-qwen-graph-owner',
             'test-qwen-session-owner', 'test-attn-multi-composition', 'test-attn-multi',
             'test-row-tables', 'test-attn-layer', 'test-attn-block', '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-R',
             '^(qwen-(graph|session)-owner-cpu|row-tables-contract-cpu|'
             '(attn-multi-composition|attn-multi|attn-layer|attn-block)-contract-cpu)$'],
        ]
        for index, call in enumerate(calls):
            with (output/(name+'-'+str(index)+'.log')).open('xb') as log:
                result = subprocess.run(call, cwd=root, env=env, stdout=log,
                                        stderr=subprocess.STDOUT)
            commands.append(dict(configuration=name, argv=call, exit_code=result.returncode))
            if result.returncode:
                break
        if commands[-1]['exit_code']:
            break
    unchanged = all(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
                    for name, digest in hashes.items())
    proof = dict(commands=commands, exit_code=commands[-1]['exit_code'],
                 cpu_metadata_only=True, sources_unchanged=unchanged, source_sha256=hashes)
    if not unchanged and not proof['exit_code']:
        proof['exit_code'] = 125
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
