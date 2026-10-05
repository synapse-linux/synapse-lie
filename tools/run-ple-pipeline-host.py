# SPDX-License-Identifier: MIT
"""Source-bound C17 PLE integration HOST controls; no GPU/model forwarding."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--san', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = ['CMakeLists.txt', 'include/lie/read_ahead.h', 'src/read_ahead.c',
               'include/lie/io.h', 'src/io.c', 'include/lie/wake.h', 'src/wake.c',
               'include/lie/io_pool.h', 'src/io_pool.c', 'tests/test_io_pool.c',
               'include/lie/row_gather.h', 'src/row_gather.c', 'include/lie/weights.h',
               'src/weights.c', 'src/affine4.c', 'include/lie/qwen_ple_host.h',
               'tests/test_weights.c', 'tests/test_qwen_ple_weights.c',
               'tests/test_row_gather.c', 'tools/check-row-gather-original.py',
               'include/lie/qwen_ple_pipeline.h', 'src/models/qwen_ple_pipeline.c',
               'include/lie/generation.h', 'src/generation.c',
               'include/lie/cuda_qwen_session.h', 'src/cuda_qwen_session.c',
               'include/lie/cuda_qwen_execution.h', 'src/cuda_qwen_execution.c',
               'src/models/qwen_ple_io.c', 'src/models/qwen_ple_weights.c',
               'src/models/qwen_ngram.c', 'src/models/qwen_model_weights.c',
               'tests/test_io.c', 'tests/test_read_ahead.c', 'tests/test_ple_pipeline.c',
               'tests/test_generation.c', 'tests/test_cuda_qwen_session.c',
               'tests/test_cuda_generation.c', 'tests/test_cuda_bench.c',
               'tests/cuda_session_stub/runtime.c', 'tests/cuda_session_stub/cuda_runtime_api.h',
               'tests/qwen_model_fixture.c', 'tests/qwen_model_fixture.h', 'tools/cuda-bench.c',
               'tools/check-read-ahead-original.py', 'tools/check-ple-pipeline-original.py',
               'tools/run-ple-pipeline-host.py']
    hashes = {n: hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sources}
    targets = ['test-row-gather', 'test-weights', 'test-qwen-ple-weights', 'test-io-pool', 'test-ple-pipeline', 'test-read-ahead', 'test-io', 'test-generation',
               'test-qwen-session-owner', 'test-cuda-generation-owner', 'test-cuda-bench-owner']
    tests = ['original-row-gather-cpu', 'weights-synthetic', 'qwen-ple-weights-cpu', 'shared-io-pool-cpu', 'ple-pipeline-owner-cpu', 'read-ahead-owner-cpu', 'bounded-io-cpu',
             'reactive-generation-cpu', 'qwen-session-owner-cpu',
             'cuda-generation-owner-cpu', 'cuda-bench-owner-cpu']
    configs = [('san', 'gcc', 'Debug')] if args.san else [
        ('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    records = []
    for name, compiler, kind in configs:
        build = root/'build'/('ple-pipeline-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='',
                   HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
                       UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
             '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] +
            (['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target']+targets+['-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-R', '^('+'|'.join(tests)+')$'],
            ['python3', '-B', str(root/'tools/check-read-ahead-original.py'),
             '--binary', str(build/'test-read-ahead'), '--output', str(output/(name+'-read-ahead-original'))],
            ['python3', '-B', str(root/'tools/check-ple-pipeline-original.py'),
             '--binary', str(build/'test-ple-pipeline'), '--output', str(output/(name+'-pipeline-original'))],
            ['python3', '-B', str(root/'tools/check-row-gather-original.py'),
             '--binary', str(build/'test-row-gather'), '--output', str(output/(name+'-row-gather-original'))],
        ]
        for i, call in enumerate(calls):
            with (output/(name+'-'+str(i)+'.log')).open('xb') as log:
                result = subprocess.run(call, cwd=root, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            records.append(dict(configuration=name, argv=call, exit_code=result.returncode))
            print(name, i, result.returncode, flush=True)
            if result.returncode:
                break
        if records[-1]['exit_code']:
            break
    unchanged = all(hashlib.sha256((root/n).read_bytes()).hexdigest() == h for n, h in hashes.items())
    proof = dict(scope='Synthetic HOST/STUB only; no GPU/model or performance qualification',
                 commands=records, exit_code=records[-1]['exit_code'], sources_unchanged=unchanged,
                 focused_ctest_count=len(tests), source_sha256=hashes)
    if not unchanged:
        proof['exit_code'] = 125
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('scope', 'exit_code', 'sources_unchanged', 'focused_ctest_count')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
