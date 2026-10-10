# SPDX-License-Identifier: MIT
"""Source-bound mixed-capacity block/deferred-layer HOST qualification and legacy body audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def body(source, name):
    match = re.search(rb'(?:__device__[^\n]*|__global__[^\n]*)\b'+name.encode()+rb'\(', source)
    assert match, name
    start = match.start()
    end = source.index(b'{', match.end())+1
    depth = 1
    while depth:
        depth += (source[end] == ord('{'))-(source[end] == ord('}'))
        end += 1
    return source[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--san', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = ['CMakeLists.txt', 'include/lie/executor.h', 'include/lie/row_tables.h', 'src/row_tables.c',
               'include/lie/cuda_attn_multi.h', 'src/cuda_attn_multi_internal.h', 'src/cuda_attn_multi_contract.c',
               'src/cuda_attn_multi.c', 'src/cuda_attn_multi_storage.c', 'include/lie/cuda_qsa_score.h',
               'src/cuda_qsa_score_contract.c', 'kernels/cuda/attn_prep.cu', 'kernels/cuda/qsa_score.cu',
               'kernels/cuda/attention.cu', 'kernels/cuda/attn_multi_tables.cuh',
               'tests/test_attn_multi_storage.c', 'tests/test_attn_multi.c', 'tests/test_attn_multi_composition.c',
               'tests/attn_block_fixture.h', 'tests/test_qsa_storage.c', 'tests/test_qsa_score.c',
               'tools/check-multi-storage-original.py', 'tools/check-qsa-storage-original.py',
               'tools/run-qsa-storage-host.py', 'tools/run-multi-storage-host.py',
               'include/lie/cuda_attn_block.h', 'include/lie/cuda_attn_layer.h', 'src/cuda_attn_internal.h',
               'src/cuda_attn_layer_internal.h', 'src/cuda_deferred_internal.h', 'src/cuda_guard.h', 'src/cuda_output_projection.h',
               'src/cuda_attn_block_contract.c', 'src/cuda_attn_block_multi_contract.c', 'src/cuda_attn_block_multi_storage_contract.c',
               'src/cuda_attn_block.c', 'src/cuda_attn_block_multi.c', 'src/cuda_attn_block_multi_storage.c',
               'src/cuda_attn_layer_contract.c', 'src/cuda_attn_layer.c', 'src/cuda_attn_layer_multi.c', 'src/cuda_attn_layer_multi_storage.c',
               'tests/test_attn_block.c', 'tests/test_attn_layer.c', 'tests/attn_layer_fixture.h',
               'tests/test_attn_multi_storage_composition.c', 'tools/run-multi-storage-composition-host.py']
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources}
    audit = {}
    for path, names in [('kernels/cuda/attn_prep.cu', ('prep_row', 'prep', 'prep_multi')),
                        ('kernels/cuda/qsa_score.cu', ('pool_block', 'pool', 'pool_multi', 'scores')),
                        ('kernels/cuda/attention.cu', ('chunk_row', 'chunks_multi', 'merge_multi', 'plan_multi'))]:
        prior = subprocess.run(['git', 'show', '6d9544b:'+path], cwd=root, capture_output=True)
        assert prior.returncode == 0
        current = (root/path).read_bytes()
        for name in names:
            assert body(current, name) == body(prior.stdout, name), (path, name)
            audit[path+':'+name] = hashlib.sha256(body(current, name)).hexdigest()
    legacy_runtime = {}
    for path in ('src/cuda_attn_block_multi.c', 'src/cuda_attn_layer_multi.c', 'src/cuda_attn_multi.c'):
        prior = subprocess.run(['git', 'show', 'c0dd5eb:'+path], cwd=root, capture_output=True)
        assert prior.returncode == 0 and prior.stdout == (root/path).read_bytes(), path
        legacy_runtime[path] = hashlib.sha256(prior.stdout).hexdigest()
    configs = [('san', 'gcc', 'Debug')] if args.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    records = []
    for name, compiler, kind in configs:
        build = root/'build'/('multi-storage-composition-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
             '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] + (['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', 'test-attn-multi-storage-composition', 'test-attn-block', 'test-attn-layer', 'test-attn-multi-storage', 'test-attn-multi',
             'test-attn-multi-composition', 'test-qsa-storage', 'test-qsa-score', '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-V', '-R',
             '^(attn-multi-storage-composition-contract-cpu|attn-block-contract-cpu|attn-layer-contract-cpu|attn-multi-storage-contract-cpu|attn-multi-contract-cpu|attn-multi-composition-contract-cpu|qsa-storage-contract-cpu|qsa-score-contract-cpu)$'],
            ['python3', '-B', str(root/'tools/check-multi-storage-original.py'), '--binary', str(build/'test-attn-multi-storage-composition'),
             '--output', str(output/(name+'-composition-original'))],
            ['python3', '-B', str(root/'tools/check-multi-storage-original.py'), '--binary', str(build/'test-attn-multi-storage'),
             '--output', str(output/(name+'-multi-original'))],
            ['python3', '-B', str(root/'tools/check-qsa-storage-original.py'), '--binary', str(build/'test-qsa-storage'),
             '--output', str(output/(name+'-qsa-original'))]
        ]
        for index, argv in enumerate(calls):
            with (output/(name+'-'+str(index)+'.log')).open('xb') as log:
                result = subprocess.run(argv, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            records.append({'configuration': name, 'argv': argv, 'exit_code': result.returncode})
            print(name, index, result.returncode, flush=True)
            if result.returncode:
                break
        if records[-1]['exit_code']:
            break
    unchanged = all(hashlib.sha256((root/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
    proof = {'scope': 'HOST mixed-capacity block/deferred-layer tables/views/retained-loans and fail-stop composition; CUDA guards remain source-only and model-unselected',
             'commands': records, 'source_sha256': hashes, 'sources_unchanged': unchanged,
             'legacy_device_body_sha256': audit, 'legacy_device_bodies_unchanged_from': '6d9544b',
             'focused_ctest_count': 8, 'legacy_runtime_sha256': legacy_runtime, 'legacy_runtime_unchanged_from': 'c0dd5eb', 'exit_code': records[-1]['exit_code'] if unchanged else 125}
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('scope', 'exit_code', 'sources_unchanged')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
