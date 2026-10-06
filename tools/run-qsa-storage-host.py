# SPDX-License-Identifier: MIT
"""Source-bound QSA storage/stride HOST controls, with numerical body audit."""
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
    sources = ['CMakeLists.txt', 'include/lie/executor.h', 'include/lie/cuda_qsa_score.h',
               'include/lie/cuda_qsa.h', 'include/lie/cuda_cache_extent.h',
               'src/cuda_qsa_score_contract.c', 'src/cuda_qsa_contract.c',
               'kernels/cuda/qsa_score.cu', 'tests/test_qsa_storage.c', 'tests/test_qsa_score.c',
               'tests/test_attn_multi.c', 'tests/test_attn_multi_composition.c',
               'tools/check-qsa-storage-original.py', 'tools/run-qsa-storage-host.py']
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources}
    numerical = (root/'kernels/cuda/qsa_score.cu').read_bytes().split(b'\nenum { COMBINED=')[0]
    # A later additive integer-only capacity guard dispatches the unchanged
    # pool_block. Keep this legacy-body audit reusable without pretending the
    # added dispatch is itself a qualified CUDA kernel.
    marker = b'__global__ void pool_multi_storage('
    additional_dispatch = None
    if marker in numerical:
        start = numerical.index(marker)
        at = numerical.index(b'{', start)
        depth = 1
        end = at+1
        while depth:
            depth += (numerical[end] == ord('{')) - (numerical[end] == ord('}'))
            end += 1
        assert numerical[end:end+1] == b'\n'
        additional_dispatch = hashlib.sha256(numerical[start:end+1]).hexdigest()
        numerical = numerical[:start]+numerical[end+1:]
    prior = subprocess.run(['git', 'show', 'a8fbe3d:kernels/cuda/qsa_score.cu'], cwd=root, capture_output=True)
    assert prior.returncode == 0 and numerical == prior.stdout.split(b'\nenum { COMBINED=')[0]
    configs = [('san', 'gcc', 'Debug')] if args.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    records = []
    for name, compiler, kind in configs:
        build = root/'build'/('qsa-storage-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
             '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] + (['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', 'test-qsa-storage', 'test-qsa-score',
             'test-attn-multi', 'test-attn-multi-composition', '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-V', '-R',
             '^(qsa-storage-contract-cpu|qsa-score-contract-cpu|attn-multi-contract-cpu|attn-multi-composition-contract-cpu)$'],
            ['python3', '-B', str(root/'tools/check-qsa-storage-original.py'), '--binary', str(build/'test-qsa-storage'),
             '--output', str(output/(name+'-original'))]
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
    proof = {'scope': 'HOST metadata/alias/original-AST controls only; CUDA wrapper source is not compiled or model-selected here',
             'commands': records, 'source_sha256': hashes, 'sources_unchanged': unchanged,
             'numerical_body_sha256': hashlib.sha256(numerical).hexdigest(),
             'additional_uncompiled_storage_pool_dispatch_sha256': additional_dispatch,
             'numerical_body_unchanged_from': 'a8fbe3d', 'focused_ctest_count': 4,
             'exit_code': records[-1]['exit_code'] if unchanged else 125}
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('scope', 'exit_code', 'sources_unchanged')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
