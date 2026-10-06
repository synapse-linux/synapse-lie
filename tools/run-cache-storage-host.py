# SPDX-License-Identifier: MIT
"""Source-bound reactive cache storage HOST qualification, never model inference."""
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
    sources = ['CMakeLists.txt', 'include/lie/executor.h', 'include/lie/cache_storage.h',
               'src/cache_storage.c', 'tests/test_cache_storage.c',
               'tools/check-cache-storage-original.py', 'tools/run-cache-storage-host.py',
               'include/lie/cache_extent.h', 'src/cache_extent.c', 'tests/test_cache_extent.c']
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources}
    configs = [('san', 'gcc', 'Debug')] if args.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    records = []
    for name, compiler, kind in configs:
        build = root/'build'/('cache-storage-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
             '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] + (['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', 'lie_core', 'test-cache-storage', 'test-cache-extent', '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-V', '-R', '^(cache-storage-owner-cpu|cache-extent-contract-cpu)$'],
            ['python3', '-B', str(root/'tools/check-cache-storage-original.py'), '--binary', str(build/'test-cache-storage'), '--output', str(output/(name+'-original'))]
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
    unchanged = all(hashlib.sha256((root/name).read_bytes()).hexdigest() == h for name, h in hashes.items())
    proof = {'scope': 'Synthetic HOST byte ownership/original-AST controls only; no GPU/model/memory-fit or performance qualification',
             'commands': records, 'source_sha256': hashes, 'sources_unchanged': unchanged,
             'focused_ctest_count': 2, 'exit_code': records[-1]['exit_code'] if unchanged else 125}
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('scope', 'exit_code', 'sources_unchanged')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
