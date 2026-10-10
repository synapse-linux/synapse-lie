# SPDX-License-Identifier: MIT
"""Focused C17 ownership and unchanged-original HOST read-ahead controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--san', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = ['CMakeLists.txt', 'include/lie/read_ahead.h', 'src/read_ahead.c',
               'include/lie/io.h', 'src/io.c', 'tests/test_io.c', 'tests/test_read_ahead.c',
               'tools/check-read-ahead-original.py', 'tools/run-read-ahead-host.py']
    hashes = {n: hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sources}
    configurations = [('san', 'gcc', 'Debug')] if args.san else [
        ('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    records = []
    for name, compiler, kind in configurations:
        build = root/'build'/('read-ahead-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='',
                   HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
                       UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
             '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] +
            (['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', 'test-read-ahead', 'test-io', '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure',
             '-R', '^(read-ahead-owner-cpu|bounded-io-cpu)$'],
            ['python3', '-B', str(root/'tools/check-read-ahead-original.py'),
             '--binary', str(build/'test-read-ahead'),
             '--output', str(output/(name+'-original'))],
        ]
        for i, call in enumerate(calls):
            with (output/(name+'-'+str(i)+'.log')).open('xb') as log:
                result = subprocess.run(call, cwd=root, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            records.append(dict(configuration=name, argv=call, exit_code=result.returncode))
            if result.returncode:
                break
        if records[-1]['exit_code']:
            break
    unchanged = all(hashlib.sha256((root/n).read_bytes()).hexdigest() == h
                    for n, h in hashes.items())
    proof = dict(scope='Synthetic HOST only; no GPU/model or performance qualification',
                 commands=records, exit_code=records[-1]['exit_code'],
                 sources_unchanged=unchanged, source_sha256=hashes)
    if not unchanged:
        proof['exit_code'] = 125
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
