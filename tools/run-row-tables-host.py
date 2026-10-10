# SPDX-License-Identifier: MIT
"""Focused HOST metadata qualification with retained commands/actual exit codes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--san', action='store_true')
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    reports = []; exit_code = 0
    for name, compiler, kind, san in ([('san', 'gcc', 'Debug', True)] if a.san else
                                    [('debug', 'gcc', 'Debug', False), ('release', 'clang', 'Release', False)]):
        build = root/'build'/('attention-row-tables-'+name+'-'+out.name)
        env = dict(os.environ, LC_ALL='C', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
        if san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        commands = [['cmake', '-S', str(root), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
                     '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON'] +
                    (['-DLIE_SANITIZERS=ON'] if san else []),
                    ['cmake', '--build', str(build), '--target', 'test-row-tables', '-j', '4'],
                    ['ctest', '--test-dir', str(build), '--output-on-failure', '-R', '^row-tables-contract-cpu$']]
        for i, argv in enumerate(commands):
            with (out/(name+'-'+str(i)+'.log')).open('xb') as log:
                r = subprocess.run(argv, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            reports.append(dict(configuration=name, argv=argv, exit_code=r.returncode))
            if r.returncode:
                exit_code = r.returncode; break
        if exit_code:
            break
    proof = dict(schema=1, commands=reports, exit_code=exit_code, cpu_metadata_only=True,
        source_sha256={p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in
            ('include/lie/row_tables.h', 'src/row_tables.c', 'tests/test_row_tables.c', 'CMakeLists.txt')})
    (out/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(exit_code)


if __name__ == '__main__':
    main()
