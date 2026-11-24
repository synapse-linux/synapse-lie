# SPDX-License-Identifier: MIT
"""One bounded original-input numerical matrix; no model forward or timing."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def main(root):
    read = lambda path: json.loads(path.read_bytes())
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    plan = read(root / 'plan.json')
    assert sha(root / 'plan.json') == read(root / 'admission.json')['plan_sha256']
    assert plan['schema'] == 'lie.original-f32-numerical.v1'
    for name, pin in plan['staged_sha256'].items():
        assert sha(root / name) == pin, name
    env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
    with(root/'client-build.stdout').open('xb')as output,(root/'client-build.stderr').open('xb')as errors:
        built=subprocess.run([sys.executable,'-B',str(root/'build-client.py'),str(root)],env=env,stdout=output,stderr=errors,timeout=180)
    assert built.returncode==0,'Corrected client build failed'
    client_build=read(root/'client-build-result.json');assert client_build['passed']
    expected_client=client_build['binary_sha256']
    assert sha(Path(plan['numerical_client']))==expected_client
    (root/'inputs').mkdir()
    import shutil
    for name,row in plan['reused_inputs'].items():
        source=Path(row['path']);assert source.stat().st_size==row['bytes'] and sha(source)==row['sha256']
        shutil.copyfile(source,root/name)
        assert sha(root/name)==row['sha256']
    result = dict(passed=False, commands=[], model_inference=False,
        performance_assessed=False, loaded_code_object_bytes_verified=False,
        future_grant=False)
    try:
        for i, case in enumerate(plan['case_specs']):
            assert time.monotonic() - started < plan['build_seconds'] - 30
            stem = f"{i:02d}-{case['role']}-{case['rows']}-{case['mode']}"
            argv = [plan['numerical_client'], str(root / 'inputs' / (case['role'] + '.original-f32.bin')),
                    case['role'], str(case['rows']), case['mode'], str(root / stem)]
            env = {k:v for k,v in os.environ.items() if not k.startswith(('LIE_', 'ROCPROF_', 'HSA_'))}
            for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'HIP_VISIBLE_DEVICES',
                        'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
                env.pop(key, None)
            env.update(LC_ALL='C', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            if i in plan['profiled_case_indices']:
                argv = [plan['profiler_path'], '--kernel-trace', '--hip-trace',
                        '--output-format', 'csv', 'json', '--output-directory',
                        str(root / f'trace-{i:02d}'), '--', *argv]
                # Diagnostic loader log, never a preload or changed load path.
                env['LD_DEBUG'] = 'libs'
            timed_out = False
            with (root / (stem + '.jsonl')).open('xb') as output, (root / (stem + '.stderr')).open('xb') as errors:
                child = subprocess.Popen(argv, stdout=output, stderr=errors, env=env)
                try:
                    child.wait(timeout=plan['per_case_seconds'])
                except subprocess.TimeoutExpired:
                    timed_out = True
                    child.terminate();child.wait(timeout=10)
            result['commands'].append(dict(index=i, actual_exit_code=child.returncode,
                timed_out=timed_out, argv=argv, profiled=i in plan['profiled_case_indices']))
            (root / 'case-result.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(dict(case=i, role=case['role'], rows=case['rows'], mode=case['mode'],
                actual_exit_code=child.returncode, profiled=i in plan['profiled_case_indices'])), flush=True)
            assert child.returncode == 0 and not timed_out
        assert sha(Path(plan['numerical_client'])) == expected_client
        result['passed'] = True
    except BaseException as error:
        result['error'] = repr(error)
    (root / 'case-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    started = time.monotonic()
    raise SystemExit(main(Path(sys.argv[1])))
