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
    assert sha(Path(plan['numerical_client'])) == plan['numerical_client_sha256']
    for name, pin in plan['staged_sha256'].items():
        assert sha(root / name) == pin, name
    assert sha(root / 'catalog.py') == plan['original_inputs']['catalog_reader_sha256']
    spec = importlib.util.spec_from_file_location('original_F32_inputs', root / 'extract.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    catalog = runpy.run_path(str(root / 'catalog.py'))['catalog']
    extraction = dict(plan['original_inputs'])
    # Three bounded header traversals at most (catalog discovery, extractor
    # validation and its header hash), then exactly the four frozen payloads.
    fd = os.open(extraction['model_path'], os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NOATIME)
    with os.fdopen(fd, 'rb') as stream:
        assert module.identity(os.fstat(stream.fileno())) == extraction['model_identity']
        metadata = catalog(stream)
    assert 0 < metadata['catalog_end'] <= 32 * 1024**2
    extraction['catalog_bytes'] = metadata['catalog_end']
    (root / 'extraction-plan.json').write_text(json.dumps(extraction, indent=2) + '\n')
    module.extract(extraction, catalog, root / 'inputs')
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
        assert sha(Path(plan['numerical_client'])) == plan['numerical_client_sha256']
        result['passed'] = True
    except BaseException as error:
        result['error'] = repr(error)
    (root / 'case-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    started = time.monotonic()
    raise SystemExit(main(Path(sys.argv[1])))
