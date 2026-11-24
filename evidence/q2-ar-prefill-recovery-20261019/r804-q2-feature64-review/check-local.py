# SPDX-License-Identifier: MIT
"""Local CPU reviewer controls and source custody; never a GPU qualification."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
BASE = '9997a62fc1f285b45bec6709ac1cded2db9de653'
Q = ROOT / 'tools/qualification'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert not (H / 'preparation.json').exists(), 'Retain prior preparation'
    assert all(os.environ.get(key) == '-1' for key in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    import numpy
    numpy_root = Path(numpy.__file__).resolve().parent.parent
    assert numpy_root == Path('/home/paperboy/.cache/uv/archive-v0/9ux4cI6xDXwZMFfh')
    assert numpy.__version__ == '2.4.6'
    paths = ['review-q2-code-reuse.py', 'review-q2-feature64.py',
             'test-q2-feature64-review.py', 'q2-array-oracle.py',
             'review-attention-mask-union-run.py', 'test-q2-code-reuse-review.py',
             'test-q2-palette-stage-review.py', 'test-q2-fixed-surface-review.py',
             'test-q2-compact-code-stage-review.py']
    pins = {str((Q / name).relative_to(ROOT)): sha(Q / name) for name in paths}
    relative = 'tools/qualification/review-q2-code-reuse.py'
    old = subprocess.check_output(['git', 'show', BASE + ':' + relative], cwd=ROOT)
    new = (ROOT / relative).read_bytes()
    original, current = ast.parse(old), ast.parse(new)
    old_functions = {n.name: n for n in original.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: n for n in current.body if isinstance(n, ast.FunctionDef)}
    unchanged = []
    for name, function in old_functions.items():
        if name == 'log_check':
            continue
        assert ast.get_source_segment(old.decode(), function) == ast.get_source_segment(
            new.decode(), new_functions[name]), name
        unchanged.append(name)
    assert set(new_functions) - set(old_functions) == {'kernel_binding_check'}
    before, after = old_functions['log_check'], new_functions['log_check']
    assert len(before.body) == 14 and len(after.body) == 13
    assert isinstance(before.body[8], ast.Assert) and isinstance(before.body[9], ast.For)
    before.body[8:10] = ast.parse('kernel_binding_check(bindings,contract,kernel_geometries)').body
    before.args.kwonlyargs.append(ast.arg(arg='kernel_geometries'))
    before.args.kw_defaults.append(ast.Constant(value=None))
    assert ast.dump(before) == ast.dump(after), 'Changes outside legal kernel geometry'
    # The complete encoded FP64 / full-array oracle itself is byte-identical.
    for relative in ['tools/qualification/q2-array-oracle.py',
                     'tools/qualification/q2-full-array-proof.hpp']:
        assert subprocess.check_output(['git', 'show', BASE + ':' + relative], cwd=ROOT) == (
            ROOT / relative).read_bytes(), relative
    commands = []
    started = time.monotonic()
    for name in ['test-q2-feature64-review.py', 'test-q2-palette-stage-review.py',
                 'test-q2-fixed-surface-review.py', 'test-q2-compact-code-stage-review.py']:
        argv = [sys.executable, '-B', str(Q / name)]
        child = subprocess.run(argv, capture_output=True, timeout=60, cwd=ROOT)
        stem = name.removesuffix('.py')
        (H / (stem + '.stdout')).write_bytes(child.stdout)
        (H / (stem + '.stderr')).write_bytes(child.stderr)
        row = dict(argv=argv, actual_exit_code=child.returncode,
                   stdout_sha256=sha(H / (stem + '.stdout')),
                   stderr_sha256=sha(H / (stem + '.stderr')))
        commands.append(row)
        (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        assert child.returncode == 0, name
    result = json.loads((H / 'test-q2-feature64-review.stdout').read_bytes())
    assert result['passed'] and result['negative_controls'] == 63
    assert result['inherited_full_array_FP64_argument_timing_refusals'] == 76
    assert not result['actual_GPU_qualification'] and not result['performance_measured']
    assert all(sha(ROOT / name) == want for name, want in pins.items())
    out = dict(passed=True, source_sha256=sha(Path(__file__)), input_sha256=pins,
        baseline_commit=BASE, baseline_reader_sha256=hashlib.sha256(old).hexdigest(),
        unchanged_helper_source=unchanged, log_AST_only_legal_geometry_extracted=True,
        complete_FP64_and_full_array_oracles_byte_identical=True,
        numpy=dict(version=numpy.__version__, existing_archive=str(numpy_root),
                   existing_RECORD_sha256=sha(numpy_root / 'numpy-2.4.6.dist-info/RECORD'),
                   dependency_installed=False), commands=commands,
        new_reader_refusals=result['negative_controls'],
        inherited_complete_reader_refusals=result['inherited_full_array_FP64_argument_timing_refusals'],
        elapsed_seconds=time.monotonic() - started, actual_CMake_or_CTest=False,
        actual_HIP_compile_or_GPU_launch=False, model_or_harness_changed=False,
        performance_measured=False, normal_default_changed=False, future_grant=False)
    (H / 'preparation.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CPU_only=True, commands=len(commands),
                         new_refusals=63, inherited_refusals=76, new_GPU_work=False)))


if __name__ == '__main__':
    main()
