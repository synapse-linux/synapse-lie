# SPDX-License-Identifier: MIT
"""Exercise actual draft, archive, identity and failure gates without GPU use."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent / 'r414-hc-moe-rounded-sums-component'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def functions(path):
    return {node.name: ast.dump(node) for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}


def main():
    assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    keeper = load('reuse4_keeper', H / 'window-runner.py')
    reviewer = load('reuse4_reviewer', H / 'review.py')
    plan = json.loads((H / 'method-draft.json').read_text())
    old, new = functions(OLD / 'window-runner.py'), functions(H / 'window-runner.py')
    assert old.keys() == new.keys()
    changed = {name for name in old if old[name] != new[name]}
    assert changed == {'stage_bundle', 'validate_preflight', 'validate_scope'}, changed
    assert (H / 'drive-window.py').read_bytes() == (OLD / 'drive-window.py').read_bytes()
    assert (H / 'launch-window.py').read_text() == (OLD / 'launch-window.py').read_text().replace('ConnectTimeout=30', 'ConnectTimeout=15')
    assert 'StrictHostKeyChecking=yes' in (H / 'collect.py').read_text()
    rejected = []

    def reject(name, call):
        try:
            call()
        except (AssertionError, RuntimeError, ValueError, KeyError, TypeError):
            rejected.append(name)
        else:
            raise AssertionError('Accepted invalid ' + name)

    with tempfile.TemporaryDirectory(prefix='CPU-method-', dir=H) as temp:
        root = Path(temp)
        keeper.validate_scope(plan, root / 'absent', method_only=True)
        reject('draft-cannot-admit', lambda: keeper.validate_scope(plan, root / 'absent'))
        reject('existing-scope', lambda: keeper.validate_scope(plan, root, method_only=True))
        for field, value in [('schema', 'old'), ('label', 'old'), ('whole_seconds', 1201),
                ('per_command_seconds', 181), ('cpu_limit_mc', 100001), ('cpu_limit_mc', 0),
                ('future_grant', True), ('leases', ['unexpected']), ('lease_policy', 'other'),
                ('cases', []), ('case_seconds', {'fixture': 181}), ('operation_contract', {}),
                ('comparison_contract', {}), ('numeric_cases', []),
                ('installed_files', [{}]), ('fixed_environment', {'extra': '1'}), ('model_inference', True),
                ('production_default_changed', True), ('ports', [8000]), ('min_disk_free_bytes', 0),
                ('min_memory_available_kib', 0), ('runtime_min_memory_available_kib', 0), ('loaded_images', {})]:
            wrong = copy.deepcopy(plan)
            wrong[field] = value
            reject('scope-' + field, lambda wrong=wrong: keeper.validate_scope(wrong, root / 'absent', method_only=True))
        for role in ('parent', 'candidate', 'carry'):
            for field, value in [('sha256', '0'*64), ('bytes', 0)]:
                wrong = copy.deepcopy(plan)
                wrong['loaded_images'][role][field] = value
                reject('scope-image-' + role + '-' + field,
                       lambda wrong=wrong: keeper.validate_scope(wrong, root / 'absent', method_only=True))
        wrong = copy.deepcopy(plan)
        wrong['loaded_images']['carry'] = copy.deepcopy(wrong['loaded_images']['candidate'])
        wrong['staged_sha256']['expected-carry.hsaco'] = wrong['staged_sha256']['expected-candidate.hsaco']
        wrong['staged_sizes']['expected-carry.hsaco'] = wrong['staged_sizes']['expected-candidate.hsaco']
        reject('aliased-images', lambda: keeper.validate_scope(wrong, root / 'absent', method_only=True))

        files = {name: R / path for name, path in plan['local_inputs'].items()}
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode='w') as archive:
            for name, path in files.items():
                archive.add(path, arcname=name, recursive=False)
        raw.seek(0)
        stage = root / 'stage'
        stage.mkdir()
        keeper.sys = types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=raw))
        keeper.stage_bundle(stage, plan)
        for name in files:
            assert sha(stage / name) == plan['staged_sha256'][name]
            assert os.access(stage / name, os.X_OK) == (name.endswith('.py') or name == 'fixture')
        actual = subprocess.run([str(stage / 'fixture'), '--build-info'], capture_output=True, timeout=20)
        assert actual.returncode == 0
        identity = json.loads(actual.stdout)
        keeper.validate_preflight(identity)
        for field, value in [('operator', 'indexer-float-carry'), ('target', 'gfx1201'),
                ('numeric_cases', 24), ('arms', ['native', 'paired', 'float-carry']),
                ('queries', 'F16'), ('model_inference', True), ('performance_assessed', True)]:
            reject('preflight-' + field, lambda field=field, value=value:
                   keeper.validate_preflight(dict(identity, **{field: value})))

        for kind in ('unknown', 'traversal', 'missing', 'duplicate', 'symlink', 'hardlink', 'zero', 'size', 'hash'):
            raw = io.BytesIO()
            with tarfile.open(fileobj=raw, mode='w') as archive:
                if kind == 'missing':
                    pass
                elif kind == 'duplicate':
                    for _ in range(2):
                        archive.add(files['review.py'], arcname='review.py', recursive=False)
                else:
                    name = '../escape' if kind == 'traversal' else 'unknown' if kind == 'unknown' else 'review.py'
                    entry = tarfile.TarInfo(name)
                    data = files['review.py'].read_bytes()
                    entry.size = len(data)
                    if kind in ('symlink', 'hardlink'):
                        entry.type = tarfile.SYMTYPE if kind == 'symlink' else tarfile.LNKTYPE
                        entry.linkname = '/etc/passwd'
                        entry.size = 0
                    if kind == 'zero':
                        entry.size = 0
                    if kind == 'size':
                        data = b'x'
                        entry.size = 1
                    if kind == 'hash':
                        data = bytes([data[0] ^ 1]) + data[1:]
                    archive.addfile(entry, io.BytesIO(data) if entry.isfile() else None)
            raw.seek(0)
            dest = root / kind
            dest.mkdir()
            keeper.sys = types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=raw))
            reject('archive-' + kind, lambda: keeper.stage_bundle(dest, plan))

        failed = root / 'failed-child'
        failed.mkdir()
        (failed / 'plan.json').write_text(json.dumps(plan))
        dummy = failed / 'fixture'
        dummy.write_text('#!' + sys.executable + '\nraise SystemExit(7)\n')
        dummy.chmod(0o500)
        failure = subprocess.run([sys.executable, '-B', str(H / 'core-case.py'), str(failed), '0'],
                                 capture_output=True, timeout=10)
        assert failure.returncode == 7
        assert json.loads((failed / 'fixture-exit.json').read_text()) == dict(actual_exit_code=7, timed_out=False)

        # These are simulated CPU image reports, not evidence of actual GPU capture.
        report = dict(passed=True, memory_objects_observed=3, targets=[dict(name=role,
            expected_prefix_bytes=plan['loaded_images'][role]['bytes'],
            loaded_storage_bytes=plan['loaded_images'][role]['bytes']) for role in ('parent', 'candidate', 'carry')])
        def restore():
            for role in ('parent', 'candidate', 'carry'):
                (stage / ('loaded-' + role + '-storage.hsaco')).write_bytes(files['expected-' + role + '.hsaco'].read_bytes())
            (stage / 'loaded-codeobjects.json').write_text(json.dumps(report))
            (stage / 'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=0, timed_out=False)))
        restore()
        assert reviewer.loaded_images(stage, plan) == dict(actual_loaded_images_exact=True, distinct_loaded_images=3)
        for defect in ('parent-byte', 'candidate-byte', 'carry-byte', 'extra-byte', 'missing-target',
                'duplicate-target', 'wrong-size', 'failed-report', 'too-few-objects', 'bool-object',
                'command-failed', 'command-timeout'):
            restore()
            wrong_report = copy.deepcopy(report)
            if defect.endswith('-byte') and defect != 'extra-byte':
                role = defect.split('-')[0]
                target = stage / ('loaded-' + role + '-storage.hsaco')
                data = target.read_bytes()
                target.write_bytes(bytes([data[0] ^ 1]) + data[1:])
            elif defect == 'extra-byte':
                target = stage / 'loaded-carry-storage.hsaco'
                target.write_bytes(target.read_bytes() + b'x')
            elif defect == 'missing-target':
                wrong_report['targets'].pop()
            elif defect == 'duplicate-target':
                wrong_report['targets'][2] = wrong_report['targets'][1]
            elif defect == 'wrong-size':
                wrong_report['targets'][2]['loaded_storage_bytes'] += 1
            elif defect == 'failed-report':
                wrong_report['passed'] = False
            elif defect == 'too-few-objects':
                wrong_report['memory_objects_observed'] = 2
            elif defect == 'bool-object':
                wrong_report['memory_objects_observed'] = True
            elif defect == 'command-failed':
                (stage / 'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=7, timed_out=False)))
            elif defect == 'command-timeout':
                (stage / 'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=0, timed_out=True)))
            (stage / 'loaded-codeobjects.json').write_text(json.dumps(wrong_report))
            reject('loaded-' + defect, lambda: reviewer.loaded_images(stage, plan))
        reject('frozen-plan-sha', lambda: reviewer.check(failed, '0' * 64))

    result = dict(passed=True, CPU_only=True, GPU_used=False, admission=False,
        plan_kind='local-template-only', plan_sha256=sha(H / 'method-draft.json'),
        negative_controls=rejected, staged_files=len(files),
        masked_preflight=dict(actual_exit_code=actual.returncode, identity=identity),
        actual_nonzero_child_exit_preserved=True, entire_main_and_retirement_unchanged=True,
        unchanged_owned_helpers=sorted(set(old)-changed),
        simulated_image_reports_not_GPU_capture=True,
        source_sha256={name:sha(H/name) for name in ('prepare-method.py', 'window-runner.py', 'core-case.py', 'review.py', 'test-method.py')})
    with (H / 'method-checks.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=True, negative_controls=len(rejected), staged_files=len(files), GPU_used=False)))


if __name__ == '__main__':
    main()
