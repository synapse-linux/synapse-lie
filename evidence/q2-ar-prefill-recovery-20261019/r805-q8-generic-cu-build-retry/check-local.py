# SPDX-License-Identifier: MIT
"""Check the bounded retry inputs locally, without compiler or GPU access."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    out = H / 'checks'
    out.mkdir(exist_ok=False)
    root = H / 'package/package-inputs'
    commands = [
        ('transport', [sys.executable, '-B', H / 'test-build-method.py']),
        ('capsule-inputs', [sys.executable, '-B', root / 'tools/qualification/q8-generic-cu-build.py',
                            '--root', root, '--check-inputs']),
        ('driver', [sys.executable, '-B', root / 'tools/qualification/test-q8-generic-cu-build.py', root])]
    records = []
    for label, argv in commands:
        run = subprocess.run(list(map(str, argv)), capture_output=True, timeout=90)
        (out / (label + '.stdout')).write_bytes(run.stdout)
        (out / (label + '.stderr')).write_bytes(run.stderr)
        records.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=run.returncode))
        (out / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
        assert run.returncode == 0, (label, run.stderr.decode(errors='replace'))
    previous = load('retry_freezer', H / 'freeze-build.py')
    p, verified, _, _ = previous.previous_closure()
    collected = previous.PREVIOUS / p['label'] / 'workspace'
    actual_database = json.loads((collected / 'build/private/compile_commands.json').read_bytes())
    custody_path = next((collected / 'evidence').rglob('actual-command-audit.json'))
    custody = json.loads(custody_path.read_bytes())
    database = copy.deepcopy(actual_database)
    edits = 0
    for row in database:
        if row['file'].endswith('/q8-generic-cu-probe.hip'):
            assert row['command'].count('-std=gnu++20') == 1
            row['command'] = row['command'].replace('-std=gnu++20', '-std=c++20')
            edits += 1
    assert edits == 2
    remote_root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label'] / 'workspace'
    gate = load('strict_compile_guard', ROOT / 'tools/qualification/check-q8-generic-cu-compile.py')
    try:
        gate.check_pair(actual_database, custody, remote_root, remote_root / 'build/private')
    except ValueError as exc:
        assert str(exc) == 'Unqualified code-generation option: -std=gnu++20'
    else:
        raise AssertionError('Original configured mismatch was not reproduced')
    replay = gate.check_pair(database, custody, remote_root, remote_root / 'build/private')
    assert replay['passed'] and not replay['actual_HIP_compile']
    report = dict(passed=True, CPU_only=True, commands=records, prior_failure_reproduced=True,
        original_failed_build_artifacts_verified=verified['artifact_hashes_verified'],
        hypothesized_strict_standard_command_replay_passed=True,
        actual_new_CMake_configuration=False, actual_new_HIP_compile=False,
        compile_guard_unchanged=True, numerical_sources_unchanged=True,
        preparation_sha256=hashlib.sha256((H / 'preparation.json').read_bytes()).hexdigest(),
        new_GPU_work=False, model_inference=False, future_grant=False)
    with (H / 'local-checks.json').open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'commands'}))


if __name__ == '__main__':
    main()
