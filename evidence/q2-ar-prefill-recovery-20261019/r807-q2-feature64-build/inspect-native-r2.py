# SPDX-License-Identifier: MIT
"""Bind the imported original Q2 object to its image and original build edge."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    inputs = H / 'inputs-r2'
    inputs.mkdir(exist_ok=False)
    reference = E / 'r757-q8-cu-normal-build-r6'
    prior = json.loads((reference / 'masked-build-plan.json').read_bytes())
    workspace = reference / prior['label'] / 'workspace'
    receipt = json.loads((workspace / 'build-receipt.json').read_bytes())
    archive = workspace / receipt['archives']['model']['path']
    assert sha(archive) == receipt['archives']['model']['sha256'] == '05af46b251f86e4590f77205c4a3b2a376bd6493493755e248ef96d9595a39aa'
    child = subprocess.run(['ar', 'p', str(archive), 'routed.hip.o'], capture_output=True, timeout=30)
    assert child.returncode == 0 and 0 < len(child.stdout) < 128 * 1024**2
    obj = inputs / 'native-routed.hip.o'
    obj.write_bytes(child.stdout)
    sys.path.insert(0, str(ROOT / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    images = extract_codeobjects(obj, inputs / 'images')
    assert len(images) == 1 and sha(images[0]) == '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0'
    assert images[0].stat().st_size == 2173616
    spec = importlib.util.spec_from_file_location('retained_ninja_reader', ROOT / 'tools/qualification/q2-native-routed-custody.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    build = ROOT / 'build/q2-hc-recovery-r372b'
    metadata = [build / name for name in ['build.ninja', 'CMakeFiles/rules.ninja', '.ninja_log']]
    command = reader.command_from_ninja(*(path.read_text() for path in metadata), str(ROOT / 'kernels/hip/qwen_flash/routed.hip'))
    original = build / command['output']
    assert original.read_bytes() == obj.read_bytes()
    header = E / 'r797-q8-native-command-custody/rapidhash.h'
    assert sha(header) == '263b42cbe8d4093ee0b1b8b6beaf3c24652babbbabddadb71103af2c814b40df'
    tool = H / 'ninja-hash'
    argv = ['cc', '-std=c17', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-I' + str(header.parent),
            str(ROOT / 'tools/qualification/ninja-v7-command-hash.c'), '-o', str(tool)]
    compiled = subprocess.run(argv, capture_output=True, timeout=30)
    (H / 'compile-hash.stdout').write_bytes(compiled.stdout)
    (H / 'compile-hash.stderr').write_bytes(compiled.stderr)
    (H / 'compile-hash-command.json').write_text(json.dumps(dict(argv=argv, actual_exit_code=compiled.returncode)) + '\n')
    assert compiled.returncode == 0, compiled.stderr.decode(errors='replace')
    checked = subprocess.run([str(tool), command['command']], capture_output=True, text=True, timeout=10)
    assert checked.returncode == 0 and checked.stdout.strip() == command['command_hash']
    changes = [command['command'] + ' -mcumode', command['command'].replace('-O3', '-O1'),
               command['command'].replace('-DNDEBUG', '-UNDEBUG'), command['command'].replace('-include chrono', '-include cmath')]
    mutants = []
    for value in changes:
        run = subprocess.run([str(tool), value], capture_output=True, text=True, timeout=10)
        assert value != command['command'] and run.returncode == 0 and run.stdout.strip() != command['command_hash']
        mutants.append(run.stdout.strip())
    undefined = subprocess.run(['nm', '-u', str(obj)], capture_output=True, text=True, timeout=15)
    defined = subprocess.run(['nm', '-g', '--defined-only', str(E / 'r803-q2-feature64-preparation/plan-normal')],
                             capture_output=True, text=True, timeout=15)
    assert undefined.returncode == defined.returncode == 0
    imports = {line.split()[-1] for line in undefined.stdout.splitlines() if line.split()[-1].startswith('lie_')}
    provided = {line.split()[-1] for line in defined.stdout.splitlines() if line.split()}
    assert imports and imports <= provided, sorted(imports - provided)
    comments = subprocess.run(['readelf', '-p', '.comment', str(obj)], capture_output=True, text=True, timeout=15)
    assert comments.returncode == 0 and 'f58b06dce1f9c15707c5f808fd002e18c2accf7e' in comments.stdout
    for name, raw in [('native-imports.txt', undefined.stdout), ('native-compiler.txt', comments.stdout)]:
        (H / name).write_text(raw)
    report = dict(passed=True, archive_sha256=sha(archive), archive=str(archive.relative_to(ROOT)),
        native_object_sha256=sha(obj), native_object_bytes=obj.stat().st_size,
        native_image_sha256=sha(images[0]), native_image_bytes=2173616,
        native_executed_command_custody=True, command=command,
        original_object_equals_selected_member=True, original_object=str(original.relative_to(ROOT)),
        original_object_mtime_ns=original.stat().st_mtime_ns, original_log_mtime_ns=int(command['log_entry'][2]),
        mtime_equals_log=original.stat().st_mtime_ns==int(command['log_entry'][2]),
        custody_scope='Archive/object bytes and executed command hash match; retained file mtime is reported separately, not an authenticity proof.',
        original_metadata_sha256={str(path.relative_to(ROOT)): sha(path) for path in metadata},
        Ninja_v7_hash_helper_sha256=sha(tool), four_changed_commands_refused=mutants,
        actual_native_C17_imports=sorted(imports), actual_R803_C17_symbols_resolve_imports=True,
        new_GPU_work=False, model_inference=False, native_control_recompiled=False, future_grant=False)
    with (H / 'native-custody.json').open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ['command', 'original_metadata_sha256']}))


if __name__ == '__main__':
    main()
