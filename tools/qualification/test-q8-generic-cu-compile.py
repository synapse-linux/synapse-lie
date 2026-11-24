# SPDX-License-Identifier: MIT
"""Generated command fixtures test the gate; they are not CMake/HIP evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

spec = importlib.util.spec_from_file_location('gate', Path(__file__).with_name('check-q8-generic-cu-compile.py'))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def main():
    if len(sys.argv) != 2:
        return 2
    evidence = Path(sys.argv[1]); native = json.loads(evidence.read_bytes())
    root = Path(__file__).resolve().parents[2]; build = root / 'build/generated-command-unit-fixture'
    source = root / 'tools/qualification/q8-generic-cu-probe.hip'
    definitions = shlex.split(native['command']['variables']['DEFINES'])
    flags = shlex.split(native['command']['variables']['FLAGS'])
    object_name = 'CMakeFiles/q8_generic_cu.dir/probe.hip.o'
    argv = ['/opt/rocm/llvm/bin/clang++', *definitions,
            '-I' + str(root / 'include'), '-I' + str(root / 'kernels/hip/qwen_flash'), '-I' + str(build),
            '-O2', '-g', '-DNDEBUG', '-std=c++20', '--offload-arch=gfx1151', *flags,
            '-mcumode', '-Wall', '-Wextra', '-Werror', '-o', object_name, '-x', 'hip', '-c', str(source)]
    row = dict(directory=str(build), file=str(source), command=shlex.join(argv), output=object_name)
    assert gate.check([row], native, root, build)['passed']
    refused = 0
    def reject(arguments=None, modify=None, changed_native=None):
        nonlocal refused
        value = copy.deepcopy(row)
        if arguments is not None:
            value['command'] = shlex.join(arguments)
        if modify is not None:
            modify(value)
        try:
            gate.check([value], native if changed_native is None else changed_native, root, build)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Unqualified compiler command accepted')
    for option in ('-ffast-math', '-fno-finite-math-only', '-mcumode', '-Werror', '-DWITH_GZFILEOP'):
        reject([v for v in argv if v != option])
    for option in ('-O0', '-ffinite-math-only', '-funsafe-math-optimizations', '-mwavefrontsize64',
                   '--offload-arch=gfx1100', '-DNEW=1', '-ULIE_QWEN_Q2_FORMATS', '-mcumode'):
        reject(argv + [option])
    reject(argv + ['-O2'])
    changed = argv.copy()
    fast, finite = changed.index('-ffast-math'), changed.index('-fno-finite-math-only')
    changed[fast], changed[finite] = changed[finite], changed[fast]
    assert changed != argv
    reject(changed)
    for before, after in (('chrono', 'cmath'), ('-DLIE_C17_SAMPLING=1', '-DLIE_C17_SAMPLING=0'),
                          ('-I' + str(build), '-I/foreign'), (object_name, '../candidate.o'),
                          (str(source), '/wrong.hip'), ('hip', 'c++'),
                          ('/opt/rocm/llvm/bin/clang++', '/other/compiler')):
        reject([after if value == before else value for value in argv])
    reject(modify=lambda r: r.__setitem__('output', 'other.o'))
    reject(modify=lambda r: r.__setitem__('directory', '/wrong'))
    reject(modify=lambda r: r.__setitem__('command', 3))
    for changed_native in (dict(native, passed=False), dict(native, original_and_selected_object_sha256='0' * 64),
                           dict(native, command=None)):
        reject(changed_native=changed_native)
    sentinel_name = 'CMakeFiles/q8_generic_wgp.dir/probe.hip.o'
    sentinel_argv = [('-mno-cumode' if v == '-mcumode' else sentinel_name if v == object_name else v) for v in argv]
    sentinel_argv.insert(1, '-DLIE_GENERIC_Q8_EXPECT_CUMODE=0')
    sentinel_row = dict(row, command=shlex.join(sentinel_argv), output=sentinel_name)
    pair = [row, sentinel_row]
    pair_result = gate.check_pair(pair, native, root, build)
    assert pair_result['passed'] and not pair_result['selected_control_recompiled']
    pair_refusals = 0
    def reject_pair(values):
        nonlocal pair_refusals
        try:
            gate.check_pair(values, native, root, build)
        except ValueError:
            pair_refusals += 1
        else:
            raise AssertionError('Invalid extraction-control pair accepted')
    for values in ([row], [sentinel_row], [row, row], [row, sentinel_row, sentinel_row]):
        reject_pair(values)
    for before, after in (('-mno-cumode', '-mcumode'),
                          ('-DLIE_GENERIC_Q8_EXPECT_CUMODE=0', '-DLIE_GENERIC_Q8_EXPECT_CUMODE=1'),
                          ('-DLIE_GENERIC_Q8_EXPECT_CUMODE=0', ''),
                          (sentinel_name, object_name)):
        values = copy.deepcopy(pair)
        values[1]['command'] = shlex.join([after if v == before else v for v in sentinel_argv if v != before or after])
        reject_pair(values)
    # Exercise actual standalone process, including nonzero exit on an unsafe
    # floating-point command, and preserve both result records in stdout.
    processes = []
    with tempfile.TemporaryDirectory(prefix='lie-q8-compile-gate-', dir='/tmp') as temporary:
        directory = Path(temporary); db = directory / 'commands.json'
        for unsafe in (False, True):
            value = dict(row)
            if unsafe:
                value['command'] += ' -ffinite-math-only'
            db.write_text(json.dumps([value, sentinel_row]))
            command = [sys.executable, '-B', str(Path(__file__).with_name('check-q8-generic-cu-compile.py')),
                       '--compile-db', str(db), '--native-custody', str(evidence),
                       '--native-sha256', hashlib.sha256(evidence.read_bytes()).hexdigest(),
                       '--root', str(root), '--build', str(build), '--output', str(directory / f'{unsafe}.json')]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
            assert result.returncode == int(unsafe)
            report = json.loads((directory / f'{unsafe}.json').read_bytes())
            assert report['passed'] is (not unsafe)
            processes.append(dict(actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                                  report=report))
    print(json.dumps(dict(passed=True, generated_command_not_actual_CMake=True, invalid_command_refusals=refused,
                          invalid_control_pair_refusals=pair_refusals,
                          actual_cli_controls=processes, actual_HIP_compile=False, GPU_work=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
