# SPDX-License-Identifier: MIT
"""Refuse numerical ABI drift, changed compiler options and ambiguous custody."""
import copy
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), Q / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refuse(fn, *args):
    try:
        fn(*args)
    except (ValueError, KeyError):
        return
    raise AssertionError('Changed contract accepted')


def main():
    custody_path = Path(sys.argv[1]).resolve()
    native = json.loads(custody_path.read_bytes())
    gate, audit = load('check-q2-feature64-compile'), load('q2-feature64-images')
    root, build = Path('/qualified/source'), Path('/qualified/build')
    common = shlex.split(native['command']['variables']['FLAGS'])
    definitions = shlex.split(native['command']['variables']['DEFINES'])
    rows = []
    for role, file in [('candidate', 'q2-feature64-probe.hip'), ('sentinel', 'q2-feature64-sentinel.hip')]:
        src = str(root / 'tools/qualification' / file)
        args = ['/opt/rocm/llvm/bin/clang++', *definitions, *common, '-Wall', '-Wextra', '-Werror',
                '-Wno-error=unused-variable', '-Wno-error=unused-parameter']
        args += ['-I' + str(p) for p in [root / 'include', root / 'kernels/hip/qwen_flash', root / 'tools/qualification', build]]
        if role == 'candidate':
            args.append('-DLIE_Q2_FEATURE64_PRIVATE_QUALIFIER=1')
        args += ['-o', role + '.o', '-x', 'hip', '-c', src]
        rows.append(dict(directory=str(build), file=src, command=shlex.join(args)))
    gate.check_pair(rows, native, root, build)
    changed = []
    for arm in range(2):
        for before, after in [('-O3', '-O1'), ('-std=c++20', '-std=gnu++20'),
                              ('-fno-finite-math-only', '-ffinite-math-only'),
                              ('-include chrono', '-include cmath'), ('-DNDEBUG', '-UNDEBUG'),
                              ('gfx1151', 'gfx1100')]:
            sample = copy.deepcopy(rows)
            assert before in sample[arm]['command']
            sample[arm]['command'] = sample[arm]['command'].replace(before, after)
            changed.append(sample)
        for option in ['-mcumode', '-mno-cumode', '-ffast-math', '-I/other', '-DOTHER=1',
                       '-include cmath', '-std=c++17', '-flto', '-funsafe-math-optimizations']:
            sample = copy.deepcopy(rows)
            sample[arm]['command'] += ' ' + option
            # Repeating fast-math after fno-finite changes the effective order.
            changed.append(sample)
    for sample in [[], rows[:1], rows + rows, *changed]:
        refuse(gate.check_pair, sample, native, root, build)
    image = custody_path.with_name('native-routed.hsaco')
    readelf = '/opt/rocm/llvm/bin/llvm-readelf' if Path('/opt/rocm/llvm/bin/llvm-readelf').exists() else '/usr/bin/llvm-readelf'
    notes = subprocess.check_output([readelf, '--notes', image], text=True, timeout=30)
    audit.metadata(notes, audit.NATIVE_SYMBOL, 256)
    # LLVM aligns YAML values differently across versions: locate exact tokens.
    import re
    selected = re.split(r'(?m)^  - \.args:[ \t]*$', notes[notes.index('amdhsa.kernels:'):])
    index = next(i for i, text in enumerate(selected) if re.search(r'^    \.name:\s*' + re.escape(audit.NATIVE_SYMBOL) + r'\s*$', text, re.M))
    fragment = selected[index]
    abi_mutants = []
    for field, value in [('.kernarg_segment_size', '88'), ('.wavefront_size', '64'),
                         ('.workgroup_processor_mode', '0'), ('.max_flat_workgroup_size', '128'),
                         ('.private_segment_fixed_size', '32'), ('.sgpr_spill_count', '1'),
                         ('.vgpr_spill_count', '1'), ('.uses_dynamic_stack', 'true')]:
        altered, count = re.subn(r'(?m)^(    ' + re.escape(field) + r':)[ \t]*\S+', r'\1 ' + value, fragment)
        assert count == 1
        abi_mutants.append(notes.replace(fragment, altered, 1))
    for field, value in [('.offset', '4'), ('.size', '4'), ('.value_kind', 'by_value')]:
        altered, count = re.subn(r'(?m)^(\s+[- ]*' + re.escape(field) + r':)[ \t]*\S+', r'\1 ' + value, fragment, count=1)
        assert count == 1
        abi_mutants.append(notes.replace(fragment, altered, 1))
    abi_mutants += [notes.replace('amdgcn-amd-amdhsa--gfx1151', 'amdgcn-amd-amdhsa--gfx1100'),
                    notes + '\n    .name: ' + audit.NATIVE_SYMBOL + '\n', notes + '\namdhsa.kernels:\n']
    for sample in abi_mutants:
        refuse(audit.metadata, sample, audit.NATIVE_SYMBOL, 256)
    reader = load('q2-native-routed-custody')
    src = '/qualified/kernels/hip/qwen_flash/routed.hip'
    output = 'obj/qwen_flash/routed.hip.o'
    ninja = (f'build {output}: HIP_COMPILE {src} || order\n  DEFINES = -DNDEBUG\n'
             f'  FLAGS = -O3\n  INCLUDES = -I/include\n  DEP_FILE = {output}.d\n\n')
    rules = ('rule HIP_COMPILE\n  command = /opt/rocm/lib/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS '
             '-MD -MT $out -MF $DEP_FILE -o $out -x hip -c $in\n\n')
    log = '# ninja log v7\n' + ''.join(f'0\t1\t{stamp}\t{output}\t6efd672659c4c862\n' for stamp in (10, 20))
    assert reader.command_from_ninja(ninja, rules, log, src)['identical_command_rebuilds'] == 1
    for sample in [log.replace('20\t', '5\t'), log + log.splitlines()[-1] + '\n',
                   log.replace('20\t' + output + '\t6efd', '20\t' + output + '\t7efd'),
                   log.replace('0\t1\t20', '9\t1\t20'), log.replace('v7', 'v5')]:
        refuse(reader.command_from_ninja, ninja, rules, sample, src)
    print(json.dumps(dict(passed=True, compiler_refusals=33, ABI_refusals=len(abi_mutants),
                          original_rebuild_refusals=5, GPU_used=False)))


if __name__ == '__main__':
    main()
