# SPDX-License-Identifier: MIT
"""CPU-only original-command parser/refusal and private-options checks."""
import importlib.util
import json
from pathlib import Path
import re
import shlex
import sys

spec = importlib.util.spec_from_file_location('custody', Path(__file__).with_name('q8-native-vector-custody.py'))
custody = importlib.util.module_from_spec(spec)
spec.loader.exec_module(custody)


def main():
    source = custody.SOURCE
    output = 'obj/' + source.lstrip('/') + '.o'
    ninja = (f'build {output}: HIP_COMPILE {source} || order\n'
             '  DEFINES = -DNDEBUG\n'
             '  FLAGS = -include chrono -O3 -ffast-math\n'
             '  INCLUDES = -I/include\n'
             f'  DEP_FILE = {output}.d\n\n')
    rules = ('rule HIP_COMPILE\n'
             '  command = ${LAUNCHER}${CODE_CHECK}/opt/rocm/lib/llvm/bin/clang++  $DEFINES $INCLUDES $FLAGS '
             '-MD -MT $out -MF $DEP_FILE -o $out -x hip -c $in\n\n')
    log = f'# ninja log v7\n0\t1\t1792950921955099451\t{output}\t84ab2eeedae0c2a7\n'
    result = custody.command_from_ninja(ninja, rules, log)
    assert result['argv'][-4:] == ['-x', 'hip', '-c', source]
    assert result['argv'][:2] == ['/opt/rocm/lib/llvm/bin/clang++', '-DNDEBUG']
    assert result['command'].startswith('/opt/rocm/lib/llvm/bin/clang++  -DNDEBUG')
    assert result['command_hash'] == '84ab2eeedae0c2a7'
    cases = [
        (ninja + ninja, rules, log),
        (ninja.replace(source, source + '-wrong'), rules, log),
        (ninja.replace('  FLAGS =', '  UNKNOWN ='), rules, log),
        (ninja.replace('-O3', '-O3 -mcumode'), rules, log),
        (ninja.replace('-O3', '-O3 $ENV'), rules, log),
        ('LAUNCHER = injected\n' + ninja, rules, log),
        (ninja.replace('  FLAGS =', '  FLAGS = -O3\n  FLAGS ='), rules, log),
        (ninja, rules + rules, log),
        (ninja, rules.replace('$FLAGS', '$UNKNOWN'), log),
        (ninja, rules.replace('  command =', '  rspfile = response\n  command ='), log),
        (ninja, rules.replace('clang++', 'other-compiler'), log),
        (ninja, rules, log.replace('v7', 'v5')),
        (ninja, rules, log + log.splitlines()[1] + '\n'),
        (ninja, rules, log.replace('84ab2eeedae0c2a7', 'not-a-hash')),
        (ninja, rules, log.replace('0\t1\t', '10\t1\t')),
    ]
    for values in cases:
        try:
            custody.command_from_ninja(*values)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid native build metadata accepted')
    options = Path(__file__).with_name('q8-generic-cu-native-options.cmake').read_text()
    definitions = shlex.split(re.search(r'set\(LIE_GENERIC_Q8_NATIVE_DEFINITIONS\s+(.*?)\)', options, re.S)[1])
    flags = shlex.split(re.search(r'set\(LIE_GENERIC_Q8_NATIVE_OPTIONS\s+(.*?)\)', options, re.S)[1])
    assert '-mcumode' not in flags and flags[-5:] == ['-O3', '-ffast-math', '-fno-finite-math-only',
                                                   '-Wno-unused-command-line-argument', '-DWITH_GZFILEOP']
    parent = Path(__file__).resolve().parents[2]
    if len(sys.argv) == 2:
        actual = json.loads(Path(sys.argv[1]).read_bytes())
        assert actual['passed'] and actual['native_executed_command_custody']
        variables = actual['command']['variables']
        assert ['-D' + value for value in definitions] == shlex.split(variables['DEFINES'])
        assert flags == shlex.split(variables['FLAGS'])
    candidate = (parent / 'tools/qualification/q8_generic_cu/CMakeLists.txt').read_text()
    assert 'foreach(target q8_generic_cu q8_generic_wgp)' in candidate
    assert 'target_compile_definitions(${target} PRIVATE ${LIE_GENERIC_Q8_NATIVE_DEFINITIONS})' in candidate
    assert 'target_compile_options(${target} PRIVATE ${LIE_GENERIC_Q8_NATIVE_OPTIONS} -Wall -Wextra -Werror)' in candidate
    assert 'target_compile_options(q8_generic_cu PRIVATE -mcumode)' in candidate
    assert 'target_compile_options(q8_generic_wgp PRIVATE -mno-cumode)' in candidate
    assert 'target_compile_definitions(q8_generic_wgp PRIVATE LIE_GENERIC_Q8_EXPECT_CUMODE=0)' in candidate
    print(json.dumps(dict(passed=True, invalid_build_metadata_refusals=len(cases),
                          native_definitions=len(definitions), native_options=len(flags),
                          requested_candidate_options_match_original=len(sys.argv) == 2,
                          actual_HIP_compile=False, GPU_work=False)))


if __name__ == '__main__':
    main()
