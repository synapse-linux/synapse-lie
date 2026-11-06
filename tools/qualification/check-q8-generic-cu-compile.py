# SPDX-License-Identifier: MIT
"""Reject a mismatched configured command before compiling the Q8 candidate TU."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex

OBJECT = 'a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa'
NINJA = '84ab2eeedae0c2a7'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(database, native, root, build, *, sentinel=False):
    require(type(native) is dict and type(native.get('command')) is dict and
            type(native['command'].get('variables')) is dict and
            all(type(native['command']['variables'].get(key)) is str for key in ('DEFINES', 'FLAGS')),
            'Invalid native custody fields')
    require(native.get('passed') is True and native.get('native_executed_command_custody') is True and
            native.get('original_and_selected_object_sha256') == OBJECT and
            native.get('command', {}).get('command_hash') == NINJA, 'Native executed command is not qualified')
    source = root / 'tools/qualification/q8-generic-cu-probe.hip'
    require(type(database) is list and 0 < len(database) <= 1000, 'Invalid compile database')
    rows = [row for row in database if type(row) is dict and row.get('file') == str(source)]
    require(len(rows) == 1, 'Missing or ambiguous candidate command')
    row = rows[0]
    require(row.get('directory') == str(build), 'Wrong compilation directory')
    require(type(row.get('command')) is str and len(row['command']) <= 65536, 'Invalid compiler command')
    argv = shlex.split(row['command'])
    require(argv and argv[0] in ('/opt/rocm/llvm/bin/clang++', '/opt/rocm/lib/llvm/bin/clang++'),
            'Unexpected candidate compiler')
    expected_defs = {v for v in shlex.split(native['command']['variables']['DEFINES'])}
    expected_defs.update(v for v in shlex.split(native['command']['variables']['FLAGS']) if v.startswith('-D'))
    if sentinel:
        expected_defs.add('-DLIE_GENERIC_Q8_EXPECT_CUMODE=0')
    mode_flag = '-mno-cumode' if sentinel else '-mcumode'
    include_paths = {str(root / 'include'), str(root / 'kernels/hip/qwen_flash'), str(build)}
    includes, definitions, options, chrono = set(), set(), [], 0
    output, compiled, language = None, None, None
    at = 1
    while at < len(argv):
        token = argv[at]; at += 1
        if token.startswith('-I'):
            require(len(token) > 2 and token[2:] in include_paths, 'Unqualified include selection')
            includes.add(token[2:])
        elif token.startswith('-D'):
            require(token in expected_defs, 'Additional or changed candidate definition')
            definitions.add(token)
        elif token in ('-include', '-o', '-c', '-x', '-MT', '-MF'):
            require(at < len(argv), 'Missing option argument')
            value = argv[at]; at += 1
            if token == '-include':
                require(value == 'chrono', 'Unqualified forced header'); chrono += 1
            elif token == '-o':
                require(output is None and value and Path(value).suffix == '.o', 'Wrong output option')
                output = value
            elif token == '-c':
                require(compiled is None and value == str(source), 'Wrong compiled source'); compiled = value
            elif token == '-x':
                require(language is None and value == 'hip', 'Wrong source language'); language = value
            else:
                path = Path(value) if Path(value).is_absolute() else build / value
                require(path.is_relative_to(build) and '..' not in path.parts, 'Wrong dependency-file path')
        else:
            require(token in ('-MD', '-MMD', '-O2', '-g', '-std=c++20', '--offload-arch=gfx1151',
                              '-O3', '-ffast-math', '-fno-finite-math-only', mode_flag,
                              '-Wall', '-Wextra', '-Werror', '-Wno-unused-command-line-argument'),
                    'Unqualified code-generation option: ' + token)
            options.append(token)
    require(definitions == expected_defs and includes == include_paths and chrono == 1,
            'Missing native definitions, includes or forced header')
    required = {'-O2', '-g', '-std=c++20', '--offload-arch=gfx1151', '-O3', '-ffast-math',
                '-fno-finite-math-only', mode_flag, '-Wall', '-Wextra', '-Werror',
                '-Wno-unused-command-line-argument'}
    require(required.issubset(options) and options.count(mode_flag) == 1, 'Incomplete mode compile options')
    require([v for v in options if v in ('-ffast-math', '-fno-finite-math-only')] ==
            ['-ffast-math', '-fno-finite-math-only'], 'Wrong floating-point option order')
    require([v for v in options if v in ('-O2', '-O3')][-1] == '-O3', 'Wrong effective optimization')
    require(output and compiled and language, 'Missing compiler invocation fields')
    output_path = Path(output) if Path(output).is_absolute() else build / output
    require(output_path.is_relative_to(build) and '..' not in output_path.parts, 'Output escapes candidate build')
    if 'output' in row:
        declared = Path(row['output']) if Path(row['output']).is_absolute() else build / row['output']
        require(declared == output_path, 'Compiler output differs from database')
    return dict(passed=True, configured_compiler=argv[0], candidate_argv=argv,
                native_definitions_exact=True, native_codegen_options_preserved=True,
                forced_header='chrono', compiler_axis=mode_flag,
                source_and_include_relocation=True, diagnostic_only_flags=['-Wall', '-Wextra', '-Werror'],
                actual_HIP_compile=False, actual_loaded_image=False, model_inference=False,
                GPU_work=False, future_grant=False)


def check_pair(database, native, root, build):
    """Both exact-source targets must have an admitted command before either
    object compiles. The WGP sentinel is never a linked/executed control."""
    require(type(database) is list and 0 < len(database) <= 1000, 'Invalid compile database')
    source = str(root / 'tools/qualification/q8-generic-cu-probe.hip')
    rows = [row for row in database if type(row) is dict and row.get('file') == source]
    require(len(rows) == 2, 'Both private compiler-mode targets are required')
    result = {}
    for role, target, sentinel in [('candidate', 'q8_generic_cu.dir', False),
                                    ('extraction_sentinel', 'q8_generic_wgp.dir', True)]:
        selected = []
        for row in rows:
            require(type(row.get('command')) is str, 'Invalid target command')
            args = shlex.split(row['command'])
            require(args.count('-o') == 1 and args.index('-o') + 1 < len(args), 'Missing object output')
            if target in Path(args[args.index('-o') + 1]).parts:
                selected.append(row)
        require(len(selected) == 1, 'Missing or ambiguous private mode target')
        result[role] = check(selected, native, root, build, sentinel=sentinel)
    require(result['candidate']['compiler_axis'] != result['extraction_sentinel']['compiler_axis'],
            'Compiler modes are identical')
    return dict(passed=True, targets=result, selected_control_recompiled=False,
                sentinel_linked_or_executed=False, actual_HIP_compile=False, GPU_work=False, future_grant=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('compile-db', 'native-custody', 'root', 'build', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--native-sha256', required=True)
    a = p.parse_args(); result = dict(passed=False, actual_HIP_compile=False, GPU_work=False)
    try:
        for path in (a.compile_db, a.native_custody):
            require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 * 1024**2,
                    'Missing or excessive build input')
        raw = a.native_custody.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == a.native_sha256, 'Native custody evidence hash differs')
        result.update(check_pair(json.loads(a.compile_db.read_bytes()), json.loads(raw), a.root.resolve(), a.build.resolve()))
        result['input_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in (a.compile_db, a.native_custody)}
    except (OSError, ValueError, TypeError, KeyError) as error:
        result['error'] = repr(error)
    # Ninja may rerun this dependency after reconfiguration: use atomic replace
    # so no compiler can observe a partially written success record.
    temporary = a.output.with_name(a.output.name + '.tmp')
    with temporary.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    temporary.replace(a.output)
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
