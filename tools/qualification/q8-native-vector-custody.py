# SPDX-License-Identifier: MIT
"""Recover the retained native Q8 object's original Ninja-v7 compiler command.

Read-only original build/archive inspection. No configure/build, GPU or model
access. Hash matching is a build-log consistency check, not a security signature.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

OBJECT_SHA = 'a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa'
ARCHIVE_SHA = '05af46b251f86e4590f77205c4a3b2a376bd6493493755e248ef96d9595a39aa'
RECORDED_ROOT = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration'
RECORDED_BUILD = RECORDED_ROOT + '/build/q2-hc-recovery-r372b'
SOURCE = RECORDED_ROOT + '/kernels/hip/qwen_flash/vector.hip'
SUFFIX = '/qwen_flash/vector.hip.o'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command_from_ninja(ninja, rules, log):
    """Read only the exact scalar rule/edge form emitted by the retained CMake.

    This is not a permissive substitute for Ninja. Unexpected escaping, variable
    launchers, multiline values and response-file rules are refused.
    """
    require(len(ninja) < 2 * 1024**2 and len(rules) < 2 * 1024**2 and len(log) < 2 * 1024**2,
            'Excessive build metadata')
    lines = ninja.splitlines()
    matches = [(i, line) for i, line in enumerate(lines)
               if line.startswith('build ') and SUFFIX + ': ' in line]
    require(len(matches) == 1, 'Missing or ambiguous vector object edge')
    index, edge = matches[0]
    output, rest = edge[6:].split(': ', 1)
    pieces = rest.split()
    require(len(pieces) == 4 and pieces[2] == '||' and pieces[1] == SOURCE,
            'Unexpected vector source or dependency expression')
    rule_name = pieces[0]
    values = dict(out=output, **{'in': SOURCE})
    for line in lines[index + 1:]:
        if not line.startswith('  '):
            break
        key, separator, value = line[2:].partition(' = ')
        require(separator and key not in values and '$' not in value and '\x00' not in value,
                'Unexpected vector variable or continuation')
        values[key] = value
    require(all(key in values for key in ('DEFINES', 'FLAGS', 'INCLUDES', 'DEP_FILE')),
            'Missing compiler variables')
    require(not any(re.match(r'\s*(LAUNCHER|CODE_CHECK)\s*=', line) for line in lines),
            'Unrecorded global compiler launcher')
    rule_lines = rules.splitlines()
    anchors = [i for i, line in enumerate(rule_lines) if line == 'rule ' + rule_name]
    require(len(anchors) == 1, 'Missing or duplicate compiler rule')
    body = []
    for line in rule_lines[anchors[0] + 1:]:
        if not line.startswith('  '):
            break
        body.append(line[2:])
    commands = [line[len('command = '):] for line in body if line.startswith('command = ')]
    require(len(commands) == 1 and not any(line.startswith(('rspfile', 'rspfile_content')) for line in body),
            'Unsupported compiler command or response file')
    values.update(LAUNCHER='', CODE_CHECK='')
    def replace(match):
        key = match.group(1) or match.group(2)
        require(key in values, 'Unknown compiler variable: ' + key)
        return values[key]
    command = re.sub(r'\$\{([a-zA-Z_][a-zA-Z_0-9]*)\}|\$([a-zA-Z_][a-zA-Z_0-9]*)', replace, commands[0])
    require('$' not in command and '\n' not in command and len(command) <= 65536, 'Unsupported command encoding')
    argv = shlex.split(command)
    require(argv[0] == '/opt/rocm/lib/llvm/bin/clang++' and argv[-4:] == ['-x', 'hip', '-c', SOURCE],
            'Unexpected native compiler or language')
    require(argv.count('-o') == 1 and argv[argv.index('-o') + 1] == output and '-mcumode' not in argv,
            'Wrong native output or compiler mode')
    records = log.splitlines()
    require(records and records[0] == '# ninja log v7', 'Expected the original Ninja-v7 build log')
    hits = [row.split('\t') for row in records[1:] if len(row.split('\t')) == 5 and row.split('\t')[3] == output]
    require(len(hits) == 1, 'Missing or ambiguous executed vector log entry')
    start, end, mtime, _, command_hash = hits[0]
    require(start.isdigit() and end.isdigit() and mtime.isdigit() and int(end) >= int(start) and
            re.fullmatch('[0-9a-f]{16}', command_hash), 'Invalid native build log values')
    return dict(command=command, argv=argv, variables=values, rule=commands[0],
                output=output, log_entry=hits[0], command_hash=command_hash)


def inspect(archive, build, hash_tool):
    require(digest(archive) == ARCHIVE_SHA, 'Selected archive identity changed')
    extracted = subprocess.run(['ar', 'p', str(archive), 'vector.hip.o'], capture_output=True, timeout=30, check=False)
    require(extracted.returncode == 0 and hashlib.sha256(extracted.stdout).hexdigest() == OBJECT_SHA,
            'Selected original vector member changed')
    ninja, rules, log = build / 'build.ninja', build / 'CMakeFiles/rules.ninja', build / '.ninja_log'
    item = command_from_ninja(ninja.read_text(), rules.read_text(), log.read_text())
    original = build / item['output']
    require(original.is_file() and digest(original) == OBJECT_SHA and original.read_bytes() == extracted.stdout,
            'Original compiled object is not the selected native control')
    result = subprocess.run([str(hash_tool.resolve()), item['command']], capture_output=True, text=True,
                            timeout=15, check=False)
    require(result.returncode == 0 and result.stdout.strip() == item['command_hash'],
            'Expanded compiler command does not match the original executed Ninja log')
    # Deliberately alter optimization/mode, defines and include selection: none
    # may match the preserved original command. Do not execute these commands.
    mutants = [item['command'] + ' -mcumode', item['command'].replace('-O3', '-O1'),
               item['command'].replace('-DNDEBUG', '-UNDEBUG'),
               item['command'].replace('-include chrono', '-include cmath')]
    mutant_hashes = []
    for changed in mutants:
        require(changed != item['command'], 'Command mutation did not apply')
        r = subprocess.run([str(hash_tool.resolve()), changed], capture_output=True, text=True, timeout=15, check=False)
        require(r.returncode == 0 and r.stdout.strip() != item['command_hash'], 'Changed command accepted')
        mutant_hashes.append(r.stdout.strip())
    with tempfile.TemporaryDirectory(prefix='lie-q8-native-', dir='/tmp') as temporary:
        obj = Path(temporary) / 'vector.hip.o'; obj.write_bytes(extracted.stdout)
        debug = subprocess.run(['readelf', '--debug-dump=info', str(obj)], capture_output=True, text=True,
                               timeout=30, check=False)
        comment = subprocess.run(['readelf', '-p', '.comment', str(obj)], capture_output=True, text=True,
                                 timeout=30, check=False)
        require(debug.returncode == comment.returncode == 0 and len(debug.stdout) < 8 * 1024**2,
                'Cannot inspect native compiler/source metadata')
        markers = [line.strip() for line in debug.stdout.splitlines()
                   if 'DW_AT_producer' in line or 'DW_AT_comp_dir' in line or
                   ('DW_AT_name' in line and SOURCE in line)]
        require(any(SOURCE in line for line in markers) and any(RECORDED_BUILD in line for line in markers),
                'Native debug source/build identity differs')
        require('AMD clang version 22.0.0git' in comment.stdout and
                'f58b06dce1f9c15707c5f808fd002e18c2accf7e' in comment.stdout,
                'Native original compiler revision differs')
    return dict(passed=True, native_executed_command_custody=True,
                archive_sha256=ARCHIVE_SHA, original_and_selected_object_sha256=OBJECT_SHA,
                original_object_bytes=len(extracted.stdout), command=item,
                command_sha256=hashlib.sha256(item['command'].encode()).hexdigest(),
                Ninja_hash_tool_sha256=digest(hash_tool), rejected_command_mutations=mutant_hashes,
                input_sha256={str(p): digest(p) for p in (ninja, rules, log, original)},
                DWARF_identity=markers, compiler_comment=comment.stdout,
                original_object_mtime_ns=original.stat().st_mtime_ns,
                build_log_mtime_ns=int(item['log_entry'][2]),
                original_mtime_equal_to_log=original.stat().st_mtime_ns == int(item['log_entry'][2]),
                note='The v7 command hash binds the preserved build edge to the executed log. '
                     'Object equality and DWARF bind that build tree to the selected control; '
                     'the build-log command hash is not a cryptographic authenticity proof.',
                new_build=False, GPU_work=False, model_inference=False,
                actual_candidate_HIP_compile=False, actual_GPU_qualification=False, future_grant=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'original-build', 'hash-tool', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    args = p.parse_args(); out = dict(passed=False, GPU_work=False, new_build=False)
    try:
        out.update(inspect(args.archive, args.original_build, args.hash_tool))
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        out['error'] = repr(error)
    with args.output.open('x') as stream:
        json.dump(out, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(passed=out['passed'], output=str(args.output), error=out.get('error'))))
    return 0 if out['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
