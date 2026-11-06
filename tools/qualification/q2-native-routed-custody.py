# SPDX-License-Identifier: MIT
"""Read the original routed build edge, including identical-command rebuilds.

The imported archive member remains the control. This reads retained build
metadata only; it does not compile, load code or touch a model payload.
"""
import importlib.util
from pathlib import Path
import re


def command_from_ninja(ninja, rules, log, source):
    reader_path = Path(__file__).with_name('q8-native-vector-custody.py')
    spec = importlib.util.spec_from_file_location('original_ninja_reader', reader_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.SOURCE, reader.SUFFIX = source, '/qwen_flash/routed.hip.o'
    rows = log.splitlines()
    reader.require(rows and rows[0] == '# ninja log v7', 'Wrong original log version')
    matches = []
    for line in rows[1:]:
        fields = line.split('\t')
        reader.require(len(fields) == 5, 'Malformed original Ninja execution row')
        if not fields[3].endswith(reader.SUFFIX):
            continue
        start, end, stamp, output, digest = fields
        reader.require(all(x.isascii() and x.isdecimal() for x in (start, end, stamp)) and
                       int(end) >= int(start) and int(stamp) > 0 and
                       re.fullmatch('[0-9a-f]{16}', digest), 'Invalid routed build row')
        matches.append(fields)
    reader.require(0 < len(matches) <= 32 and len({x[3] for x in matches}) == 1 and
                   len({x[4] for x in matches}) == 1, 'Ambiguous original routed commands')
    reader.require(all(int(a[2]) < int(b[2]) for a, b in zip(matches, matches[1:])),
                   'Nonmonotonic original routed compilation stamps')
    result = reader.command_from_ninja(ninja, rules, '# ninja log v7\n' + '\t'.join(matches[-1]) + '\n')
    result['all_original_log_entries'] = matches
    result['identical_command_rebuilds'] = len(matches) - 1
    return result
