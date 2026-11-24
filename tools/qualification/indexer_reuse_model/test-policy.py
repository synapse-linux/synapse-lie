# SPDX-License-Identifier: MIT
"""Configure the actual indexer policy block without compiling GPU code."""
import itertools
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=False)
runtime = (root / 'cmake/gufo-runtime/CMakeLists.txt').read_text()
begin = runtime.index('option(LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC\n')
end = runtime.index('# The shared C17 owner still validates', begin)
block = runtime[begin:end]
source = output / 'source'
source.mkdir()
(source / 'empty.c').write_text('/* SPDX-License-Identifier: MIT */\nint policy_fixture;\n')
(source / 'CMakeLists.txt').write_text('''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(indexer_policy LANGUAGES C)
add_library(gufo_qwen38_flash_next STATIC empty.c)
set(LIE_ROOT "''' + str(root) + '''")
set(GUFO_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/provider")
''' + block + '''
get_target_property(sources gufo_qwen38_flash_next SOURCES)
get_source_file_property(definitions
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  COMPILE_DEFINITIONS)
get_source_file_property(private_definition
  "${LIE_ROOT}/kernels/hip/qwen_flash/indexer_reuse_compare.hip"
  COMPILE_DEFINITIONS)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/effective.txt"
  CONTENT "${sources}\\n${definitions}\\n${private_definition}\\n")
''')
names = ('LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC',
         'LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC',
         'LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC')
records = []
for optimized, arch, flags in itertools.product((False, True), ('gfx1100', 'gfx1151'), itertools.product((False, True), repeat=3)):
    build = output / ('case-' + str(len(records)))
    argv = ['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja',
            '-DLIE_QWEN_Q2_OPTIMIZED=' + ('ON' if optimized else 'OFF'),
            '-DLIE_HIP_ARCHITECTURE=' + arch]
    argv += ['-D' + key + '=' + ('ON' if value else 'OFF') for key, value in zip(names, flags)]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    (output / (build.name + '.log')).write_text(result.stdout + result.stderr)
    conflict = sum(flags) > 1
    ineligible = any(flags) and not (optimized and arch == 'gfx1151')
    if conflict or ineligible:
        message = ('Select only one diagnostic indexer instance' if conflict else
                   'Indexer pair comparison requires optimized gfx1151')
        assert result.returncode != 0 and message in result.stdout + result.stderr, build
    else:
        assert result.returncode == 0, build
        effective = (build / 'effective.txt').read_text().splitlines()
        sources, definitions, private_definition = effective
        if flags[2]:
            assert sources.endswith('/indexer_reuse_compare.hip')
            assert definitions == 'LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1;LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=0'
            assert private_definition == 'LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC=1'
        elif not any(flags) and optimized and arch == 'gfx1151':
            assert sources.endswith('/indexer_reuse_compare.hip')
            assert definitions == 'LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1;LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=0'
            assert private_definition == 'LIE_QWEN_INDEXER_REUSE8_NORMAL=1'
        elif flags[1]:
            assert sources.endswith('/indexer_float_carry.hip')
            assert definitions == ('LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=' + str(int(not flags[1])) +
                                   ';LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=' + str(int(flags[1])))
        elif flags[0]:
            assert sources.endswith('/indexer_query_pair.hip')
            assert definitions == 'LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC=1'
        else:
            assert sources == 'empty.c' and definitions == 'NOTFOUND'
        if not flags[2] and not (not any(flags) and optimized and arch == 'gfx1151'):
            assert private_definition == 'NOTFOUND'
    records.append(dict(argv=argv, actual_exit_code=result.returncode,
                        expected_refusal=conflict or ineligible))
(output / 'result.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    configurations=len(records), actual_configures=records), indent=2) + '\n')
print('Actual indexer policy: 32 configurations; shared normal eight-query candidate and diagnostic isolation; no GPU execution')
