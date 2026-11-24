# SPDX-License-Identifier: MIT
"""Execute the real source/flag binding with CPU-only CMake targets."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

R = Path(__file__).resolve().parents[1]
# Exact generated address-only bodies from the qualified R643 composition.
QUALIFIED_BODIES = {
    'deferred': '344a50ebb54112ecf23287db45b7dae5bcb09aa018e429182ef494a737a446ec',
    'view': 'c90df8d43c1fc11103b41de8e8e4c547a3bfa5edb6183115214c05d4b4947b05',
}
output = Path(sys.argv[1]).resolve()
output.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix='run-', dir=output))
assert all(os.environ.get(k) == '-1' for k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
runtime = (R / 'cmake/gufo-runtime/CMakeLists.txt').read_text()
assert runtime.splitlines().count('lie_qwen_hc_up_panel_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")') == 1
source_recipe = (R / 'cmake/provider/Source.cmake').read_text()
assert source_recipe.count('list(APPEND manifests qwen-hc-up-panel-model-candidate-edits.json)') == 1
cases = [
    ('normal', True, 'gfx1151', False, False, 'native', (1, 0)),
    ('diagnostic', True, 'gfx1151', True, False, 'native', (0, 1)),
    ('other-comparison', True, 'gfx1151', False, True, 'native', (0, 0)),
    ('other-device', True, 'gfx1100', False, False, 'native', (0, 0)),
    ('unoptimized', False, 'gfx1151', False, False, 'native', (0, 0)),
    ('multiple-devices', True, 'gfx1151,gfx1100', False, False, 'native', (0, 0)),
    ('invalid-diagnostic-target', True, 'gfx1100', True, False, 'native', None),
    ('invalid-diagnostic-mix', True, 'gfx1151', True, True, 'native', None),
    ('missing-native-source', True, 'gfx1151', False, False, 'missing', None),
    ('duplicate-native-source', True, 'gfx1151', False, False, 'duplicate', None),
]
records = []
for name, optimized, architecture, diagnostic, other, mutation, expected in cases:
    folder = out / name
    folder.mkdir()
    native = [str(R / 'kernels/hip/qwen_flash' / f) for f in ['hc.hip', 'attention_fixed_surface.hip']]
    sources = native if mutation == 'native' else native[1:] if mutation == 'missing' else native + native[:1]
    (folder / 'unrelated.cpp').write_text('// SPDX-License-Identifier: MIT\nint unrelated;\n')
    config = f'''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_panel_binding LANGUAGES C CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(LIE_ROOT "{R}")
set(LIE_QWEN_Q2_OPTIMIZED {'ON' if optimized else 'OFF'})
set(LIE_HIP_ARCHITECTURE "{architecture}")
set(LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC {'ON' if diagnostic else 'OFF'} CACHE BOOL "")
set(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC {'ON' if other else 'OFF'})
set(native_sources "{';'.join(sources)}")
set_source_files_properties(${{native_sources}} PROPERTIES LANGUAGE CXX)
add_library(gufo_qwen38_flash_next OBJECT ${{native_sources}} "${{CMAKE_CURRENT_SOURCE_DIR}}/unrelated.cpp")
set_property(SOURCE "{native[0]}" APPEND PROPERTY COMPILE_DEFINITIONS LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=1)
set_property(SOURCE "{native[1]}" APPEND PROPERTY COMPILE_DEFINITIONS LIE_QWEN_SSM_LDS_COLOUR_ENABLED=1)
set_property(SOURCE ${{native_sources}} APPEND PROPERTY COMPILE_OPTIONS -O2)
set_property(SOURCE ${{native_sources}} APPEND PROPERTY INCLUDE_DIRECTORIES "${{CMAKE_CURRENT_SOURCE_DIR}}")
include("${{LIE_ROOT}}/cmake/qwen-hc-up-panel-delivery.cmake")
lie_qwen_hc_up_panel_bind_target(gufo_qwen38_flash_next "${{LIE_ROOT}}")
# No HIP compiler or kernel build: inspect generated commands only.
get_target_property(actual_sources gufo_qwen38_flash_next SOURCES)
foreach(source IN LISTS actual_sources)
  if(source MATCHES "[.]hip$")
    set_source_files_properties("${{source}}" PROPERTIES LANGUAGE CXX)
  endif()
endforeach()
'''
    (folder / 'CMakeLists.txt').write_text(config)
    child = subprocess.run(['cmake', '-G', 'Ninja', '-S', str(folder), '-B', str(folder / 'build')],
        capture_output=True, timeout=60)
    (folder / 'configure.log').write_bytes(child.stdout + child.stderr)
    if expected is None:
        assert child.returncode == 1 and (b'requires isolated optimized gfx1151' in child.stderr or
            b'requires one owning native source' in child.stderr), (name, child.returncode, child.stderr)
        records.append(dict(case=name, actual_exit_code=1, expected_refusal=True))
        continue
    assert child.returncode == 0, (name, child.returncode, child.stderr)
    commands = json.loads((folder / 'build/compile_commands.json').read_bytes())
    files = [p['file'] for p in commands]
    assert len(files) == len(set(files)), name
    for row in commands:
        flags = shlex.split(row['command'])
        for suffix, value in zip(['DEFAULT', 'DIAGNOSTIC'], expected, strict=True):
            assert f'-DLIE_QWEN_HC_UP_PANEL_MODEL_{suffix}={value}' in flags, (name, flags)
    if expected != (0, 0):
        assert not set(native) & set(files)
        for role, definition in [('deferred', 'LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=1'),
                                  ('view', 'LIE_QWEN_SSM_LDS_COLOUR_ENABLED=1')]:
            row = next(p for p in commands if p['file'].endswith('hc-up-panel-' + role + '.hip'))
            flags = shlex.split(row['command'])
            assert '-D' + definition in flags and '-O2' in flags and '-I' + str(folder) in flags
            body = folder / 'build/lie-hc-up-panel' / ('hc-up-panel-' + role + '-body.inc')
            assert hashlib.sha256(body.read_bytes()).hexdigest() == QUALIFIED_BODIES[role]
        assert sum(f.endswith('hc-up-panel-pack.hip') for f in files) == 1
        assert sum(f.endswith('hc-up-panel-entry.c') for f in files) == 1
    else:
        assert set(native) <= set(files) and not any('/tools/qualification/' in f for f in files)
    unrelated = next(p for p in commands if p['file'].endswith('/unrelated.cpp'))
    assert 'ISSUE_FENCE' not in unrelated['command'] and 'LDS_COLOUR' not in unrelated['command']
    records.append(dict(case=name, actual_exit_code=0, expected_definitions=expected,
        owning_sources_unique=True, prior_numerical_properties_inherited=True))
result = dict(passed=True, GPU_used=False, HIP_compilation_executed=False,
    full_product_configure_claimed=False, actual_production_binding_function_executed=True,
    generated_panel_bodies_exact_R643=True, cases=records,
    runtime_source_sha256=hashlib.sha256((R / 'cmake/gufo-runtime/CMakeLists.txt').read_bytes()).hexdigest(),
    binding_source_sha256=hashlib.sha256((R / 'cmake/qwen-hc-up-panel-delivery.cmake').read_bytes()).hexdigest())
(out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
(output / 'latest-result.json').write_text(json.dumps(dict(path=str(out / 'result.json'), **result), indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_only=True, binding_cases=len(cases))))
