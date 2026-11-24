# SPDX-License-Identifier: MIT
"""Bind native/current-pair/private-four arms to a separate full-array method."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('reuse_prepare', H / 'prepare.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
R, B = p.R, p.B
T = R / 'tools/qualification'
M = B / 'method'
read, sha, save = p.read, p.sha, p.save


def replace(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def main():
    assert all(os.environ.get(n) == '-1' for n in
               ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    built = read(H / 'build-receipt.json')
    assert built['passed'] and built['generic_pair_device_bytes_and_metadata_exact']
    for name, digest in built['source_sha256'].items():
        assert sha(R / name) == digest, name
    pins = p.pinned_runtime()
    M.mkdir()
    commands, source_pins = [], {}

    def original(name):
        path = T / name
        source_pins[str(path.relative_to(R))] = sha(path)
        return path.read_text()

    def run(label, argv, timeout=240):
        argv = list(map(str, argv))
        with (H / (label + '.log')).open('xb') as log:
            code = subprocess.run(argv, cwd=R, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
        commands.append(dict(label=label, argv=argv, actual_exit_code=code))
        save(H / 'fixture-commands.json', commands)
        assert code == 0, (label, code)

    host = original('indexer-query-pair-gpu.cpp')
    host = replace(host, 'lie_hip_qwen_indexer_float_carry', 'lie_hip_qwen_indexer_float_carry4', 2)
    host = replace(host, '{17,262127,0,4,512,65600,4}};',
        '{17,262127,0,4,512,65600,4},\n {2,262142,0,4,512,65600,0},{6,262138,0,4,512,65600,0}};')
    host = replace(host, 'std::vector<void*>paired;', 'std::array<void*,2>paired{};')
    host = replace(host, 'else if(p.gridDim.x==(rows+1)/2)paired.push_back(p.func);',
        'else if(p.gridDim.x==(rows+1)/2){require(!paired[0],"Duplicate two-query scorer");paired[0]=p.func;}'
        'else if(p.gridDim.x==(rows+3)/4){require(!paired[1],"Duplicate four-query scorer");paired[1]=p.func;}')
    host = replace(host, '(arm?256u:512u)', '(arm==2?128u:arm==1?256u:512u)')
    host = replace(host, '[512,256,256]', '[512,256,128]')
    host = replace(host, '[513,257,257]', '[513,257,129]')
    host = replace(host, 'LIEIXP02', 'LIEIXP03')
    host = replace(host, 'indexer-float-carry', 'indexer-query-reuse4')
    host = replace(host, '\\"numeric_cases\\":24', '\\"numeric_cases\\":26')
    host = replace(host, '\\"paired\\",\\"float-carry\\"', '\\"reuse-two\\",\\"reuse-four\\"')
    host = replace(host, 'paired_ms', 'reuse_two_ms')
    host = replace(host, 'carry_ms', 'reuse_four_ms')
    host = replace(host, 'Float carry entry refused', 'Four-query carry entry refused')
    (M / 'indexer-query-pair-gpu.cpp').write_text(host)
    # The second arm uses the selected model object, not a renamed half-carry
    # historical kernel. The third arm calls the distinct private four entry.
    probe = replace(original('indexer-query-pair-probe.hip'),
                    'return lie_hip_qwen_indexer_pair(b,stream);',
                    'return lie_hip_qwen_indexer_float_carry(b,stream);')
    (M / 'probe.hip').write_text(probe)

    review = original('review-indexer-float-carry.py')
    review = replace(review, '(17, 262127, 0, 4, 512, 65600, 4),\n]',
        '(17, 262127, 0, 4, 512, 65600, 4),\n'
        '    (2, 262142, 0, 4, 512, 65600, 0),\n'
        '    (6, 262138, 0, 4, 512, 65600, 0),\n]')
    review = review.replace('207', '209').replace('== 39', '== 41').replace('== 101', '== 103')
    review = review.replace('[513, 257, 257]', '[513, 257, 129]').replace('[512, 256, 256]', '[512, 256, 128]')
    prefix, suffix = review.split('def check(', 1)
    prefix = prefix.replace("'paired'", "'reuse_two'").replace("'carry'", "'reuse_four'")
    prefix = prefix.replace('paired_ms', 'reuse_two_ms').replace('carry_ms', 'reuse_four_ms')
    review = prefix + 'def check(' + suffix
    review = replace(review, 'synapse-lie.indexer-float-carry-component.v1',
                     'synapse-lie.indexer-query-reuse4-component.v1')
    review = review.replace('LIEIXP02', 'LIEIXP03').replace('Exact 24 numerical cases', 'Exact 26 numerical cases')
    review = review.replace('Float carry full-array parity', 'Four-query reuse full-array parity')
    (M / 'review-indexer-query-reuse4.py').write_text(review)
    for name in ('review-indexer-query-pair.py', 'prove-indexer-query-pair.py'):
        (M / name).write_text(original(name))
    tests = original('test-indexer-float-carry-review.py')
    tests = tests.replace('review-indexer-float-carry.py', 'review-indexer-query-reuse4.py')
    tests = tests.replace('207', '209').replace('== 39', '== 41')
    tests = tests.replace('[513, 257, 257]', '[513, 257, 129]').replace('[512, 256, 256]', '[512, 256, 128]')
    tests = tests.replace('paired_ms', 'reuse_two_ms').replace('carry_ms', 'reuse_four_ms')
    tests = tests.replace('carry_vs_paired', 'reuse_four_vs_reuse_two').replace('carry_vs_native', 'reuse_four_vs_native')
    tests = re.sub(r'\((39|40|41|100),', lambda m:'('+str(int(m[1])+2)+',', tests)
    tests = tests.replace('records=206', 'records=208')
    (M / 'test-review.py').write_text(tests)
    # These are copied unchanged only for remote standalone replay. The local
    # build includes the original shared header and C binding owner directly.
    (M / 'CMakeLists.txt').write_text('''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(indexer_reuse4 LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
 message(FATAL_ERROR "The private indexer qualification requires gfx1151")
endif()
find_package(ZLIB REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_library(HSA hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
set_source_files_properties(indexer-query-pair-gpu.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties("${PRIVATE_BUILD}/parent-indexer.hip.o" "${PRIVATE_BUILD}/parent-indexer_float_carry.hip.o" "${PRIVATE_BUILD}/reuse4.hip.o" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-indexer-reuse4-qualify indexer-query-pair-gpu.cpp probe.hip
 "${PRIVATE_BUILD}/parent-indexer.hip.o" "${PRIVATE_BUILD}/parent-indexer_float_carry.hip.o" "${PRIVATE_BUILD}/reuse4.hip.o"
 "${LIE_ROOT}/src/models/qwen_indexer_pair.c" "${LIE_ROOT}/src/models/qwen_indexer.c" "${LIE_ROOT}/src/models/qwen_launch.c")
target_include_directories(lie-indexer-reuse4-qualify PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification" /opt/rocm/include)
target_compile_definitions(lie-indexer-reuse4-qualify PRIVATE LIE_QUALIFY_INDEXER_FLOAT_CARRY=1)
target_compile_options(lie-indexer-reuse4-qualify PRIVATE -fno-fast-math -ffp-contract=off)
target_link_libraries(lie-indexer-reuse4-qualify PRIVATE ZLIB::ZLIB "${HSA}")
target_link_options(lie-indexer-reuse4-qualify PRIVATE -no-pie)
include(CTest)
add_test(NAME reuse4_independent_reviewer COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/test-review.py")
foreach(mode IN ITEMS normal sanitized)
 add_executable(binding_${mode} "${LIE_ROOT}/tools/qualification/test-indexer-query-pair-plan.c"
   "${LIE_ROOT}/tools/qualification/indexer-query-pair-plan.c" "${LIE_ROOT}/src/models/qwen_indexer_pair.c" "${LIE_ROOT}/src/models/qwen_indexer.c")
 target_include_directories(binding_${mode} PRIVATE "${LIE_ROOT}/include")
 target_compile_options(binding_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
 add_executable(loaded_${mode} "${LIE_ROOT}/tools/qualification/test-loaded-hip-code.cpp" "${LIE_ROOT}/tools/qualification/capture-loaded-main.cpp")
 target_include_directories(loaded_${mode} PRIVATE /opt/rocm/include)
 target_compile_options(loaded_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
 if(mode STREQUAL "sanitized")
  foreach(target IN ITEMS binding_${mode} loaded_${mode})
   target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
   target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
  endforeach()
 endif()
 add_test(NAME reuse4_binding_${mode} COMMAND binding_${mode})
 add_test(NAME reuse4_loaded_${mode} COMMAND loaded_${mode})
endforeach()
''')
    run('fixture-configure', ['cmake', '-G', 'Ninja', '-S', M, '-B', B / 'fixture-build',
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DLIE_ROOT='+str(R), '-DPRIVATE_BUILD='+str(B)])
    run('fixture-build', ['cmake', '--build', B / 'fixture-build', '--parallel', '2'])
    # Sanitizer processes run separately from this compiler wrapper so their
    # actual exits, including sandbox/tool failures, remain independently saved.
    run('fixture-method-checks', ['ctest', '--test-dir', B / 'fixture-build',
        '--output-on-failure', '-j', '1', '-E', 'sanitized'])
    binary = B / 'fixture-build/lie-indexer-reuse4-qualify'
    run('fixture-masked-build-info', [binary, '--build-info'])
    info = read(H / 'fixture-masked-build-info.log')
    assert info['arms'] == ['native', 'reuse-two', 'reuse-four'] and info['numeric_cases'] == 26
    images = p.extract_codeobjects(binary, B / 'images-fixture')
    expected = {}
    for role, arm in (('parent', 'native'), ('candidate', 'selected_pair'), ('carry', 'reuse_four')):
        entry = built['arms'][arm]
        raw = (R / entry['codeobject']).read_bytes()
        assert any(path.read_bytes() == raw for path in images), (role, 'Complete linked image changed')
        path = B / ('expected-' + role + '.hsaco')
        path.write_bytes(raw)
        expected[role] = dict(arm=arm, path=str(path.relative_to(R)), sha256=sha(path),
            symbol=entry['resources']['.name'], function_sha256=entry['ISA']['code_sha256'])
    assert pins == p.pinned_runtime()
    for path in sorted(M.iterdir()):
        if path.is_file(): source_pins[str(path.relative_to(R))] = sha(path)
    source_pins[str(Path(__file__).relative_to(R))] = sha(__file__)
    result = dict(passed=True, GPU_used=False, numerical_GPU_qualified=False,
        performance_assessed=False, selected_reference_unchanged=True,
        private_fixture=str(binary.relative_to(R)), fixture_sha256=sha(binary),
        build_info=info, loaded_image_roles=expected, source_sha256=source_pins,
        private_build_receipt_sha256=sha(H/'build-receipt.json'),
        numerical_cases=26, full_operand_records=41, total_archive_records=209,
        timed_full_array_comparisons=1008, measured_rounds_per_context=12,
        original_numeric_oracle_unchanged=True, R416_source_pins_preserved=len(pins),
        sanitizer_checks_pending=True)
    save(H / 'fixture-receipt.json', result)
    print(json.dumps(dict(passed=True, GPU_used=False, fixture_sha256=sha(binary),
        numerical_cases=26, three_image_roles_exact=True, sanitizer_checks_pending=True)))


if __name__ == '__main__':
    main()
