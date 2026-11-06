# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Q2 feature64 qualification requires gfx1151")
endif()
project(lie_q2_feature64_build LANGUAGES C CXX HIP)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(Q "${LIE_ROOT}/tools/qualification")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${Q}/q2-feature64-compose.py"
  --canonical "${LIE_ROOT}/kernels/hip/qwen_flash/routed.hpp"
  --output "${CMAKE_CURRENT_BINARY_DIR}/q2-feature64-generated.hpp"
  --fixture "${Q}/q2-wave-gpu.cpp"
  --fixture-output "${CMAKE_CURRENT_BINARY_DIR}/q2-feature64-gpu.cpp"
  COMMAND_ERROR_IS_FATAL ANY)
add_library(q2_feature64 OBJECT "${Q}/q2-feature64-probe.hip")
add_library(q2_extraction_sentinel OBJECT "${Q}/q2-feature64-sentinel.hip")
include("${LIE_ROOT}/native-options.cmake")
set(flag_gate "${CMAKE_CURRENT_BINARY_DIR}/compile-contract.json")
add_custom_command(OUTPUT "${flag_gate}"
  COMMAND "${Python3_EXECUTABLE}" -B "${Q}/check-q2-feature64-compile.py"
    --compile-db "${CMAKE_CURRENT_BINARY_DIR}/compile_commands.json"
    --native-custody "${LIE_ROOT}/inputs/native-custody.json"
    --native-sha256 "${LIE_NATIVE_CUSTODY_SHA256}"
    --root "${LIE_ROOT}" --build "${CMAKE_CURRENT_BINARY_DIR}" --output "${flag_gate}"
  DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/compile_commands.json"
    "${LIE_ROOT}/inputs/native-custody.json" "${Q}/check-q2-feature64-compile.py"
  VERBATIM)
foreach(target q2_feature64 q2_extraction_sentinel)
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include"
    "${LIE_ROOT}/kernels/hip/qwen_flash" "${Q}" "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(${target} PRIVATE ${LIE_Q2_NATIVE_DEFINITIONS})
  # Canonical shared templates contain intentionally unused fields in other
  # specializations. Retain those warnings without changing numerical source.
  target_compile_options(${target} PRIVATE ${LIE_Q2_NATIVE_OPTIONS} -Wall -Wextra -Werror
    -Wno-error=unused-variable -Wno-error=unused-parameter)
endforeach()
target_compile_definitions(q2_feature64 PRIVATE LIE_Q2_FEATURE64_PRIVATE_QUALIFIER=1)
set_source_files_properties("${Q}/q2-feature64-probe.hip" "${Q}/q2-feature64-sentinel.hip"
  PROPERTIES OBJECT_DEPENDS "${flag_gate}")
enable_testing()
add_subdirectory("${Q}/q2_feature64" host)
foreach(case IN ITEMS q2-feature64-review q2-fixed-surface-review q2-palette-stage-review
    q2-compact-code-stage-review)
  add_test(NAME ${case} COMMAND "${Python3_EXECUTABLE}" -B "${Q}/test-${case}.py")
endforeach()
add_test(NAME q2-feature64-build-contracts COMMAND "${Python3_EXECUTABLE}" -B
  "${Q}/test-q2-feature64-build-contracts.py" "${LIE_ROOT}/inputs/native-custody.json")
