# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q8_generic_cu_review LANGUAGES C)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(native_custody "${LIE_ROOT}/evidence/q2-ar-prefill-recovery-20261019/r797-q8-native-command-custody/actual-command-audit.json")
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(ZLIB REQUIRED)
enable_testing()
foreach(mode normal sanitized)
  add_executable(q8_cu_archive_${mode} ../q8-generic-cu-archive.c)
  add_executable(q8_cu_archive_test_${mode} ../test-q8-generic-cu-archive.c)
  foreach(target q8_cu_archive_${mode} q8_cu_archive_test_${mode})
    target_compile_options(${target} PRIVATE -O2 -g -Wall -Wextra -Werror
      -pedantic-errors -UNDEBUG -fno-fast-math -ffp-contract=off)
    target_link_libraries(${target} PRIVATE ZLIB::ZLIB m)
    if(mode STREQUAL "sanitized")
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
  endforeach()
endforeach()
add_test(NAME q8-cu-transcript-mutants COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-review-q8-generic-cu.py")
add_test(NAME q8-native-command-mutants COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-native-vector-custody.py" "${native_custody}")
add_test(NAME q8-candidate-compile-command-mutants COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-generic-cu-compile.py" "${native_custody}")
add_test(NAME q8-cu-complete-archive-mutants COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-generic-cu-review.py"
  --checker $<TARGET_FILE:q8_cu_archive_normal>
  --generator $<TARGET_FILE:q8_cu_archive_test_normal>
  --sanitized-checker $<TARGET_FILE:q8_cu_archive_sanitized>
  --sanitized-generator $<TARGET_FILE:q8_cu_archive_test_sanitized>
  --output-root "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(q8-cu-transcript-mutants q8-native-command-mutants q8-candidate-compile-command-mutants q8-cu-complete-archive-mutants
  PROPERTIES TIMEOUT 1200 ENVIRONMENT
  "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1;ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
