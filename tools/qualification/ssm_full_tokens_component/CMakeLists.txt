# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM complete-token qualification requires gfx1151")
endif()
project(lie_ssm_full_tokens_component LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT DEFINED LIE_SSM_FIXED_ROWS_KIND)
  set(LIE_SSM_FIXED_ROWS_KIND "full-tokens")
endif()
if(NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "full-tokens" AND
   NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "grid4-fixed" AND
   NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "k32-loop" AND
   NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "b-lookahead" AND
   NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "grid8")
  message(FATAL_ERROR "Unknown fixed-row SSM qualification kind")
endif()
if(NOT IS_ABSOLUTE "${LIE_SSM_OBJECT}" OR NOT EXISTS "${LIE_SSM_OBJECT}")
  message(FATAL_ERROR "The exact audited native/private numerical object is required")
endif()
if(NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "full-tokens")
  file(SHA256 "${LIE_SSM_OBJECT}" actual_digest)
  if(NOT actual_digest STREQUAL LIE_SSM_OBJECT_SHA256)
    message(FATAL_ERROR "The audited fixed-grid numerical object digest differs")
  endif()
endif()
foreach(role IN ITEMS NATIVE CANDIDATE BOUNDARY)
  if(NOT LIE_SSM_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "The audited ${role} symbol is required")
  endif()
endforeach()
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
configure_file(../ssm_compact_q8/symbols.h.in
  "${CMAKE_CURRENT_BINARY_DIR}/ssm-full-tokens-symbols.h" @ONLY)
find_package(ZLIB REQUIRED)
find_path(LIE_HSA_INCLUDE hsa/hsa.h PATHS /opt/rocm/include REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
set(name "lie-ssm-${LIE_SSM_FIXED_ROWS_KIND}-qualify")
add_executable(${name} ../ssm-wave16-gpu.cpp ../capture-loaded-main.cpp
  "${LIE_SSM_OBJECT}" "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
target_compile_definitions(${name} PRIVATE LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC=1)
if(LIE_SSM_FIXED_ROWS_KIND STREQUAL "grid4-fixed")
  target_compile_definitions(${name} PRIVATE LIE_SSM_GRID4_FIXED_COMPARISON=1)
  target_sources(${name} PRIVATE "${LIE_ROOT}/src/models/qwen_ssm_component.c")
elseif(LIE_SSM_FIXED_ROWS_KIND STREQUAL "grid8")
  target_compile_definitions(${name} PRIVATE LIE_SSM_GRID8_COMPARISON=1)
  target_sources(${name} PRIVATE "${LIE_ROOT}/src/models/qwen_ssm_component.c")
elseif(LIE_SSM_FIXED_ROWS_KIND STREQUAL "b-lookahead")
  target_compile_definitions(${name} PRIVATE LIE_SSM_B_LOOKAHEAD_COMPARISON=1)
  target_sources(${name} PRIVATE "${LIE_ROOT}/src/models/qwen_ssm_component.c")
elseif(LIE_SSM_FIXED_ROWS_KIND STREQUAL "k32-loop")
  target_compile_definitions(${name} PRIVATE LIE_SSM_K32_LOOP_COMPARISON=1)
  target_sources(${name} PRIVATE "${LIE_ROOT}/src/models/qwen_ssm_component.c")
endif()
target_include_directories(${name} PRIVATE "${LIE_ROOT}/include"
  "${CMAKE_CURRENT_BINARY_DIR}" "${LIE_HSA_INCLUDE}")
target_link_libraries(${name} PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(${name} PRIVATE -no-pie -Wl,--wrap=main)
set_source_files_properties(../ssm-wave16-gpu.cpp ../capture-loaded-main.cpp
  PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT LIE_SSM_FIXED_ROWS_KIND STREQUAL "full-tokens")
  add_test(NAME test-ssm-grid4-fixed-review COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-grid4-fixed-review.py")
endif()
if(LIE_SSM_FIXED_ROWS_KIND STREQUAL "k32-loop")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../ssm-k32-loop-compose.py" --review-test
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-grid4-fixed-review.py"
    "${CMAKE_CURRENT_BINARY_DIR}/test-ssm-k32-loop-review.py"
    RESULT_VARIABLE composed)
  if(NOT composed EQUAL 0)
    message(FATAL_ERROR "Canonical fixed-row reader controls changed")
  endif()
  add_test(NAME test-ssm-k32-loop-review COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_BINARY_DIR}/test-ssm-k32-loop-review.py")
endif()
if(LIE_SSM_FIXED_ROWS_KIND STREQUAL "grid8")
  add_test(NAME test-ssm-grid8-review COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-grid8-review.py")
endif()
if(LIE_SSM_FIXED_ROWS_KIND STREQUAL "b-lookahead")
  add_test(NAME test-ssm-b-lookahead-review COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-b-lookahead-review.py")
endif()
foreach(test IN ITEMS test-ssm-reviewer-dispatch test-ssm-stages
    test-ssm-register-b-review test-ssm-b-striped-review test-ssm-small-tile-review
    test-ssm-small-window test-ssm-scale-register-review test-ssm-scale-window
    test-ssm-full-tokens-review)
  add_test(NAME ${test} COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../${test}.py")
endforeach()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS compact-q8 scale-register full-tokens)
    set(name "ssm-graph-${kind}-${mode}")
    set(source "../test-ssm-scale-register-graph.c")
    if(kind STREQUAL compact-q8)
      set(source "../test-ssm-compact-q8-graph.c")
    endif()
    add_executable(${name} "${source}" "${LIE_ROOT}/src/models/qwen_f16_projection.c")
    if(kind STREQUAL full-tokens)
      target_compile_definitions(${name} PRIVATE LIE_TEST_SSM_FULL_TOKENS=1)
    endif()
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL sanitized)
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 120
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
