# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM tile qualification requires gfx1151")
endif()
project(lie_ssm_q8_tap_cache_component LANGUAGES C CXX HIP)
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
if(NOT IS_ABSOLUTE "${LIE_SSM_OBJECT}" OR NOT EXISTS "${LIE_SSM_OBJECT}")
  message(FATAL_ERROR "The immutable R609 numerical object is required")
endif()
file(SHA256 "${LIE_SSM_OBJECT}" actual_digest)
if(NOT actual_digest STREQUAL LIE_SSM_OBJECT_SHA256)
  message(FATAL_ERROR "The audited numerical object digest differs")
endif()
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
foreach(role IN ITEMS NATIVE CANDIDATE BOUNDARY)
  if(NOT LIE_SSM_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "The exact ${role} symbol is required")
  endif()
endforeach()
configure_file(../ssm_compact_q8/symbols.h.in ssm-tap-cache-symbols.h @ONLY)
find_package(ZLIB REQUIRED)
find_path(LIE_HSA_INCLUDE hsa/hsa.h PATHS /opt/rocm/include REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
add_executable(lie-ssm-q8-tap-cache-qualify ../ssm-wave16-gpu.cpp
  ../capture-loaded-main.cpp "${LIE_SSM_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
target_compile_definitions(lie-ssm-q8-tap-cache-qualify PRIVATE LIE_SSM_TAP_CACHE_COMPARISON=1)
target_include_directories(lie-ssm-q8-tap-cache-qualify PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}" "${LIE_HSA_INCLUDE}")
target_link_libraries(lie-ssm-q8-tap-cache-qualify PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-ssm-q8-tap-cache-qualify PRIVATE -no-pie -Wl,--wrap=main)
set_source_files_properties(../ssm-wave16-gpu.cpp ../capture-loaded-main.cpp
  PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(test IN ITEMS ssm-reviewer-dispatch ssm-stages ssm-register-b-review
    ssm-b-pingpong-review ssm-scale-register-review ssm-q8-native-address-review
    ssm-q8-tile128-review ssm-q8-tap-cache-review)
  add_test(NAME ${test} COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-${test}.py")
endforeach()
foreach(mode IN ITEMS normal sanitized)
  set(name ssm-tap-cache-graph-${mode})
  add_executable(${name} ../test-ssm-scale-register-graph.c
    "${LIE_ROOT}/src/models/qwen_f16_projection.c")
  target_compile_definitions(${name} PRIVATE LIE_TEST_SSM_Q8_ADDRESS=1)
  target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 120
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
