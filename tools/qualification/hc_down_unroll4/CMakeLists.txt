# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private HC-down unroll qualification requires gfx1151")
endif()
project(lie_hc_down_unroll4 LANGUAGES C CXX HIP)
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
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT IS_ABSOLUTE "${LIE_HCD_REFERENCE_RECORD}" OR NOT EXISTS "${LIE_HCD_REFERENCE_RECORD}")
  message(FATAL_ERROR "Pin the retained real HC metadata record")
endif()
file(SHA256 "${LIE_HCD_REFERENCE_RECORD}" reference_actual)
if(NOT reference_actual STREQUAL LIE_HCD_REFERENCE_RECORD_SHA256)
  message(FATAL_ERROR "Retained HC metadata SHA256 mismatch")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16_body.inc"
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-unroll4-compose.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-unroll4-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/hc-down-unroll4-body.inc"
  RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "The original HC-down K16 source anchor changed")
endif()
add_library(hc_down_unroll4 OBJECT ../hc-down-unroll4-probe.hip)
target_include_directories(hc_down_unroll4 PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(hc_down_unroll4 PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc-down-unroll4-entry-${mode} ../test-hc-down-unroll4-entry.cpp
    "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_state.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c")
  target_include_directories(hc-down-unroll4-entry-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(hc-down-unroll4-entry-${mode} PRIVATE -O2 -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc-down-unroll4-entry-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc-down-unroll4-entry-${mode} PRIVATE
      -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc-down-unroll4-entry-${mode} COMMAND hc-down-unroll4-entry-${mode})
  set_tests_properties(hc-down-unroll4-entry-${mode} PROPERTIES TIMEOUT 120 ENVIRONMENT
    "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
add_test(NAME hc-down-unroll4-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-unroll4-compose.py")
add_test(NAME hc-down-unroll4-audit-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-unroll4-audit.py"
  --native-metadata "${LIE_HCD_REFERENCE_RECORD}")
