# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private complete output qualification requires gfx1151")
endif()
project(lie_output_fixed LANGUAGES C CXX HIP)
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
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection_body.inc"
  "${CMAKE_CURRENT_LIST_DIR}/../output-fixed-compose.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../output-fixed-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/output-fixed-body.inc" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Canonical plain-output guard anchors changed")
endif()
add_library(output_fixed OBJECT ../output-fixed-probe.hip)
target_include_directories(output_fixed PRIVATE "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(output_fixed PRIVATE LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=1
  LIE_QWEN_SSM_Q8_BUFFER_ENABLED=1 LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=0)
target_compile_options(output_fixed PRIVATE -O3 -g -ffast-math -fno-finite-math-only -include chrono)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(output-fixed-entry-${mode} ../test-output-fixed-entry.cpp
    "${LIE_ROOT}/src/models/qwen_f16_projection.c")
  target_include_directories(output-fixed-entry-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(output-fixed-entry-${mode} PRIVATE -O2 -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(output-fixed-entry-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(output-fixed-entry-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME output-fixed-entry-${mode} COMMAND output-fixed-entry-${mode})
  set_tests_properties(output-fixed-entry-${mode} PROPERTIES TIMEOUT 120
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
add_test(NAME output-fixed-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-output-fixed-compose.py")
add_test(NAME output-fixed-bounds COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../prove-output-fixed.py")
