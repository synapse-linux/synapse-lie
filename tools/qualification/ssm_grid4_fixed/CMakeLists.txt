# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
 message(FATAL_ERROR "Private fixed SSM grid qualification requires gfx1151")
endif()
project(lie_ssm_grid4_fixed LANGUAGES C CXX HIP)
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
 "${CMAKE_CURRENT_LIST_DIR}/../ssm-grid4-fixed-compose.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
 "${CMAKE_CURRENT_LIST_DIR}/../ssm-grid4-fixed-compose.py"
 "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection_body.inc"
 "${CMAKE_CURRENT_BINARY_DIR}/ssm-grid4-fixed-body.inc" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
 message(FATAL_ERROR "Canonical SSM coordinate anchors changed")
endif()
add_library(ssm_grid4_fixed OBJECT ../ssm-grid4-fixed-probe.hip)
target_include_directories(ssm_grid4_fixed PRIVATE "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(ssm_grid4_fixed PRIVATE
 LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=1
 LIE_QWEN_SSM_Q8_BUFFER_ENABLED=1 LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=0
 LIE_QWEN_SSM_LDS_COLOUR_ENABLED=1 LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC=0)
target_compile_options(ssm_grid4_fixed PRIVATE -O3 -g -ffast-math -fno-finite-math-only -include chrono)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
 foreach(kind IN ITEMS entry map)
  set(name ssm-grid4-fixed-${kind}-${mode})
  if(kind STREQUAL "entry")
   add_executable(${name} ../test-ssm-grid4-fixed-entry.cpp
    "${LIE_ROOT}/src/models/qwen_f16_projection.c" "${LIE_ROOT}/src/models/qwen_ssm_component.c")
  else()
   add_executable(${name} ../test-ssm-grid4-fixed-map.c)
  endif()
  target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
   target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
   target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 120 ENVIRONMENT
   "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
 endforeach()
endforeach()
add_test(NAME ssm-grid4-fixed-composition COMMAND "${Python3_EXECUTABLE}" -B
 "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-grid4-fixed-compose.py")
