# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(lie_attention_uniform_keys LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(LIE_COMPILE_HIP "Build the private numerical object" OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/attention-uniform-keys-compose.py"
  "${CMAKE_CURRENT_BINARY_DIR}/generated" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Selected attention source binding failed")
endif()
include(CTest)
foreach(mode normal sanitized)
  set(target attention_uniform_keys_entry_${mode})
  add_executable(${target} "${CMAKE_CURRENT_BINARY_DIR}/generated/test-attention-uniform-keys-entry.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-plan.c" ../attention-query-group-plan.c
    "${LIE_ROOT}/src/models/qwen_attention.c"
    "${LIE_ROOT}/src/models/qwen_attention_view.c" "${LIE_ROOT}/src/dispatch.c")
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated" "${CMAKE_CURRENT_LIST_DIR}/..")
  target_compile_options(${target} PRIVATE -O2 -g -UNDEBUG -Wall -Wextra -Werror
    -ffunction-sections -fdata-sections)
  target_link_options(${target} PRIVATE -Wl,--gc-sections)
  if(mode STREQUAL sanitized)
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES TIMEOUT 120 ENVIRONMENT
    "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
add_test(NAME attention_uniform_keys_composition COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-attention-uniform-keys-compose.py")
if(LIE_COMPILE_HIP)
  if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
    message(FATAL_ERROR "Private complete-chunk attention requires gfx1151")
  endif()
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/attention-uniform-keys-compose.py"
    "${CMAKE_CURRENT_BINARY_DIR}/generated" RESULT_VARIABLE composed)
  if(NOT composed EQUAL 0)
    message(FATAL_ERROR "Selected numerical source binding failed")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${LIE_ROOT}/kernels/hip/qwen_flash/attention_wmma.hpp"
    "${LIE_ROOT}/tools/qualification/attention_qualified_source.py"
    "${LIE_ROOT}/tools/qualification/attention-uniform-keys-compose.py")
  add_library(attention_uniform_keys OBJECT ../attention-uniform-keys.hip)
  target_include_directories(attention_uniform_keys PRIVATE "${LIE_ROOT}/include"
    "${LIE_ROOT}/kernels/hip/qwen_flash" "${CMAKE_CURRENT_BINARY_DIR}/generated" "${CMAKE_CURRENT_LIST_DIR}/..")
  target_compile_options(attention_uniform_keys PRIVATE -O3 -g -ffast-math
    -fno-finite-math-only -include chrono -Wall -Wextra -Werror)
endif()
