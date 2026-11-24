# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private SSM weight streaming requires gfx1151")
endif()
project(lie_ssm_weight_stream LANGUAGES C CXX HIP)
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
set(GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${Q}/ssm-weight-stream-compose.py" "${GENERATED}" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Selected SSM body/weight loads/entry changed")
endif()
add_library(ssm_weight_stream OBJECT ../ssm-weight-stream-probe.hip)
target_include_directories(ssm_weight_stream PRIVATE "${LIE_ROOT}/include"
  "${LIE_ROOT}/kernels/hip/qwen_flash" "${GENERATED}")
target_compile_definitions(ssm_weight_stream PRIVATE
  LIE_QWEN_SSM_Q8_BUFFER_ENABLED=1 LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=0
  LIE_QWEN_SSM_LDS_COLOUR_ENABLED=1 LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC=0)
target_compile_options(ssm_weight_stream PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono -mno-cumode)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(ssm-weight-stream-entry-${mode} "${GENERATED}/test-entry.cpp"
    "${LIE_ROOT}/src/models/qwen_f16_projection.c"
    "${LIE_ROOT}/src/models/qwen_ssm_component.c")
  target_include_directories(ssm-weight-stream-entry-${mode} PRIVATE
    "${LIE_ROOT}/include" "${GENERATED}")
  target_compile_options(ssm-weight-stream-entry-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(ssm-weight-stream-entry-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(ssm-weight-stream-entry-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ssm-weight-stream-entry-${mode} COMMAND ssm-weight-stream-entry-${mode})
  set_tests_properties(ssm-weight-stream-entry-${mode} PROPERTIES TIMEOUT 120 ENVIRONMENT
    "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
