# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private SSM epilogue qualification requires gfx1151")
endif()
project(lie_ssm_epilogue_vector LANGUAGES C CXX HIP)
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
foreach(role IN ITEMS candidate sentinel)
  set(extra)
  if(role STREQUAL "sentinel")
    set(extra --sentinel)
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/ssm-epilogue-vector-compose.py"
    "${CMAKE_CURRENT_BINARY_DIR}/${role}" ${extra} RESULT_VARIABLE composed)
  if(NOT composed EQUAL 0)
    message(FATAL_ERROR "Selected SSM source/entry anchors changed")
  endif()
  add_library(ssm_epilogue_vector_${role} OBJECT ../ssm-epilogue-vector-probe.hip)
  target_include_directories(ssm_epilogue_vector_${role} PRIVATE "${LIE_ROOT}/include"
    "${LIE_ROOT}/kernels/hip/qwen_flash" "${CMAKE_CURRENT_BINARY_DIR}/${role}")
  target_compile_definitions(ssm_epilogue_vector_${role} PRIVATE
    LIE_QWEN_SSM_Q8_BUFFER_ENABLED=1 LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=0
    LIE_QWEN_SSM_LDS_COLOUR_ENABLED=1 LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC=0)
  target_compile_options(ssm_epilogue_vector_${role} PRIVATE
    -O3 -g -ffast-math -fno-finite-math-only "SHELL:-include chrono")
endforeach()
# The sentinel is audited but is never linked into the GPU qualification client.
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(ssm-epilogue-vector-entry-${mode}
    "${CMAKE_CURRENT_BINARY_DIR}/candidate/test-entry.cpp"
    "${LIE_ROOT}/src/models/qwen_f16_projection.c"
    "${LIE_ROOT}/src/models/qwen_ssm_component.c")
  target_include_directories(ssm-epilogue-vector-entry-${mode} PRIVATE
    "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}/candidate")
  target_compile_options(ssm-epilogue-vector-entry-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(ssm-epilogue-vector-entry-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(ssm-epilogue-vector-entry-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ssm-epilogue-vector-entry-${mode} COMMAND ssm-epilogue-vector-entry-${mode})
  set_tests_properties(ssm-epilogue-vector-entry-${mode} PROPERTIES TIMEOUT 120 ENVIRONMENT
    "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
add_test(NAME ssm-epilogue-vector-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-ssm-epilogue-vector-compose.py")
add_test(NAME ssm-epilogue-vector-audit-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-ssm-epilogue-vector-audit.py")
