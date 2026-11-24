# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Q8 CU-mode preparation requires gfx1151")
endif()
project(lie_q8_cu_mode LANGUAGES C CXX HIP)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/q8-cu-mode-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
  "${LIE_ROOT}/kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Native Q8 rounding helper changed")
endif()
add_library(q8_cu_mode OBJECT ../q8-cu-mode-probe.hip)
target_include_directories(q8_cu_mode PRIVATE "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(q8_cu_mode PRIVATE -O3 -g -ffast-math -fno-finite-math-only -include chrono -mcumode)
