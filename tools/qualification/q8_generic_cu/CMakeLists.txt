# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Generic Q8 CU preparation requires gfx1151")
endif()
project(lie_q8_generic_cu LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/q8-generic-cu-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
  "${LIE_ROOT}/kernels/hip/qwen_flash/q8_vector_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Canonical generic Q8 source changed")
endif()
add_library(q8_generic_cu OBJECT ../q8-generic-cu-probe.hip)
target_include_directories(q8_generic_cu PRIVATE "${LIE_ROOT}/include"
  "${LIE_ROOT}/kernels/hip/qwen_flash" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(q8_generic_cu PRIVATE -O3 -g -ffast-math
  -fno-finite-math-only -include chrono -mcumode -Wall -Wextra -Werror)
enable_testing()
add_test(NAME q8-generic-cu-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-generic-cu-compose.py")
foreach(mode plain sanitized)
  add_library(q8_generic_cu_plan_${mode} STATIC
    "${LIE_ROOT}/src/models/qwen_vector.c" "${LIE_ROOT}/src/models/qwen_q8_planar.c")
  target_include_directories(q8_generic_cu_plan_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_generic_cu_plan_${mode} PRIVATE -Wall -Wextra -Werror)
  add_executable(q8_generic_cu_entry_${mode} ../test-q8-generic-cu-entry.cpp)
  target_include_directories(q8_generic_cu_entry_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_generic_cu_entry_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(q8_generic_cu_entry_${mode} PRIVATE q8_generic_cu_plan_${mode})
  if(mode STREQUAL "sanitized")
    foreach(target q8_generic_cu_plan_${mode} q8_generic_cu_entry_${mode})
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    endforeach()
    target_link_options(q8_generic_cu_entry_${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME q8-generic-cu-entry-${mode} COMMAND q8_generic_cu_entry_${mode})
endforeach()
