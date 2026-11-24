# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private packed HC qualification requires gfx1151")
endif()
project(lie_hc_down_packed LANGUAGES C CXX HIP)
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
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16_body.inc"
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-packed-compose.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-packed-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/hc-down-packed-body.inc"
  RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "The canonical HC-down LDS anchors changed")
endif()
add_library(hc_down_packed OBJECT ../hc-down-packed-probe.hip)
target_include_directories(hc_down_packed PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(hc_down_packed PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS binding entry layout)
    if(kind STREQUAL "binding")
      set(source ../test-hc-down-fixed-surface.c)
    elseif(kind STREQUAL "entry")
      set(source ../test-hc-down-packed-entry.cpp)
    else()
      set(source ../test-hc-down-packed-layout.c)
    endif()
    set(name hc-down-packed-${kind}-${mode})
    add_executable(${name} "${source}" "${LIE_ROOT}/src/models/qwen_hc.c"
      "${LIE_ROOT}/src/models/qwen_hc_state.c" "${LIE_ROOT}/src/models/qwen_token_ops.c")
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(${name} PRIVATE -O2 -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL "sanitized")
      target_compile_options(${name} PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 120 ENVIRONMENT
      "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
add_test(NAME hc-down-packed-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-packed-compose.py")
add_test(NAME hc-down-packed-coordinates COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../prove-hc-down-packed.py")
