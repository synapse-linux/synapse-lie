# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private HC paired-panel qualification requires gfx1151")
endif()
project(lie_hc_down_panel_pair LANGUAGES C CXX HIP)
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
if(NOT IS_ABSOLUTE "${LIE_HCD_REFERENCE_IMAGE}" OR NOT EXISTS "${LIE_HCD_REFERENCE_IMAGE}")
  message(FATAL_ERROR "Pin the retained actual-model HC image")
endif()
file(SHA256 "${LIE_HCD_REFERENCE_IMAGE}" native_actual)
if(NOT native_actual STREQUAL LIE_HCD_REFERENCE_IMAGE_SHA256)
  message(FATAL_ERROR "Actual-model HC image SHA256 mismatch")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16_body.inc"
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-panel-pair-compose.py"
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-panel-pair-fixture-compose.py"
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-buffer-entry.cpp")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-panel-pair-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/hc-down-panel-pair-body.inc"
  RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "The retained HC numerical body changed")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../hc-down-panel-pair-fixture-compose.py" entry-test
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-buffer-entry.cpp"
  "${CMAKE_CURRENT_BINARY_DIR}/test-hc-down-panel-pair-entry.cpp"
  RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "The HC enqueue-recorder protocol changed")
endif()
add_library(hc_down_panel_pair OBJECT ../hc-down-panel-pair-probe.hip)
target_include_directories(hc_down_panel_pair PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(hc_down_panel_pair PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS entry graph)
    if(kind STREQUAL "entry")
      set(source "${CMAKE_CURRENT_BINARY_DIR}/test-hc-down-panel-pair-entry.cpp")
    else()
      set(source "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-panel-pair.c")
    endif()
    set(name hc-down-panel-pair-${kind}-${mode})
    add_executable(${name} "${source}" "${LIE_ROOT}/src/models/qwen_hc.c"
      "${LIE_ROOT}/src/models/qwen_hc_state.c" "${LIE_ROOT}/src/models/qwen_token_ops.c")
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include"
      "${CMAKE_CURRENT_LIST_DIR}/..")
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
add_test(NAME hc-down-panel-pair-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-panel-pair-compose.py")
add_test(NAME hc-down-panel-pair-audit-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-panel-pair-audit.py"
  --reference "${LIE_HCD_REFERENCE_IMAGE}"
  --readelf /opt/rocm/llvm/bin/llvm-readelf --objdump /opt/rocm/llvm/bin/llvm-objdump
  --output "${CMAKE_CURRENT_BINARY_DIR}/audit-controls")
set_tests_properties(hc-down-panel-pair-audit-controls PROPERTIES TIMEOUT 180)
