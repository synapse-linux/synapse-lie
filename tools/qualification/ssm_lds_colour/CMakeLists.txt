# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private SSM Q8 tile qualification requires gfx1151")
endif()
project(lie_ssm_lds_colour LANGUAGES C CXX HIP)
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
 "${CMAKE_CURRENT_LIST_DIR}/../ssm-lds-colour-compose.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
 "${CMAKE_CURRENT_LIST_DIR}/../ssm-lds-colour-compose.py"
 "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection_body.inc"
 "${CMAKE_CURRENT_BINARY_DIR}/ssm-lds-colour-body.inc" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
 message(FATAL_ERROR "Canonical LDS address anchors changed")
endif()
add_library(ssm_lds_colour OBJECT ../ssm-lds-colour-probe.hip)
target_include_directories(ssm_lds_colour PRIVATE "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(ssm_lds_colour PRIVATE
  LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=1
  LIE_QWEN_SSM_Q8_BUFFER_ENABLED=1 LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=0)
target_compile_options(ssm_lds_colour PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS entry layout)
    set(name ssm-lds-colour-${kind}-${mode})
    add_executable(${name} ../test-ssm-lds-colour-${kind}.cpp
      "${LIE_ROOT}/src/models/qwen_f16_projection.c")
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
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

add_test(NAME ssm-lds-colour-composition COMMAND "${Python3_EXECUTABLE}" -B
 "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-lds-colour-compose.py")
