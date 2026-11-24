# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.25)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
    message(FATAL_ERROR "Private HC subwave qualification requires gfx1151")
endif()
project(lie_hc_up_subwave_kernel LANGUAGES CXX HIP)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT LIE_HCU_PARENT_SOURCE OR NOT EXISTS "${LIE_HCU_PARENT_SOURCE}")
    message(FATAL_ERROR "The exact selected HC scalar source must be provided")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/hc-up-subwave-compose.py"
    "${LIE_HCU_PARENT_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}"
    RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
    message(FATAL_ERROR "Selected HC scalar source binding failed")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${LIE_HCU_PARENT_SOURCE}" "${LIE_ROOT}/tools/qualification/hc-up-subwave-compose.py")
add_library(hc_up_subwave OBJECT "${LIE_ROOT}/tools/qualification/hc-up-subwave-probe.hip")
target_include_directories(hc_up_subwave PRIVATE "${LIE_ROOT}/tools/qualification"
    "${LIE_ROOT}/kernels/hip/qwen_flash" "${CMAKE_CURRENT_BINARY_DIR}")
if(LIE_HCU_IMPORTED_CONTROL)
    target_compile_definitions(hc_up_subwave PRIVATE LIE_HCU_IMPORTED_CONTROL=1)
endif()
# HIP math intrinsics are parsed before the kernel-local FP pragma. Keep the
# original low/high rounding boundary in both the intrinsics and their caller.
target_compile_options(hc_up_subwave PRIVATE -O3 -g -ffast-math
    -fno-finite-math-only -fno-associative-math -include chrono)
