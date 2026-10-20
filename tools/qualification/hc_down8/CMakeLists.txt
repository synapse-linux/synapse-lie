# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "This private numerical candidate requires explicit gfx1151")
endif()
project(lie_hc_down8_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(numerical "${LIE_ROOT}/kernels/hip/qwen_flash/small.hip")
add_executable(lie-hc-down8-qualify ../hc-down8-gpu.cpp "${numerical}"
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_token_ops.c")
set_source_files_properties(../hc-down8-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
# Same numerical compilation policy as the retained owned SmallGemm module.
set_source_files_properties("${numerical}" PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
target_include_directories(lie-hc-down8-qualify PRIVATE "${LIE_ROOT}/include")
target_compile_definitions(lie-hc-down8-qualify PRIVATE LIE_HIP_ARCHITECTURE="gfx1151")
target_link_options(lie-hc-down8-qualify PRIVATE -no-pie)
