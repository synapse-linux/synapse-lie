# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
 message(FATAL_ERROR "MTP cache qualification requires gfx1151")
endif()
project(lie_mtp_cache_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
add_executable(lie-mtp-cache-qualify ../mtp-cache-gpu.cpp
 "${LIE_ROOT}/kernels/hip/qwen_flash/attention_prepare.hip"
 "${LIE_ROOT}/src/models/qwen_attention.c"
 "${LIE_ROOT}/src/models/qwen_launch.c")
set_source_files_properties(../mtp-cache-gpu.cpp PROPERTIES LANGUAGE HIP
 COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/attention_prepare.hip"
 PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
target_compile_options(lie-mtp-cache-qualify PRIVATE -ffunction-sections -fdata-sections)
target_link_options(lie-mtp-cache-qualify PRIVATE -Wl,--gc-sections -no-pie)
target_include_directories(lie-mtp-cache-qualify PRIVATE "${LIE_ROOT}/include")
