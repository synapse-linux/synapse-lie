# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
 message(FATAL_ERROR "Q8 short-row qualification requires gfx1151")
endif()
project(lie_q8_short_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(reference "${LIE_ROOT}/evidence/refactor-e09-v-mtp-corpus-20261018/r179-q8-short/retained-vector.hip")
set(numerical "${LIE_ROOT}/kernels/hip/qwen_flash/q8_short.hip")
add_executable(lie-q8-short-qualify ../q8-short-gpu.cpp ${reference} ${numerical}
 "${LIE_ROOT}/src/models/qwen_q8_short.c" "${LIE_ROOT}/src/models/qwen_vector.c")
set_source_files_properties(../q8-short-gpu.cpp PROPERTIES LANGUAGE HIP
 COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
set_source_files_properties(${reference} ${numerical} PROPERTIES LANGUAGE HIP
 COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
target_include_directories(lie-q8-short-qualify PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip/qwen_flash")
target_link_options(lie-q8-short-qualify PRIVATE -no-pie)
