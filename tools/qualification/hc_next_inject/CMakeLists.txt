# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC next-injection qualification requires explicit gfx1151")
endif()
project(lie_hc_next_inject_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
set(numerical ../hc-next-inject-gpu.cpp
  "${LIE_ROOT}/kernels/hip/qwen_flash/activations.hip"
  "${LIE_ROOT}/kernels/hip/qwen_flash/q8_stage.hip")
set_source_files_properties(${numerical} PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
add_executable(lie-hc-next-inject-qualify ${numerical}
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_token_ops.c"
  "${LIE_ROOT}/src/models/qwen_stage.c")
target_include_directories(lie-hc-next-inject-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-hc-next-inject-qualify PRIVATE ZLIB::ZLIB)
