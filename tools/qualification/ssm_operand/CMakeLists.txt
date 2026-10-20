# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM operand qualification requires gfx1151")
endif()
project(lie_ssm_operand_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
set(numerical "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection.hip")
list(APPEND numerical "${LIE_ROOT}/kernels/hip/qwen_flash/ssm_operand.hip")
set_source_files_properties(${numerical} PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
add_executable(lie-ssm-operand-qualify ../ssm-operand-gpu.cpp ${numerical}
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../ssm-operand-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-ssm-operand-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-ssm-operand-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-ssm-operand-qualify PRIVATE -no-pie)
