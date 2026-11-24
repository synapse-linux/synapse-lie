# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM operand qualification requires gfx1151")
endif()
project(lie_ssm_planar_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(DEFINED LIE_SSM_OBJECT)
  if(NOT IS_ABSOLUTE "${LIE_SSM_OBJECT}" OR NOT EXISTS "${LIE_SSM_OBJECT}")
    message(FATAL_ERROR "The exact provider SSM object is required")
  endif()
  set(numerical "${LIE_SSM_OBJECT}")
  set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
else()
  set(numerical "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection.hip")
  set_source_files_properties(${numerical} PROPERTIES LANGUAGE HIP
    COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
endif()
list(APPEND numerical "${LIE_ROOT}/kernels/hip/qwen_flash/q8_planar.hip")
set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/q8_planar.hip" PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
add_executable(lie-ssm-planar-qualify ../ssm-planar-gpu.cpp ${numerical}
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../ssm-planar-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-ssm-planar-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-ssm-planar-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-ssm-planar-qualify PRIVATE -no-pie)

target_compile_definitions(lie-ssm-planar-qualify PRIVATE LIE_QWEN_SSM_PLANAR_DIAGNOSTIC=1)
