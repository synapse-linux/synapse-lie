# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM stage diagnosis requires gfx1151")
endif()
project(lie_ssm_stages LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(NOT DEFINED LIE_SSM_OBJECT OR NOT IS_ABSOLUTE "${LIE_SSM_OBJECT}" OR
   NOT EXISTS "${LIE_SSM_OBJECT}")
  message(FATAL_ERROR "The audited provider plus stage diagnostic object is required")
endif()
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-ssm-stage-qualify ../ssm-wave16-gpu.cpp "${LIE_SSM_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../ssm-wave16-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_compile_definitions(lie-ssm-stage-qualify PRIVATE LIE_QWEN_SSM_STAGE_DIAGNOSTIC=1)
target_include_directories(lie-ssm-stage-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-ssm-stage-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-ssm-stage-qualify PRIVATE -no-pie)
