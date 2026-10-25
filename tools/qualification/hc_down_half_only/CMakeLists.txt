# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC half-only qualification requires gfx1151")
endif()
project(lie_hc_down_half_only_qualification LANGUAGES C CXX HIP)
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
find_package(ZLIB REQUIRED)
find_library(LIE_HSA_LIBRARY hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
find_path(LIE_HSA_INCLUDE_DIR hsa/hsa_ven_amd_loader.h PATHS /opt/rocm/include REQUIRED)
if(NOT IS_ABSOLUTE "${LIE_HC_HALF_OBJECT}" OR NOT EXISTS "${LIE_HC_HALF_OBJECT}")
  message(FATAL_ERROR "Pin the audited complete native/private numerical object")
endif()
set_source_files_properties("${LIE_HC_HALF_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
set_source_files_properties(../hc-down-chain-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
add_library(lie-hc-down-half-fixture OBJECT ../hc-down-chain-gpu.cpp
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_state.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c")
target_include_directories(lie-hc-down-half-fixture PRIVATE "${LIE_ROOT}/include")
target_compile_definitions(lie-hc-down-half-fixture PRIVATE
  LIE_HC_DOWN_HALF_ONLY_QUALIFICATION=1 LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC=1)
add_executable(lie-hc-down-half-only-qualify $<TARGET_OBJECTS:lie-hc-down-half-fixture> "${LIE_HC_HALF_OBJECT}")
target_link_libraries(lie-hc-down-half-only-qualify PRIVATE ZLIB::ZLIB)
add_executable(lie-hc-down-half-only-qualify-captured
  $<TARGET_OBJECTS:lie-hc-down-half-fixture> "${LIE_HC_HALF_OBJECT}"
  "${LIE_ROOT}/tools/qualification/capture-loaded-main.cpp")
target_include_directories(lie-hc-down-half-only-qualify-captured PRIVATE
  "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification" "${LIE_HSA_INCLUDE_DIR}")
target_link_libraries(lie-hc-down-half-only-qualify-captured PRIVATE ZLIB::ZLIB "${LIE_HSA_LIBRARY}" dl)
target_link_options(lie-hc-down-half-only-qualify-captured PRIVATE -Wl,--wrap=main)
