# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC row-pair GPU qualification requires gfx1151")
endif()
project(lie_hc_down_rowpair_component LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT IS_ABSOLUTE "${LIE_SMALL_OBJECT}" OR NOT EXISTS "${LIE_SMALL_OBJECT}" OR IS_SYMLINK "${LIE_SMALL_OBJECT}")
  message(FATAL_ERROR "The audited R706 numerical object is required")
endif()
string(LENGTH "${LIE_SMALL_OBJECT_SHA256}" length)
file(SHA256 "${LIE_SMALL_OBJECT}" actual)
if(NOT length EQUAL 64 OR NOT actual STREQUAL LIE_SMALL_OBJECT_SHA256)
  message(FATAL_ERROR "The audited R706 numerical object digest is required")
endif()
if(NOT LIE_HCD_ROWPAIR_NATIVE_SYMBOL MATCHES "HcDownF16VecKernel" OR
    NOT LIE_HCD_ROWPAIR_CANDIDATE_SYMBOL MATCHES "HcDownRowPairF16Kernel")
  message(FATAL_ERROR "Both independently audited symbols are required")
endif()
set_source_files_properties("${LIE_SMALL_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
find_package(ZLIB REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 HINTS /opt/rocm/lib REQUIRED)
find_path(LIE_HSA_INCLUDE NAMES hsa/hsa_ven_amd_loader.h HINTS /opt/rocm/include REQUIRED)
add_executable(lie-hc-down-rowpair-qualify ../hc-down-rowpair-gpu.cpp
  ../capture-loaded-main.cpp "${LIE_SMALL_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_down_rowpair.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c")
set_source_files_properties(../hc-down-rowpair-gpu.cpp ../capture-loaded-main.cpp
  PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-O2;-g;-fno-fast-math;-ffp-contract=off;-include;chrono;-Wformat;-Werror=format")
target_include_directories(lie-hc-down-rowpair-qualify PRIVATE "${LIE_ROOT}/include")
target_include_directories(lie-hc-down-rowpair-qualify SYSTEM PRIVATE "${LIE_HSA_INCLUDE}")
target_compile_definitions(lie-hc-down-rowpair-qualify PRIVATE LIE_QWEN_HC_DOWN_ROWPAIR_DIAGNOSTIC=1
  LIE_HCD_ROWPAIR_NATIVE_SYMBOL="${LIE_HCD_ROWPAIR_NATIVE_SYMBOL}"
  LIE_HCD_ROWPAIR_CANDIDATE_SYMBOL="${LIE_HCD_ROWPAIR_CANDIDATE_SYMBOL}")
target_link_libraries(lie-hc-down-rowpair-qualify PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-hc-down-rowpair-qualify PRIVATE -no-pie -Wl,--wrap=main)
