# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC stage-width qualification requires gfx1151")
endif()
project(lie_hc_down_stage_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(NOT IS_ABSOLUTE "${LIE_HC_DOWN_OBJECT}" OR NOT EXISTS "${LIE_HC_DOWN_OBJECT}")
  message(FATAL_ERROR "Pin the unchanged selected HC-down object")
endif()
set_source_files_properties("${LIE_HC_DOWN_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_library(lie-hc-down-stage-kernel OBJECT ../hc-down-stage-probe.hip)
set_source_files_properties(../hc-down-stage-probe.hip PROPERTIES LANGUAGE HIP)
target_include_directories(lie-hc-down-stage-kernel PRIVATE "${LIE_ROOT}/include")
target_compile_options(lie-hc-down-stage-kernel PRIVATE -O3 -ffast-math -fno-finite-math-only -include chrono)
set_source_files_properties(../hc-down-chain-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
add_executable(lie-hc-down-stage-qualify ../hc-down-chain-gpu.cpp
  $<TARGET_OBJECTS:lie-hc-down-stage-kernel> "${LIE_HC_DOWN_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_state.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c")
target_include_directories(lie-hc-down-stage-qualify PRIVATE "${LIE_ROOT}/include")
target_compile_definitions(lie-hc-down-stage-qualify PRIVATE
  LIE_HC_DOWN_STAGE_QUALIFICATION=1 LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC=1)
target_link_libraries(lie-hc-down-stage-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-hc-down-stage-qualify PRIVATE -no-pie)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME hc_down_stage_review COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-review.py")
add_test(NAME hc_down_stage_ownership COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../prove-hc-down-tile.py" --stage128)
