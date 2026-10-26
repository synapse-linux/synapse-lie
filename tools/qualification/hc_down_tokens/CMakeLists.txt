# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC token-width qualification requires gfx1151")
endif()
project(lie_hc_down_tokens_qualification LANGUAGES C CXX HIP)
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
add_library(lie-hc-down-tokens-kernel OBJECT ../hc-down-tokens-probe.hip)
add_library(lie-hc-down-matched-kernel OBJECT ../hc-down-stage-probe.hip)
foreach(target lie-hc-down-tokens-kernel lie-hc-down-matched-kernel)
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${target} PRIVATE -O3 -ffast-math -fno-finite-math-only -include chrono)
endforeach()
set_source_files_properties(../hc-down-tokens-probe.hip ../hc-down-stage-probe.hip PROPERTIES LANGUAGE HIP)
set_source_files_properties(../hc-down-chain-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
foreach(reference native matched)
  set(target "lie-hc-down-tokens-${reference}-qualify")
  add_executable(${target} ../hc-down-chain-gpu.cpp
    $<TARGET_OBJECTS:lie-hc-down-tokens-kernel>
    $<TARGET_OBJECTS:lie-hc-down-matched-kernel> "${LIE_HC_DOWN_OBJECT}"
    "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_state.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c")
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
  target_compile_definitions(${target} PRIVATE
    LIE_HC_DOWN_TOKENS_QUALIFICATION=1 LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC=1)
  if(reference STREQUAL "matched")
    target_compile_definitions(${target} PRIVATE LIE_HC_DOWN_TOKENS_MATCHED=1)
  endif()
  target_link_libraries(${target} PRIVATE ZLIB::ZLIB)
  target_link_options(${target} PRIVATE -no-pie)
endforeach()
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(mode normal sanitize)
  set(target "hc-down-tokens-graph-${mode}")
  add_executable(${target} ../test-hc-down-tokens-graph.c
    "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_state.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c")
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${target} PRIVATE -UNDEBUG)
  if(mode STREQUAL "sanitize")
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1" TIMEOUT 60)
endforeach()
add_test(NAME hc_down_legacy_review COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-review.py")
add_test(NAME hc_down_half_legacy_review COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-half-only-review.py")
add_test(NAME hc_down_tokens_ownership COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../prove-hc-down-tokens.py")
add_test(NAME hc_down_tokens_review COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-tokens-review.py")
