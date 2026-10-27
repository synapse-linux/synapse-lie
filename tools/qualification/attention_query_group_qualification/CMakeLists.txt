# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_query_group_qualification LANGUAGES C HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private query-group qualification is scoped to gfx1151")
endif()
foreach(obj IN ITEMS LIE_PARENT_OBJECT LIE_QUERY_OBJECT)
  if(NOT IS_ABSOLUTE "${${obj}}" OR NOT EXISTS "${${obj}}")
    message(FATAL_ERROR "Pin exact retained parent and private query objects")
  endif()
  set_source_files_properties("${${obj}}" PROPERTIES EXTERNAL_OBJECT TRUE)
endforeach()
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
find_path(LIE_HSA_INCLUDE hsa/hsa_ven_amd_loader.h PATHS /opt/rocm/include REQUIRED)
set_source_files_properties(../attention-query-group-gpu.cpp PROPERTIES LANGUAGE HIP)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(mode IN ITEMS normal sanitized)
  if(mode STREQUAL "normal")
    set(target lie-attention-query-group-qualify)
  else()
    set(target lie-attention-query-group-qualify-sanitized)
  endif()
  add_executable(${target} ../attention-query-group-gpu.cpp
    ../attention-query-group-plan.c "${LIE_ROOT}/src/models/qwen_attention.c"
    "${LIE_ROOT}/src/dispatch.c" "${LIE_PARENT_OBJECT}" "${LIE_QUERY_OBJECT}")
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include" "${LIE_HSA_INCLUDE}")
  target_compile_options(${target} PRIVATE
    -O2 -g -Wall -Wextra -Werror -ffunction-sections -fdata-sections)
  target_link_options(${target} PRIVATE -Wl,--gc-sections)
  target_link_libraries(${target} PRIVATE "${LIE_HSA_RUNTIME}")
  if(mode STREQUAL "sanitized")
    # Instrument only host fixture/owner code; retained device objects are exact.
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP>:-Xarch_host;-fsanitize=address,undefined;-Xarch_host;-fno-omit-frame-pointer;-Xarch_host;-fno-pie>"
      "$<$<COMPILE_LANGUAGE:C>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-pie>")
    target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME attention_query_group_reader_${mode} COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-attention-query-group-review.py"
    --cpu-binary "$<TARGET_FILE:${target}>")
  set_tests_properties(attention_query_group_reader_${mode} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
