# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(lie_attention_uniform_keys_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private complete-chunk qualifier requires gfx1151")
endif()
foreach(obj IN ITEMS LIE_PARENT_OBJECT LIE_CANDIDATE_OBJECT)
  if(NOT IS_ABSOLUTE "${${obj}}" OR NOT EXISTS "${${obj}}")
    message(FATAL_ERROR "Pin both exact precompiled numerical objects")
  endif()
  set_source_files_properties("${${obj}}" PROPERTIES EXTERNAL_OBJECT TRUE)
endforeach()
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
find_path(LIE_HSA_INCLUDE hsa/hsa_ven_amd_loader.h PATHS /opt/rocm/include REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/attention-uniform-keys-fixture-compose.py"
  "${CMAKE_CURRENT_BINARY_DIR}/generated" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Frozen original fixture composition failed")
endif()
set(fixture "${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-gpu.cpp")
set_source_files_properties("${fixture}" PROPERTIES LANGUAGE HIP)
include(CTest)
foreach(mode normal sanitized)
  set(target lie-attention-uniform-keys-qualify-${mode})
  add_executable(${target} "${fixture}" "${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-plan.c"
    ../attention-query-group-plan.c "${LIE_ROOT}/src/models/qwen_attention.c"
    "${LIE_ROOT}/src/models/qwen_attention_view.c" "${LIE_ROOT}/src/dispatch.c"
    "${LIE_PARENT_OBJECT}" "${LIE_CANDIDATE_OBJECT}")
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include"
    "${LIE_ROOT}/tools/qualification" "${LIE_HSA_INCLUDE}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_options(${target} PRIVATE -O2 -g -Wall -Wextra -Werror
    -ffunction-sections -fdata-sections)
  target_link_options(${target} PRIVATE -Wl,--gc-sections)
  target_link_libraries(${target} PRIVATE "${LIE_HSA_RUNTIME}")
  if(mode STREQUAL sanitized)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP>:-Xarch_host;-fsanitize=address,undefined;-Xarch_host;-fno-omit-frame-pointer;-Xarch_host;-fno-pie>"
      "$<$<COMPILE_LANGUAGE:C>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-pie>")
    target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME attention_uniform_keys_reader_${mode} COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_BINARY_DIR}/generated/test-attention-query-group-review.py"
    --wave-staging --candidate-stem WmmaQkTaggedAttentionKernel
    --cpu-binary "$<TARGET_FILE:${target}>")
  set_tests_properties(attention_uniform_keys_reader_${mode} PROPERTIES TIMEOUT 120
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endforeach()
add_test(NAME attention_uniform_keys_extended_log COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_BINARY_DIR}/generated/test-attention-uniform-keys-review.py")
add_test(NAME attention_uniform_keys_fixture_composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-attention-uniform-keys-fixture-compose.py")
set(LIE_COMPILE_HIP OFF CACHE BOOL "No numerical recompilation in this qualifier" FORCE)
add_subdirectory("${LIE_ROOT}/tools/qualification/attention_uniform_keys" boundary)
