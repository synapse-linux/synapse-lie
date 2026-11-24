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
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
add_library(attention_single_query OBJECT ../attention-query-group.hip)
target_include_directories(attention_single_query PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip")
target_compile_options(attention_single_query PRIVATE -O3 -g -ffast-math -fno-finite-math-only
  -include chrono -Wall -Wextra -Werror)
add_library(attention_original_rebuilt OBJECT "${LIE_ROOT}/kernels/hip/qwen_flash/attention.hip")
target_include_directories(attention_original_rebuilt PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip")
target_compile_definitions(attention_original_rebuilt PRIVATE LIE_LONG_CONTEXT_WMMA=1)
target_compile_options(attention_original_rebuilt PRIVATE -O3 -g -ffast-math -fno-finite-math-only
  -include chrono -Wall -Wextra -Werror)
foreach(mode IN ITEMS normal sanitized)
  add_executable(attention_query_group_${mode} ../test-attention-query-group.c
    ../attention-query-group-plan.c "${LIE_ROOT}/src/models/qwen_attention.c" "${LIE_ROOT}/src/models/qwen_attention_view.c"
    "${LIE_ROOT}/src/dispatch.c")
  target_include_directories(attention_query_group_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(attention_query_group_${mode} PRIVATE
    -O2 -g -UNDEBUG -Wall -Wextra -Werror -ffunction-sections -fdata-sections)
  target_link_options(attention_query_group_${mode} PRIVATE -Wl,--gc-sections)
  if(mode STREQUAL "sanitized")
    target_compile_options(attention_query_group_${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(attention_query_group_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME attention_query_group_${mode} COMMAND attention_query_group_${mode})
  set_tests_properties(attention_query_group_${mode} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
