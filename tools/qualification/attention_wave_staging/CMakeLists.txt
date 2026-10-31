# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(lie_attention_wave_staging LANGUAGES C HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private wave-owned K staging is scoped to gfx1151")
endif()
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
add_library(attention_wave_staging OBJECT ../attention-wave-staging.hip)
target_include_directories(attention_wave_staging PRIVATE
  "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip")
target_compile_options(attention_wave_staging PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono -Wall -Wextra -Werror)
# Rebuild a native sibling solely for static semantic/ISA preservation checks.
# Actual GPU comparisons must link the retained parent object, not this sibling.
add_library(attention_native_rebuilt OBJECT "${LIE_ROOT}/kernels/hip/qwen_flash/attention.hip")
target_include_directories(attention_native_rebuilt PRIVATE
  "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip")
target_compile_definitions(attention_native_rebuilt PRIVATE LIE_LONG_CONTEXT_WMMA=1)
target_compile_options(attention_native_rebuilt PRIVATE
  -O3 -g -ffast-math -fno-finite-math-only -include chrono -Wall -Wextra -Werror)
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  add_executable(attention_staging_plan_${mode} ../test-attention-query-group.c
    ../attention-query-group-plan.c "${LIE_ROOT}/src/models/qwen_attention.c" "${LIE_ROOT}/src/models/qwen_attention_view.c"
    "${LIE_ROOT}/src/dispatch.c")
  target_include_directories(attention_staging_plan_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(attention_staging_plan_${mode} PRIVATE
    -O2 -g -UNDEBUG -Wall -Wextra -Werror -ffunction-sections -fdata-sections)
  target_link_options(attention_staging_plan_${mode} PRIVATE -Wl,--gc-sections)
  if(mode STREQUAL "sanitized")
    target_compile_options(attention_staging_plan_${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(attention_staging_plan_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME attention_staging_plan_${mode} COMMAND attention_staging_plan_${mode})
  set_tests_properties(attention_staging_plan_${mode} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
