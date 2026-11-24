# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_wave_model_contract LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  foreach(contract IN ITEMS model compatibility)
    if(contract STREQUAL "model")
      set(source ../test-attention-wave-model.c
        "${LIE_ROOT}/src/models/qwen_attention_wave_model.c"
        "${LIE_ROOT}/src/models/qwen_attention_wave_submit.c")
    else()
      set(source ../test-attention-query-group.c)
    endif()
    set(target attention_wave_${contract}_${mode})
    add_executable(${target} ${source} ../attention-query-group-plan.c
      "${LIE_ROOT}/src/models/qwen_attention_view.c"
      "${LIE_ROOT}/src/models/qwen_attention_model.c"
      "${LIE_ROOT}/src/models/qwen_attention.c" "${LIE_ROOT}/src/dispatch.c")
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
    target_compile_definitions(${target} PRIVATE LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC=1)
    target_compile_options(${target} PRIVATE -O2 -g -UNDEBUG -Wall -Wextra -Werror
      -ffunction-sections -fdata-sections)
    target_link_options(${target} PRIVATE -Wl,--gc-sections)
    if(mode STREQUAL "sanitized")
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES TIMEOUT 180
      LABELS "host;not-inference"
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
add_test(NAME attention_wave_source_recipe COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/executor.cpp"
  "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/executor.hpp"
  -P "${LIE_ROOT}/tests/qwen_attention_wave_model_recipe.cmake")
set_tests_properties(attention_wave_source_recipe PROPERTIES TIMEOUT 240
  LABELS "host;source-contract;not-inference")
