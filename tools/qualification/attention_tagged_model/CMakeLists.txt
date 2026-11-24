# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_tagged_model_contract LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  foreach(contract IN ITEMS model automatic compatibility uniform_entry)
    if(contract STREQUAL "model" OR contract STREQUAL "automatic")
      set(source ../test-attention-tagged-model.c
                "${LIE_ROOT}/src/models/qwen_attention_tagged_submit.c")
    elseif(contract STREQUAL "uniform_entry")
      set(source "${LIE_ROOT}/tests/test_qwen_attention_uniform_keys_entry.cpp")
    else()
      set(source ../test-attention-query-group.c)
    endif()
    set(target attention_tagged_${contract}_${mode})
    add_executable(${target} ${source} ../attention-query-group-plan.c
      "${LIE_ROOT}/src/models/qwen_attention_view.c"
      "${LIE_ROOT}/src/models/qwen_attention_model.c"
      "${LIE_ROOT}/src/models/qwen_attention.c" "${LIE_ROOT}/src/dispatch.c")
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include"
      "${LIE_ROOT}/tools/qualification" "${LIE_ROOT}/kernels/hip")
    if(contract STREQUAL "automatic")
      target_compile_definitions(${target} PRIVATE
        LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=1
        LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=0)
    else()
      target_compile_definitions(${target} PRIVATE
        LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=0
        LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=1)
    endif()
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
  foreach(kind normal null_early null_late)
    set(target tagged_residency_${kind}_${mode})
    add_executable(${target} "${LIE_ROOT}/tests/test_qwen_attention_tagged_residency.cpp")
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
    target_compile_definitions(${target} PRIVATE LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=1)
    if(kind STREQUAL null_early)
      target_compile_definitions(${target} PRIVATE LIE_TEST_ATTN_TAGGED_NULL_EARLY=1)
    elseif(kind STREQUAL null_late)
      target_compile_definitions(${target} PRIVATE LIE_TEST_ATTN_TAGGED_NULL_LATE=1)
    endif()
    target_compile_options(${target} PRIVATE -O2 -g -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL sanitized)
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES TIMEOUT 120
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
add_test(NAME attention_tagged_source_recipe COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/executor.cpp"
  "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/executor.hpp"
  -P "${LIE_ROOT}/tests/qwen_attention_tagged_model_recipe.cmake")
set_tests_properties(attention_tagged_source_recipe PROPERTIES TIMEOUT 240
  LABELS "host;source-contract;not-inference")
add_test(NAME attention_tagged_automatic_policy COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}"
  -P "${LIE_ROOT}/tests/qwen_attention_tagged_default.cmake")
set_tests_properties(attention_tagged_automatic_policy PROPERTIES TIMEOUT 60
  LABELS "host;source-contract;not-inference")
