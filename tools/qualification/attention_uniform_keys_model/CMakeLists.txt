# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(lie_attention_uniform_keys_model_contract LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/attention-uniform-keys-model-compose.py"
  "${CMAKE_CURRENT_BINARY_DIR}/generated" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Canonical C17 model owner composition failed")
endif()
include(CTest)
add_test(NAME uniform_model_composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-attention-uniform-keys-model-compose.py")
if(DEFINED LIE_UNIFORM_BOUND_OBJECT)
  if(NOT IS_ABSOLUTE "${LIE_UNIFORM_BOUND_OBJECT}" OR NOT EXISTS "${LIE_UNIFORM_BOUND_OBJECT}" OR
     NOT IS_ABSOLUTE "${LIE_TAGGED_OBJECT}" OR NOT EXISTS "${LIE_TAGGED_OBJECT}")
    message(FATAL_ERROR "Import the exact GPU-qualified uniform-key object")
  endif()
  enable_language(HIP)
  if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
    message(FATAL_ERROR "Qualified wave-uniform attention target requires gfx1151")
  endif()
  set_source_files_properties("${LIE_UNIFORM_BOUND_OBJECT}" "${LIE_TAGGED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
  set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-model-residency.hip" ../test-attention-tagged-linked-residency.cpp PROPERTIES LANGUAGE HIP COMPILE_OPTIONS --offload-host-only)
endif()
foreach(mode normal sanitized)
  set(target uniform_model_${mode})
  add_executable(${target} "${CMAKE_CURRENT_BINARY_DIR}/generated/test-attention-uniform-keys-model.c"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-model-submit.c" "${LIE_ROOT}/src/models/qwen_attention_model.c"
    "${LIE_ROOT}/src/models/qwen_attention_view.c" "${LIE_ROOT}/src/models/qwen_attention.c"
    "${LIE_ROOT}/src/dispatch.c")
  set(targets ${target})
  foreach(kind normal null_early null_late)
    set(bridge uniform_residency_${kind}_${mode})
    add_executable(${bridge} "${CMAKE_CURRENT_BINARY_DIR}/generated/test-attention-uniform-keys-residency.cpp")
    list(APPEND targets ${bridge})
    if(kind STREQUAL null_early)
      target_compile_definitions(${bridge} PRIVATE LIE_TEST_UNIFORM_NULL_EARLY=1)
    elseif(kind STREQUAL null_late)
      target_compile_definitions(${bridge} PRIVATE LIE_TEST_UNIFORM_NULL_LATE=1)
    endif()
    add_test(NAME ${bridge} COMMAND ${bridge})
  endforeach()
  if(DEFINED LIE_UNIFORM_BOUND_OBJECT)
    set(linked uniform_residency_linked_${mode})
    add_executable(${linked} ../test-attention-tagged-linked-residency.cpp
      "${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-model-residency.hip" "${LIE_UNIFORM_BOUND_OBJECT}" "${LIE_TAGGED_OBJECT}"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/attention-uniform-keys-plan.c" ../attention-query-group-plan.c
      "${LIE_ROOT}/src/models/qwen_attention_view.c" "${LIE_ROOT}/src/models/qwen_attention.c"
      "${LIE_ROOT}/src/dispatch.c")
    set_target_properties(${linked} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED TRUE HIP_EXTENSIONS OFF)
    target_compile_definitions(${linked} PRIVATE
      lie_hip_qwen_attention_tagged_resident=lie_hip_qwen_attention_uniform_keys_resident
      lie_attn_qk_tagged_early_handle=lie_attn_uniform_keys_early_handle
      lie_attn_qk_tagged_late_handle=lie_attn_uniform_keys_late_handle)
    target_link_options(${linked} PRIVATE -Wl,--wrap=hipFuncGetAttributes)
    list(APPEND targets ${linked})
    add_test(NAME ${linked} COMMAND ${linked})
  endif()
  foreach(name IN LISTS targets)
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification" "${LIE_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(${name} PRIVATE LIE_QWEN_ATTENTION_UNIFORM_KEYS_MODEL_SCREEN=1
      LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=1 LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=0)
    target_compile_options(${name} PRIVATE -O2 -g -UNDEBUG -Wall -Wextra -Werror -ffunction-sections -fdata-sections)
    target_link_options(${name} PRIVATE -Wl,--gc-sections)
    if(mode STREQUAL sanitized)
      target_compile_options(${name} PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP>:-Xarch_host;-fsanitize=address,undefined;-Xarch_host;-fno-omit-frame-pointer;-Xarch_host;-fno-pie>"
        "$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-pie>")
      target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
  endforeach()
  foreach(setting unset 0 1 invalid empty)
    if(setting STREQUAL unset)
      set(env --unset=LIE_DIAG_ATTENTION_UNIFORM_KEYS)
    elseif(setting STREQUAL empty)
      set(env LIE_DIAG_ATTENTION_UNIFORM_KEYS=)
    else()
      set(env "LIE_DIAG_ATTENTION_UNIFORM_KEYS=${setting}")
    endif()
    add_test(NAME ${target}_${setting} COMMAND "${CMAKE_COMMAND}" -E env ${env} "$<TARGET_FILE:${target}>")
  endforeach()
endforeach()
get_property(names DIRECTORY PROPERTY TESTS)
set_tests_properties(${names} PROPERTIES TIMEOUT 120
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1;ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
