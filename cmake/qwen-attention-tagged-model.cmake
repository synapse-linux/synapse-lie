# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
# R780 qualifies uniform integer state in the existing sparse PP2048 envelope.
# R715/R720 retain its original compact-tag diagnostic control. Automatic
# delivery is distinct from an isolated comparison and has no runtime switch.
function(lie_qwen_attention_tagged_default output optimized architecture precise_attention)
  set(enabled OFF)
  if(optimized AND architecture STREQUAL "gfx1151" AND NOT precise_attention)
    set(enabled ON)
    get_cmake_property(names VARIABLES)
    foreach(name IN LISTS names)
      if(name MATCHES "^LIE_.*(_DIAGNOSTIC|_MODEL_SCREEN)$")
        if(${name})
          set(enabled OFF)
        endif()
      endif()
    endforeach()
  endif()
  set(${output} "${enabled}" PARENT_SCOPE)
endfunction()
function(lie_qwen_attention_tagged_model_check optimized architecture precise_attention)
  if(NOT LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC)
    return()
  endif()
  if(NOT optimized OR NOT architecture STREQUAL "gfx1151" OR precise_attention OR
      LIE_QWEN_SSM_GROUP8_MODEL_SCREEN OR LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN)
    message(FATAL_ERROR "Compact-tag attention requires isolated native-WMMA optimized gfx1151")
  endif()
  get_cmake_property(names VARIABLES)
  foreach(name IN LISTS names)
    if(name MATCHES "^LIE_QWEN_.*DIAGNOSTIC$" AND
        NOT name STREQUAL "LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC")
      if(${name})
        message(FATAL_ERROR "Compact-tag attention requires isolated native-WMMA optimized gfx1151: ${name}")
      endif()
    endif()
  endforeach()
endfunction()
function(lie_qwen_attention_tagged_object_check)
  set(path "${LIE_QWEN_ATTENTION_QK_TAGGED_QUALIFIED_OBJECT}")
  if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}" OR IS_SYMLINK "${path}")
    message(FATAL_ERROR "Compact-tag attention requires retained qualified object")
  endif()
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL "2e9f25e55f4389345be19c4151ba3e342e754022e96b9015bd7c9beeb3d32467")
    message(FATAL_ERROR "Compact-tag attention retained object differs")
  endif()
endfunction()
function(lie_qwen_attention_tagged_bind_target target root)
  lie_qwen_attention_tagged_default(enabled "${LIE_QWEN_Q2_OPTIMIZED}"
    "${LIE_HIP_ARCHITECTURE}" "${LIE_QWEN_F32_PREFILL_ATTENTION}")
  if(NOT enabled AND NOT LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC)
    return()
  endif()
  lie_qwen_attention_tagged_model_check("${LIE_QWEN_Q2_OPTIMIZED}"
    "${LIE_HIP_ARCHITECTURE}" "${LIE_QWEN_F32_PREFILL_ATTENTION}")
  if(NOT ENGINE_ENABLE_HIP)
    message(FATAL_ERROR "Compact-tag attention requires HIP")
  endif()
  find_program(LIE_ATTN_OBJCOPY NAMES llvm-objcopy objcopy REQUIRED)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/lie-attention-tagged")
  file(MAKE_DIRECTORY "${directory}")
  set(qualified "${directory}/attention-qk-tagged-qualified.o")
  if(enabled)
    # Materialize the exact R777/R780 body from its single canonical source.
    # Normal checkouts build it themselves; no external retained .o is used.
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(generated "${directory}/generated")
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B
      "${root}/tools/qualification/attention-uniform-keys-compose.py" "${generated}"
      RESULT_VARIABLE composed OUTPUT_VARIABLE composition_out ERROR_VARIABLE composition_err)
    if(NOT composed EQUAL 0)
      message(FATAL_ERROR "Qualified uniform-key source composition failed: ${composition_err}")
    endif()
    file(SHA256 "${generated}/attention-uniform-keys-body.hpp" body_sha256)
    if(NOT body_sha256 STREQUAL "4736a4662b862ae07f0aa087c286fe7427c684e64b11a27f3a220551ec05c62b")
      message(FATAL_ERROR "Normal uniform-key numerical body differs from R777/R780")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${root}/tools/qualification/attention-uniform-keys-compose.py"
      "${root}/kernels/hip/qwen_flash/attention_wmma.hpp"
      "${root}/tools/qualification/attention-chunk2048.h"
      "${root}/tools/qualification/attention-chunk2048-plan.c"
      "${root}/tools/qualification/attention-chunk2048-entry.inc"
      "${root}/tools/qualification/test-attention-chunk2048-entry.cpp")
    add_library(lie_attention_tagged_numeric OBJECT
      "${root}/kernels/hip/qwen_flash/attention_uniform_keys_normal.hip")
    set_target_properties(lie_attention_tagged_numeric PROPERTIES
      HIP_STANDARD 20 HIP_STANDARD_REQUIRED TRUE HIP_EXTENSIONS OFF
      HIP_ARCHITECTURES gfx1151)
    target_include_directories(lie_attention_tagged_numeric PRIVATE
      "${root}/include" "${root}/kernels/hip" "${root}/kernels/hip/qwen_flash"
      "${root}/tools/qualification" "${generated}")
    target_compile_options(lie_attention_tagged_numeric PRIVATE
      -O3 -g -ffast-math -fno-finite-math-only -include chrono -Wall -Wextra -Werror)
    set(numerical "$<TARGET_OBJECTS:lie_attention_tagged_numeric>")
    set(numerical_dependency lie_attention_tagged_numeric)
    set(kernel_stem WmmaTaggedUniformKeysKernel)
  else()
    lie_qwen_attention_tagged_object_check()
    set(numerical "${LIE_QWEN_ATTENTION_QK_TAGGED_QUALIFIED_OBJECT}")
    set(numerical_dependency "${numerical}")
    set(kernel_stem WmmaQkTaggedAttentionKernel)
  endif()
  string(LENGTH "${kernel_stem}" kernel_stem_length)
  add_custom_command(OUTPUT "${qualified}" COMMAND "${LIE_ATTN_OBJCOPY}"
    --redefine-sym "_ZN3lie8qwen_hip9attention${kernel_stem_length}${kernel_stem}ILj4ELj16ELb1ELb0ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj=lie_attn_qk_tagged_early_handle"
    --redefine-sym "_ZN3lie8qwen_hip9attention${kernel_stem_length}${kernel_stem}ILj4ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj=lie_attn_qk_tagged_late_handle"
    "${numerical}" "${qualified}"
    DEPENDS "${numerical}" ${numerical_dependency} VERBATIM)
  add_custom_target(lie_attention_tagged_bound_object DEPENDS "${qualified}")
  add_dependencies(${target} lie_attention_tagged_bound_object)
  set_source_files_properties("${qualified}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  target_sources(${target} PRIVATE "${qualified}"
    "${root}/src/models/qwen_attention_tagged_submit.c"
    "${root}/tools/qualification/attention-query-group-plan.c"
    "${root}/kernels/hip/qwen_flash/attention_tagged_residency.hip")
  set_source_files_properties("${root}/kernels/hip/qwen_flash/attention_tagged_residency.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${root}/kernels/hip/qwen_flash/attention_tagged_residency.hip"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
  set_property(SOURCE "${root}/src/models/qwen_attention_tagged_submit.c"
    "${root}/kernels/hip/qwen_flash/attention_tagged_residency.hip"
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=$<BOOL:${enabled}>"
    "LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=$<BOOL:${LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC}>")
endfunction()
