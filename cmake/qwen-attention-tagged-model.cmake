# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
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
  if(NOT LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC)
    return()
  endif()
  lie_qwen_attention_tagged_model_check("${LIE_QWEN_Q2_OPTIMIZED}"
    "${LIE_HIP_ARCHITECTURE}" "${LIE_QWEN_F32_PREFILL_ATTENTION}")
  lie_qwen_attention_tagged_object_check()
  if(NOT ENGINE_ENABLE_HIP)
    message(FATAL_ERROR "Compact-tag attention requires HIP")
  endif()
  find_program(LIE_ATTN_OBJCOPY NAMES llvm-objcopy objcopy REQUIRED)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/lie-attention-tagged")
  file(MAKE_DIRECTORY "${directory}")
  set(qualified "${directory}/attention-qk-tagged-qualified.o")
  add_custom_command(OUTPUT "${qualified}" COMMAND "${LIE_ATTN_OBJCOPY}"
    --redefine-sym "_ZN3lie8qwen_hip9attention27WmmaQkTaggedAttentionKernelILj4ELj16ELb1ELb0ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj=lie_attn_qk_tagged_early_handle"
    --redefine-sym "_ZN3lie8qwen_hip9attention27WmmaQkTaggedAttentionKernelILj4ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj=lie_attn_qk_tagged_late_handle"
    "${LIE_QWEN_ATTENTION_QK_TAGGED_QUALIFIED_OBJECT}" "${qualified}"
    DEPENDS "${LIE_QWEN_ATTENTION_QK_TAGGED_QUALIFIED_OBJECT}" VERBATIM)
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
    LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=1)
endfunction()
