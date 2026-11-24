# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
function(lie_qwen_output_complete_tile_object_check role)
  set(path "${LIE_QWEN_OUTPUT_COMPLETE_TILE_${role}_OBJECT}")
  if(role STREQUAL "NATIVE")
    set(expected a96d86160d8928cb31452f97c82ccb9cedc9aeea592dd9638785e6ae255cfdee)
  elseif(role STREQUAL "QUALIFIED")
    set(expected d776e43a5e4c57b6d88f669c5b8717c4f6e592fe509143fcb0e0092ceabcb07a)
  else()
    message(FATAL_ERROR "Unknown complete-tile object role")
  endif()
  if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}" OR IS_SYMLINK "${path}")
    message(FATAL_ERROR "Complete-tile comparison requires retained ${role} object")
  endif()
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Complete-tile retained ${role} object differs")
  endif()
endfunction()

function(lie_qwen_output_complete_tile_bind_target target root)
  if(NOT LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN)
    return()
  endif()
  if(NOT ENGINE_ENABLE_HIP OR NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Complete-tile comparison requires isolated optimized gfx1151")
  endif()
  get_cmake_property(variables VARIABLES)
  foreach(name IN LISTS variables)
    if(name MATCHES "^LIE_QWEN_.*DIAGNOSTIC$")
      if(${name})
        message(FATAL_ERROR "Complete-tile comparison conflicts with ${name}")
      endif()
    endif()
  endforeach()
  foreach(role IN ITEMS NATIVE QUALIFIED)
    lie_qwen_output_complete_tile_object_check(${role})
  endforeach()
  find_program(LIE_OUTPUT_OBJCOPY NAMES llvm-objcopy objcopy REQUIRED)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/lie-output-complete-tile")
  file(MAKE_DIRECTORY "${directory}")
  set(native "${directory}/f16_projection.hip.o")
  set(qualified "${directory}/output-complete-tile-qualified.o")
  add_custom_command(OUTPUT "${native}" COMMAND "${LIE_OUTPUT_OBJCOPY}"
    --redefine-sym lie_hip_qwen_dense_f16=lie_hip_qwen_dense_f16_retained
    "${LIE_QWEN_OUTPUT_COMPLETE_TILE_NATIVE_OBJECT}" "${native}"
    DEPENDS "${LIE_QWEN_OUTPUT_COMPLETE_TILE_NATIVE_OBJECT}" VERBATIM)
  # The saved qualifier includes unused native exports. Localize only those
  # host names; its complete numerical image and private entry stay exact.
  set(localize)
  foreach(name IN ITEMS dense_f16 dense_f16_output_variant f16_attention
      f16_attention_fixed_surface f16_hc_mix f16_ssm f16_ssm_schedule
      f16_ssm_variant hc_mix_parallel hc_q8_norm_view_mix ssm_operand_apply unquantized_f16)
    list(APPEND localize --localize-symbol "lie_hip_qwen_${name}")
  endforeach()
  add_custom_command(OUTPUT "${qualified}" COMMAND "${LIE_OUTPUT_OBJCOPY}" ${localize}
    "${LIE_QWEN_OUTPUT_COMPLETE_TILE_QUALIFIED_OBJECT}" "${qualified}"
    DEPENDS "${LIE_QWEN_OUTPUT_COMPLETE_TILE_QUALIFIED_OBJECT}" VERBATIM)
  # The runtime target is declared in a child directory. Give the imported
  # external objects an explicit producer dependency across that boundary.
  add_custom_target(lie_output_complete_tile_bound_objects DEPENDS "${native}" "${qualified}")
  add_dependencies(${target} lie_output_complete_tile_bound_objects)
  get_target_property(sources ${target} SOURCES)
  set(retained)
  set(removed 0)
  foreach(source IN LISTS sources)
    if(source MATCHES "/(f16_projection|attention_fixed_surface|hc-up-panel-view)\\.hip$")
      math(EXPR removed "${removed}+1")
    else()
      list(APPEND retained "${source}")
    endif()
  endforeach()
  if(NOT removed EQUAL 1)
    message(FATAL_ERROR "Complete-tile comparison requires exactly one retained F16 owner")
  endif()
  set_property(TARGET ${target} PROPERTY SOURCES "${retained}")
  set_source_files_properties("${native}" "${qualified}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  target_sources(${target} PRIVATE "${native}" "${qualified}"
    "${root}/src/models/qwen_output_complete_tile_submit.c"
    "${root}/kernels/hip/qwen_flash/output_complete_tile_residency.hip")
  set_source_files_properties("${root}/kernels/hip/qwen_flash/output_complete_tile_residency.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${root}/kernels/hip/qwen_flash/output_complete_tile_residency.hip"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
  set_property(SOURCE "${root}/src/models/qwen_output_complete_tile_submit.c"
    "${root}/kernels/hip/qwen_flash/output_complete_tile_residency.hip"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_DEFINITIONS
    LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN=1)
endfunction()
