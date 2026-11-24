# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
function(lie_qwen_ssm_group8_object_check role)
  set(path "${LIE_QWEN_SSM_GROUP8_${role}_OBJECT}")
  if(role STREQUAL "NATIVE")
    set(expected a96d86160d8928cb31452f97c82ccb9cedc9aeea592dd9638785e6ae255cfdee)
  elseif(role STREQUAL "QUALIFIED")
    set(expected 56feb5c42c265a133ffedab43dfe789edb5e047efdcd6ea1918c13a13951da64)
  else()
    message(FATAL_ERROR "Unknown SSM group8 object role")
  endif()
  if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}" OR IS_SYMLINK "${path}")
    message(FATAL_ERROR "SSM group8 comparison requires retained ${role} object")
  endif()
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "SSM group8 retained ${role} object differs")
  endif()
endfunction()

function(lie_qwen_ssm_group8_bind_target target root)
  if(NOT LIE_QWEN_SSM_GROUP8_MODEL_SCREEN)
    return()
  endif()
  if(NOT ENGINE_ENABLE_HIP OR NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "SSM group8 comparison requires isolated optimized gfx1151")
  endif()
  get_cmake_property(variables VARIABLES)
  foreach(name IN LISTS variables)
    if(name MATCHES "^LIE_QWEN_.*DIAGNOSTIC$")
      if(${name})
        message(FATAL_ERROR "SSM group8 comparison conflicts with ${name}")
      endif()
    endif()
  endforeach()
  if(LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN)
    message(FATAL_ERROR "SSM group8 comparison conflicts with output complete-tile screen")
  endif()
  foreach(role IN ITEMS NATIVE QUALIFIED)
    lie_qwen_ssm_group8_object_check(${role})
  endforeach()
  find_program(LIE_OUTPUT_OBJCOPY NAMES llvm-objcopy objcopy REQUIRED)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/lie-ssm-group8")
  file(MAKE_DIRECTORY "${directory}")
  set(native "${directory}/f16_projection.hip.o")
  set(qualified "${directory}/ssm-group8-qualified.o")
  add_custom_command(OUTPUT "${native}" COMMAND "${LIE_OUTPUT_OBJCOPY}"
    --redefine-sym lie_hip_qwen_f16_ssm_variant=lie_hip_qwen_f16_ssm_variant_retained
    "${LIE_QWEN_SSM_GROUP8_NATIVE_OBJECT}" "${native}"
    DEPENDS "${LIE_QWEN_SSM_GROUP8_NATIVE_OBJECT}" VERBATIM)
  # The saved qualifier includes unused native exports. Localize only those
  # host names; its complete numerical image and private entry stay exact.
  set(localize)
  foreach(name IN ITEMS dense_f16 dense_f16_output_variant f16_attention
      f16_attention_fixed_surface f16_hc_mix f16_ssm f16_ssm_schedule
      f16_ssm_variant hc_mix_parallel hc_q8_norm_view_mix ssm_operand_apply unquantized_f16)
    list(APPEND localize --localize-symbol "lie_hip_qwen_${name}")
  endforeach()
  # Expose the exact saved immutable HIP handle object, not another stub.
  # Two explicit objcopy steps keep globalization/rename ordering unambiguous.
  set(handle "_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_122DenseF16SsmGrid8KernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT8_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE")
  set(host_handle "${directory}/qualified-host-handle.o")
  add_custom_command(OUTPUT "${qualified}" BYPRODUCTS "${host_handle}"
    COMMAND "${LIE_OUTPUT_OBJCOPY}" --globalize-symbol "${handle}"
      "${LIE_QWEN_SSM_GROUP8_QUALIFIED_OBJECT}" "${host_handle}"
    COMMAND "${LIE_OUTPUT_OBJCOPY}" ${localize}
      --redefine-sym "${handle}=lie_ssm_group8_host_handle" "${host_handle}" "${qualified}"
    DEPENDS "${LIE_QWEN_SSM_GROUP8_QUALIFIED_OBJECT}" VERBATIM)
  # The runtime target is declared in a child directory. Give the imported
  # external objects an explicit producer dependency across that boundary.
  add_custom_target(lie_ssm_group8_bound_objects DEPENDS "${native}" "${qualified}")
  add_dependencies(${target} lie_ssm_group8_bound_objects)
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
    message(FATAL_ERROR "SSM group8 comparison requires exactly one retained F16 owner")
  endif()
  set_property(TARGET ${target} PROPERTY SOURCES "${retained}")
  set_source_files_properties("${native}" "${qualified}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  target_sources(${target} PRIVATE "${native}" "${qualified}"
    "${root}/src/models/qwen_ssm_group8_submit.c"
    "${root}/kernels/hip/qwen_flash/ssm_group8_residency.hip")
  set_source_files_properties("${root}/kernels/hip/qwen_flash/ssm_group8_residency.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${root}/kernels/hip/qwen_flash/ssm_group8_residency.hip"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
  set_property(SOURCE "${root}/src/models/qwen_ssm_group8_submit.c"
    "${root}/kernels/hip/qwen_flash/ssm_group8_residency.hip"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_DEFINITIONS
    LIE_QWEN_SSM_GROUP8_MODEL_SCREEN=1)
endfunction()
