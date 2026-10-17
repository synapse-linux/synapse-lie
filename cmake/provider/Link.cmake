# SPDX-License-Identifier: MIT
# Declare archive dependencies once for every client. Raw path-only links hide
# engine-only C17 references from CMake and can place their archives too early.
function(lie_link_gufo_provider target provider_build)
  if(NOT TARGET lie_gufo_provider_core)
    foreach(role IN ITEMS model mmq core)
      add_library(lie_gufo_provider_${role} STATIC IMPORTED GLOBAL)
    endforeach()
    set_target_properties(lie_gufo_provider_model PROPERTIES IMPORTED_LOCATION "${provider_build}/src/models/qwen38_flash_next/libgufo_qwen38_flash_next.a")
    set_target_properties(lie_gufo_provider_mmq PROPERTIES IMPORTED_LOCATION "${provider_build}/src/models/qwen38_flash_next/libgufo_qwen38_flash_next_mmq.a")
    set_target_properties(lie_gufo_provider_core PROPERTIES IMPORTED_LOCATION "${provider_build}/libgufo_core.a")
    set_property(TARGET lie_gufo_provider_core PROPERTY INTERFACE_LINK_LIBRARIES lie_weight_upload lie_qwen_matrix lie_release_plan lie_gguf_reader lie_qwen_gguf_catalog lie_session_storage lie_qwen_session_control lie_qwen_mtp_batch)
  else()
    get_target_property(bound lie_gufo_provider_core IMPORTED_LOCATION)
    if(NOT bound STREQUAL "${provider_build}/libgufo_core.a")
      message(FATAL_ERROR "Provider archive binding mismatch")
    endif()
  endif()
  # Keep the existing three-archive rescan and numerical/linker flags; model
  # and core reference each other. Imported targets propagate C17 dependencies.
  target_link_libraries(${target} PUBLIC "-Wl,--start-group"
    lie_gufo_provider_model lie_gufo_provider_mmq lie_gufo_provider_core
    "-Wl,--end-group")
endfunction()
