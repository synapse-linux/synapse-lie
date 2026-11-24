# SPDX-License-Identifier: MIT
include_guard(GLOBAL)

# Build eligibility is distinct from the C17 tensor, memory and phase gate.
function(lie_qwen_hc_up_panel_default output optimized architecture diagnostic other_diagnostic)
  set(enabled OFF)
  if(optimized AND architecture STREQUAL "gfx1151" AND
      NOT diagnostic AND NOT other_diagnostic)
    set(enabled ON)
  endif()
  set(${output} "${enabled}" PARENT_SCOPE)
endfunction()

# Called after the existing numerical source properties have been assigned.
# Each wrapper includes its entire native TU; replacing it avoids duplicate
# native exports and preserves all preceding numerical definitions/options.
function(lie_qwen_hc_up_panel_bind_target target root)
  option(LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
    "Build the internal matched HC panel model comparison" OFF)
  set(other_diagnostic OFF)
  get_cmake_property(variables VARIABLES)
  foreach(name IN LISTS variables)
    if(name MATCHES "^LIE_.*_DIAGNOSTIC$" AND
        NOT name STREQUAL "LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC")
      if(${name})
        set(other_diagnostic ON)
      endif()
    endif()
  endforeach()
  if(LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC AND
      (NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR other_diagnostic))
    message(FATAL_ERROR "HC panel comparison requires isolated optimized gfx1151")
  endif()
  lie_qwen_hc_up_panel_default(enabled "${LIE_QWEN_Q2_OPTIMIZED}"
    "${LIE_HIP_ARCHITECTURE}" "${LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC}" "${other_diagnostic}")
  target_compile_definitions(${target} PUBLIC
    "LIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT=$<BOOL:${enabled}>"
    "LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=$<BOOL:${LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC}>")
  if(NOT enabled AND NOT LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC)
    return()
  endif()
  set(native_sources
    "${root}/kernels/hip/qwen_flash/hc.hip"
    "${root}/kernels/hip/qwen_flash/attention_fixed_surface.hip")
  set(panel_sources
    "${root}/tools/qualification/hc-up-panel-deferred.hip"
    "${root}/tools/qualification/hc-up-panel-view.hip")
  get_target_property(original_sources ${target} SOURCES)
  set(sources "${original_sources}")
  foreach(index RANGE 0 1)
    list(GET native_sources ${index} native)
    list(GET panel_sources ${index} panel)
    set(matches 0)
    set(replaced)
    foreach(source IN LISTS sources)
      if(source STREQUAL native)
        math(EXPR matches "${matches}+1")
        list(APPEND replaced "${panel}")
      else()
        list(APPEND replaced "${source}")
      endif()
    endforeach()
    if(NOT matches EQUAL 1)
      message(FATAL_ERROR "HC panel requires one owning native source: ${native}")
    endif()
    set(sources "${replaced}")
    foreach(property IN ITEMS COMPILE_DEFINITIONS COMPILE_OPTIONS INCLUDE_DIRECTORIES)
      get_source_file_property(value "${native}" TARGET_DIRECTORY ${target} ${property})
      if(value AND NOT value STREQUAL "NOTFOUND")
        set_property(SOURCE "${panel}" TARGET_DIRECTORY ${target}
          APPEND PROPERTY ${property} "${value}")
      endif()
    endforeach()
  endforeach()
  set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
  target_sources(${target} PRIVATE
    "${root}/tools/qualification/hc-up-panel-pack.hip"
    "${root}/tools/qualification/hc-up-panel-entry.c")
  set_source_files_properties(${panel_sources}
    "${root}/tools/qualification/hc-up-panel-pack.hip"
    TARGET_DIRECTORY ${target} PROPERTIES LANGUAGE HIP)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/lie-hc-up-panel")
  file(MAKE_DIRECTORY "${generated}")
  foreach(kind IN ITEMS deferred view)
    if(kind STREQUAL "deferred")
      set(body hc_mix_deferred_body.inc)
    else()
      set(body f16_projection_body.inc)
    endif()
    set(canonical "${root}/kernels/hip/qwen_flash/${body}")
    set(composer "${root}/tools/qualification/hc-up-panel-compose.py")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${canonical}" "${composer}")
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${composer}" "${kind}"
      "${canonical}" "${generated}/hc-up-panel-${kind}-body.inc"
      RESULT_VARIABLE result ERROR_VARIABLE detail)
    if(NOT result EQUAL 0)
      message(FATAL_ERROR "HC panel source composition failed: ${detail}")
    endif()
  endforeach()
  target_include_directories(${target} PRIVATE "${root}/tools"
    "${root}/tools/qualification" "${root}/kernels/hip/qwen_flash" "${generated}")
endfunction()
