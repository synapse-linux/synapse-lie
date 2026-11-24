# SPDX-License-Identifier: MIT
# Build eligibility only; C17 retains exact row/shape/address fallback policy.
function(lie_qwen_ssm_buffer_default output optimized architecture diagnostic attention_diagnostic)
  set(enabled OFF)
  if(optimized AND architecture STREQUAL "gfx1151" AND
      NOT diagnostic AND NOT attention_diagnostic)
    set(enabled ON)
  endif()
  set(${output} ${enabled} PARENT_SCOPE)
endfunction()

# Normal delivery only. Existing diagnostic comparisons keep their established
# parent; this internal default introduces no environment or user-facing switch.
function(lie_qwen_ssm_grid4_default output layout_enabled)
  set(enabled "${layout_enabled}")
  get_cmake_property(variables VARIABLES)
  foreach(name IN LISTS variables)
    if(name MATCHES "^LIE_.*_DIAGNOSTIC$")
      if(${name})
        set(enabled OFF)
      endif()
    endif()
  endforeach()
  set(${output} "${enabled}" PARENT_SCOPE)
endfunction()

# Generate one coordinate-only body and the exact qualified declaration inside
# the existing owner. HC may replace that owner later and inherits these flags
# and target includes; no second native projection TU is linked.
function(lie_qwen_ssm_grid4_bind_target target root enabled)
  if(NOT enabled)
    return()
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/lie-ssm-grid4")
  file(MAKE_DIRECTORY "${generated}")
  set(canonical "${root}/kernels/hip/qwen_flash/f16_projection_body.inc")
  set(probe "${root}/tools/qualification/ssm-grid4-fixed-probe.hip")
  set(composer "${root}/tools/qualification/ssm-grid4-fixed-compose.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${canonical}" "${probe}" "${composer}")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${composer}"
    "${canonical}" "${generated}/ssm-grid4-fixed-body.inc"
    RESULT_VARIABLE result ERROR_VARIABLE detail)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "SSM fixed-grid body composition failed: ${detail}")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${composer}"
    --kernel-declaration "${probe}" "${generated}/ssm-grid4-fixed-kernel.inc"
    RESULT_VARIABLE result ERROR_VARIABLE detail)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "SSM fixed-grid declaration composition failed: ${detail}")
  endif()
  target_include_directories(${target} PRIVATE "${generated}")
endfunction()

# The layout inherits the accepted buffer envelope; diagnostic comparisons are
# separate builds, never environment overrides in the normal product.
function(lie_qwen_ssm_layout_default output buffer_enabled layout_diagnostic)
  set(enabled OFF)
  if(buffer_enabled AND NOT layout_diagnostic)
    set(enabled ON)
  endif()
  set(${output} ${enabled} PARENT_SCOPE)
endfunction()
