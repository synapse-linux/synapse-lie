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

# The layout inherits the accepted buffer envelope; diagnostic comparisons are
# separate builds, never environment overrides in the normal product.
function(lie_qwen_ssm_layout_default output buffer_enabled layout_diagnostic)
  set(enabled OFF)
  if(buffer_enabled AND NOT layout_diagnostic)
    set(enabled ON)
  endif()
  set(${output} ${enabled} PARENT_SCOPE)
endfunction()
