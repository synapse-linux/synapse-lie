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
