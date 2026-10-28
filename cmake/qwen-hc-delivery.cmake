# SPDX-License-Identifier: MIT
# Build eligibility only. The shared C17 owner retains phase/context/span gates.
function(lie_qwen_hc_moe_issue_fence_default output optimized architecture diagnostic register_diagnostic)
  set(enabled OFF)
  if(optimized AND architecture STREQUAL "gfx1151" AND
      NOT diagnostic AND NOT register_diagnostic)
    set(enabled ON)
  endif()
  set(${output} ${enabled} PARENT_SCOPE)
endfunction()
