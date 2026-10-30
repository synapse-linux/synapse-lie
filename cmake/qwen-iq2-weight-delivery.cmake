# SPDX-License-Identifier: MIT
# Build eligibility, not model performance admission. Runtime selection keeps
# the existing shared C17 ordinary-prefill, original-format and context gates.
function(lie_qwen_iq2_weight_global32_check optimized architecture)
  if(NOT LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC)
    return()
  endif()
  if(NOT optimized OR NOT architecture STREQUAL "gfx1151")
    message(FATAL_ERROR "IQ2 global32 comparison requires normal optimized gfx1151")
  endif()
  foreach(conflict IN ITEMS LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC
      LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
      LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC
      LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC)
    if(${conflict})
      message(FATAL_ERROR "IQ2 global32 comparison cannot combine ${conflict}")
    endif()
  endforeach()
endfunction()
