# SPDX-License-Identifier: MIT
# Build eligibility, not model performance admission. Runtime selection keeps
# the existing shared C17 ordinary-prefill, original-format and context gates.
function(lie_qwen_iq2_weight_global32_default output optimized architecture)
  # R593's composition-matched model gate does not support normal admission.
  # Keep the eligibility signature and isolated opt-in comparison below; the
  # native normal producer remains selected on every target and configuration.
  set(${output} OFF PARENT_SCOPE)
endfunction()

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
