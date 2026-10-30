# SPDX-License-Identifier: MIT
include("${LIE_ROOT}/cmake/qwen-iq2-weight-delivery.cmake")
set(cases "ON|gfx1151|ON" "OFF|gfx1151|OFF" "ON|gfx1150|OFF"
  "ON|gfx1100|OFF" "ON|gfx942|OFF" "ON|gfx1151,gfx1100|OFF")
foreach(row IN LISTS cases)
  string(REPLACE "|" ";" fields "${row}")
  list(GET fields 0 optimized)
  list(GET fields 1 architecture)
  list(GET fields 2 expected)
  lie_qwen_iq2_weight_global32_default(actual "${optimized}" "${architecture}")
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Wrong global32 normal target policy for ${row}: ${actual}")
  endif()
endforeach()
foreach(comparison IN ITEMS LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC
    LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC
    LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC
    LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC)
  set(${comparison} ON)
  lie_qwen_iq2_weight_global32_default(actual ON gfx1151)
  if(actual)
    message(FATAL_ERROR "Private ${comparison} acquired the normal address route")
  endif()
  set(${comparison} OFF)
endforeach()
lie_qwen_iq2_weight_global32_default(actual ON gfx1151)
if(NOT actual)
  message(FATAL_ERROR "Normal route was not restored after private comparison")
endif()
