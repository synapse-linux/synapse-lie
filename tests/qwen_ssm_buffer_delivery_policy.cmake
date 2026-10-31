# SPDX-License-Identifier: MIT
include("${LIE_ROOT}/cmake/qwen-ssm-delivery.cmake")
# Explicit qualified/unqualified build contracts, independent of GPU legality.
set(cases
  "ON|gfx1151|OFF|OFF|ON"
  "OFF|gfx1151|OFF|OFF|OFF"
  "ON|gfx1150|OFF|OFF|OFF"
  "ON|gfx1100|OFF|OFF|OFF"
  "ON|gfx942|OFF|OFF|OFF"
  "ON|gfx1151,gfx1100|OFF|OFF|OFF"
  "ON|gfx1151|ON|OFF|OFF"
  "ON|gfx1151|OFF|ON|OFF"
  "ON|gfx1151|ON|ON|OFF"
  "OFF|gfx1151|ON|OFF|OFF"
  "ON|gfx1100|ON|OFF|OFF")
foreach(row IN LISTS cases)
  string(REPLACE "|" ";" fields "${row}")
  list(GET fields 0 optimized)
  list(GET fields 1 arch)
  list(GET fields 2 diagnostic)
  list(GET fields 3 attention)
  list(GET fields 4 expected)
  lie_qwen_ssm_buffer_default(actual "${optimized}" "${arch}" "${diagnostic}" "${attention}")
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Unqualified SSM buffer default for ${row}: ${actual}")
  endif()
  foreach(layout_diagnostic IN ITEMS OFF ON)
    lie_qwen_ssm_layout_default(layout "${actual}" "${layout_diagnostic}")
    set(layout_expected "${expected}")
    if(layout_diagnostic)
      set(layout_expected OFF)
    endif()
    if(NOT layout STREQUAL layout_expected)
      message(FATAL_ERROR "Unqualified SSM layout default for ${row}/${layout_diagnostic}: ${layout}")
    endif()
    foreach(other_diagnostic IN ITEMS OFF ON)
      set(LIE_UNRELATED_MODEL_DIAGNOSTIC "${other_diagnostic}")
      lie_qwen_ssm_grid4_default(grid4 "${layout}")
      set(grid4_expected "${layout_expected}")
      if(other_diagnostic)
        set(grid4_expected OFF)
      endif()
      if(NOT grid4 STREQUAL grid4_expected)
        message(FATAL_ERROR "Unqualified SSM fixed grid for ${row}/${layout_diagnostic}/${other_diagnostic}: ${grid4}")
      endif()
    endforeach()
    unset(LIE_UNRELATED_MODEL_DIAGNOSTIC)
  endforeach()
endforeach()
