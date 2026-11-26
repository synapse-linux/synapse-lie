# SPDX-License-Identifier: MIT
include_guard(GLOBAL)

# Isolated kernel experiments keep their established parent dispatch.
# MXFP4 changes only the routed down projection of the Q4 model, so its
# comparison keeps the common Qwen defaults for both weight formats.
function(lie_qwen_isolated_build output include_screens)
  get_cmake_property(names VARIABLES)
  foreach(name IN LISTS names)
    if(name STREQUAL "LIE_QWEN_MXFP4_MMQ_DIAGNOSTIC")
      continue()
    endif()
    list(FIND ARGN "${name}" excluded)
    if(excluded EQUAL -1 AND
       (name MATCHES "^LIE_.*_DIAGNOSTIC$" OR
        (include_screens AND name MATCHES "^LIE_.*_MODEL_SCREEN$")))
      if(${name})
        set(${output} ON PARENT_SCOPE)
        return()
      endif()
    endif()
  endforeach()
  set(${output} OFF PARENT_SCOPE)
endfunction()
