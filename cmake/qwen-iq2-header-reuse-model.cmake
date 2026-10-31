# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
function(lie_qwen_iq2_header_reuse_model_check optimized architecture)
  if(NOT LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC)
    return()
  endif()
  if(NOT optimized OR NOT architecture STREQUAL "gfx1151")
    message(FATAL_ERROR "IQ2 header-reuse comparison requires isolated optimized gfx1151")
  endif()
  get_cmake_property(names VARIABLES)
  foreach(name IN LISTS names)
    if(name MATCHES "^LIE_QWEN_.*DIAGNOSTIC$" AND
        NOT name STREQUAL "LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC")
      if(${name})
        message(FATAL_ERROR "IQ2 header-reuse comparison requires isolated optimized gfx1151: ${name}")
      endif()
    endif()
  endforeach()
endfunction()
function(lie_qwen_iq2_header_reuse_model_object_check)
  if(NOT IS_ABSOLUTE "${LIE_QWEN_IQ2_HEADER_REUSE_QUALIFIED_OBJECT}" OR
      NOT EXISTS "${LIE_QWEN_IQ2_HEADER_REUSE_QUALIFIED_OBJECT}" OR
      IS_SYMLINK "${LIE_QWEN_IQ2_HEADER_REUSE_QUALIFIED_OBJECT}")
    message(FATAL_ERROR "IQ2 header-reuse comparison requires the retained qualified numerical object")
  endif()
  # This instance was actually compiled in R671 and GPU-qualified in R673.
  # An arbitrary caller-supplied digest does not qualify a different object.
  set(qualified_sha256 dabb61ce0b56622c54e48ab2e33f9b759d3a8862fc849e80026145d0ebc2f115)
  file(SHA256 "${LIE_QWEN_IQ2_HEADER_REUSE_QUALIFIED_OBJECT}" actual)
  if(NOT actual STREQUAL qualified_sha256)
    message(FATAL_ERROR "IQ2 header-reuse qualified numerical object differs")
  endif()
endfunction()
