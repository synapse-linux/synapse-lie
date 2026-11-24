# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_ssm_binding LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(LIE_ROOT "/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration")
set(LIE_QWEN_Q2_OPTIMIZED OFF)
set(LIE_HIP_ARCHITECTURE "gfx1151")
set(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC OFF CACHE BOOL "")
set(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC OFF CACHE BOOL "")
set(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC OFF)
set(LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC OFF CACHE BOOL "")
set(LIE_OTHER_MODEL_DIAGNOSTIC OFF)
set(owner "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip")
set(hc "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip")
set_source_files_properties("${owner}" "${hc}" PROPERTIES LANGUAGE CXX)
add_library(gufo_qwen38_flash_next OBJECT "${owner}" "${hc}" "${CMAKE_CURRENT_SOURCE_DIR}/empty.cpp")
option(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC
  "Build the private qualified original-Q8 SSM address comparison" OFF)
option(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC
  "Build the private qualified SSM LDS layout comparison" OFF)
include("${LIE_ROOT}/cmake/qwen-ssm-delivery.cmake")
lie_qwen_ssm_buffer_default(LIE_QWEN_SSM_Q8_BUFFER_ENABLED
  "${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}"
  "${LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC}"
  "${LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC}")
lie_qwen_ssm_layout_default(LIE_QWEN_SSM_LDS_COLOUR_ENABLED
  "${LIE_QWEN_SSM_Q8_BUFFER_ENABLED}"
  "${LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC}")
lie_qwen_ssm_grid4_default(LIE_QWEN_SSM_GRID4_FIXED_ENABLED
  "${LIE_QWEN_SSM_LDS_COLOUR_ENABLED}")
lie_qwen_ssm_grid4_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}"
  "${LIE_QWEN_SSM_GRID4_FIXED_ENABLED}")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_SSM_Q8_BUFFER_ENABLED=$<BOOL:${LIE_QWEN_SSM_Q8_BUFFER_ENABLED}>"
  "LIE_QWEN_SSM_LDS_COLOUR_ENABLED=$<BOOL:${LIE_QWEN_SSM_LDS_COLOUR_ENABLED}>"
  "LIE_QWEN_SSM_GRID4_FIXED_ENABLED=$<BOOL:${LIE_QWEN_SSM_GRID4_FIXED_ENABLED}>")
if(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_SSM_Q8_BUFFER_ENABLED)
    message(FATAL_ERROR "SSM LDS layout comparison requires isolated optimized gfx1151 buffer delivery")
  endif()
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
      LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC)
    message(FATAL_ERROR "SSM Q8 address comparison requires isolated optimized gfx1151")
  endif()
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=1")
endif()

include("${LIE_ROOT}/cmake/qwen-hc-up-panel-delivery.cmake")
lie_qwen_hc_up_panel_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")
get_target_property(actual_sources gufo_qwen38_flash_next SOURCES)
foreach(source IN LISTS actual_sources)
  if(source MATCHES "[.]hip$")
    set_source_files_properties("${source}" PROPERTIES LANGUAGE CXX)
  endif()
endforeach()
