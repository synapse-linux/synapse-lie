# SPDX-License-Identifier: MIT
if(NOT DEFINED LIE_ROOT)
  message(FATAL_ERROR "LIE_ROOT is required")
endif()
include("${LIE_ROOT}/cmake/qwen-matrix.cmake")
foreach(binding IN ITEMS
    "LIE_QWEN_DENSE_POLICY_SOURCES|src/gpu_weight_mirror_owner.c"
    "LIE_QWEN_MATRIX_CONTRACT_FILES|include/lie/gpu_weight_mirror_owner.h"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|src/gpu_weight_mirror_owner.c"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|include/lie/gpu_weight_mirror_owner.h"
    "LIE_QWEN_DENSE_POLICY_SOURCES|src/gpu_weight_mirror_budget.c"
    "LIE_QWEN_MATRIX_CONTRACT_FILES|include/lie/gpu_weight_mirror_budget.h"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|src/gpu_weight_mirror_budget.c"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|include/lie/gpu_weight_mirror_budget.h"
    "LIE_QWEN_DENSE_POLICY_SOURCES|src/models/qwen_hc_up_panel_model.c"
    "LIE_QWEN_MATRIX_CONTRACT_FILES|include/lie/qwen_hc_up_panel_model.h"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|src/models/qwen_hc_up_panel_model.c"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|include/lie/qwen_hc_up_panel_model.h"
    "LIE_QWEN_DENSE_POLICY_SOURCES|src/models/qwen_q2_panel_owner.c"
    "LIE_QWEN_MATRIX_CONTRACT_FILES|include/lie/qwen_q2_panel_owner.h"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|src/models/qwen_q2_panel_owner.c"
    "LIE_QWEN_DISPATCH_RECEIPT_FILES|include/lie/qwen_q2_panel_owner.h")
  string(REPLACE "|" ";" pair "${binding}")
  list(GET pair 0 variable)
  list(GET pair 1 expected)
  set(count 0)
  foreach(actual IN LISTS ${variable})
    if(actual STREQUAL expected)
      math(EXPR count "${count}+1")
    endif()
  endforeach()
  if(NOT count EQUAL 1)
    message(FATAL_ERROR "Shared Q2 panel owner source/contract identity is missing or duplicated: ${binding}")
  endif()
endforeach()
foreach(source IN LISTS LIE_QWEN_NUMERICAL_SOURCES)
  if(source MATCHES "q2.*panel")
    message(FATAL_ERROR "Unqualified Q2 panel numerical instance became a normal default")
  endif()
endforeach()
message(STATUS "Shared C17 Q2 panel owner is bound once; numerical default remains unchanged")
