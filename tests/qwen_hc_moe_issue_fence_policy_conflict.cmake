# SPDX-License-Identifier: MIT
if(NOT DEFINED REPOSITORY OR NOT DEFINED CXX)
  message(FATAL_ERROR "Repository and C++ compiler are required")
endif()
execute_process(COMMAND "${CXX}" -std=c++20 -fsyntax-only
  -I "${REPOSITORY}/include"
  -DLIE_QWEN_HC_REGISTER_EVEN_ENABLED=1
  -DLIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=1
  -DLIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC=1
  "${REPOSITORY}/tests/test_hc_moe_model_entry.cpp"
  RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(code EQUAL 0 OR NOT error MATCHES "normal and diagnostic policies are mutually exclusive")
  message(FATAL_ERROR "Conflicting policies were not specifically refused: ${code}\n${output}\n${error}")
endif()
