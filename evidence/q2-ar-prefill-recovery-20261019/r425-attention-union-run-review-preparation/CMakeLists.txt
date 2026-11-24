# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(lie_attention_union_review_method LANGUAGES NONE)
enable_testing()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
if(NOT IS_ABSOLUTE "${LIE_SOURCE_ROOT}")
  message(FATAL_ERROR "LIE_SOURCE_ROOT must name the retained source worktree")
endif()
add_test(NAME attention_union_archive_review_method
  COMMAND "${Python3_EXECUTABLE}" -B "${LIE_SOURCE_ROOT}/tools/qualification/test-attention-mask-union-review.py")
add_test(NAME attention_union_full_run_review_method
  COMMAND "${Python3_EXECUTABLE}" -B "${LIE_SOURCE_ROOT}/tools/qualification/test-attention-mask-union-run-review.py")
set_tests_properties(attention_union_archive_review_method attention_union_full_run_review_method
  PROPERTIES TIMEOUT 240 LABELS "CPU-only;qualification-method"
  ENVIRONMENT "ROCR_VISIBLE_DEVICES=-1;HIP_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1")
