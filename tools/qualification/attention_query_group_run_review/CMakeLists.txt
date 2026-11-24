# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_query_group_run_review LANGUAGES NONE)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME attention_query_group_run_envelope COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-attention-query-group-run-review.py")
