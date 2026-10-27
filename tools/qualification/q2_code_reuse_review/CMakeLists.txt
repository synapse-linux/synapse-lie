# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q2_code_reuse_reader LANGUAGES NONE)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME q2_code_reuse_complete_reader_controls
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/../test-q2-code-reuse-review.py")
