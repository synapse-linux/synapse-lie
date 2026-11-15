# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_original_frontier_data_checks LANGUAGES NONE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
include(CTest)
add_test(NAME original-frontier-data-only-refusals COMMAND "${Python3_EXECUTABLE}" -B
  "${REPO}/tests/test_original_frontier_review.py")
set_tests_properties(original-frontier-data-only-refusals PROPERTIES TIMEOUT 90
  LABELS "host;synthetic;not-inference")
