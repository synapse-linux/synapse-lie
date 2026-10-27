# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_tile_work LANGUAGES NONE)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME attention_tile_visibility_source_oracle COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-attention-tile-work.py")
