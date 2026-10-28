# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_iq2_feature_half_stage LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(iq2-half-stage-${mode} ../test-iq2-feature-half-stage.c)
  target_compile_options(iq2-half-stage-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL "sanitized")
    target_compile_options(iq2-half-stage-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(iq2-half-stage-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME iq2-half-stage-${mode} COMMAND iq2-half-stage-${mode})
  add_executable(iq2-half-stage-graph-${mode} ../test-iq2-feature-wave-output-graph.c
    "${CMAKE_CURRENT_LIST_DIR}/../../../src/models/qwen_routed.c")
  target_include_directories(iq2-half-stage-graph-${mode} PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../../include")
  target_compile_options(iq2-half-stage-graph-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL "sanitized")
    target_compile_options(iq2-half-stage-graph-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(iq2-half-stage-graph-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME iq2-half-stage-graph-${mode} COMMAND iq2-half-stage-graph-${mode})
endforeach()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
foreach(script IN ITEMS test-iq2-feature-wide-review.py test-iq2-feature-wave-output-review.py
    test-iq2-real-route-review.py test-iq2-feature-half-stage-review.py)
  add_test(NAME ${script} COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../${script}")
endforeach()
option(LIE_IQ2_HALF_STAGE_GPU_QUALIFIER "Build the isolated producer-stage qualifier" OFF)
if(LIE_IQ2_HALF_STAGE_GPU_QUALIFIER)
  include("${CMAKE_CURRENT_LIST_DIR}/../iq2-same-feature-qualifier.cmake")
  lie_iq2_add_same_feature_qualifier(lie-iq2-half-stage-qualify
    "${CMAKE_CURRENT_LIST_DIR}/../iq2-feature-half-stage-gpu.cpp"
    LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
endif()
