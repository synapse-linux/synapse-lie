# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Compact Q8 SSM qualification requires gfx1151")
endif()
project(lie_ssm_compact_q8 LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(NOT DEFINED LIE_SSM_OBJECT OR NOT IS_ABSOLUTE "${LIE_SSM_OBJECT}" OR
   NOT EXISTS "${LIE_SSM_OBJECT}")
  message(FATAL_ERROR "The audited native plus compact Q8 object is required")
endif()
foreach(role IN ITEMS NATIVE CANDIDATE BOUNDARY)
  if(NOT LIE_SSM_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "Exact audited ${role} function symbol is required")
  endif()
endforeach()
configure_file(symbols.h.in ssm-compact-q8-symbols.h @ONLY)
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-ssm-compact-q8-qualify ../ssm-wave16-gpu.cpp
  "${LIE_SSM_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../ssm-wave16-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_compile_definitions(lie-ssm-compact-q8-qualify PRIVATE
  LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC=1)
target_include_directories(lie-ssm-compact-q8-qualify PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(lie-ssm-compact-q8-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-ssm-compact-q8-qualify PRIVATE -no-pie)
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME ssm_review_dispatch COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-reviewer-dispatch.py")
  add_test(NAME ssm_stage_reader_regression COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-stages.py")
  foreach(mode IN ITEMS normal sanitized)
    add_executable(ssm_compact_graph_${mode} ../test-ssm-compact-q8-graph.c
      "${LIE_ROOT}/src/models/qwen_f16_projection.c")
    target_include_directories(ssm_compact_graph_${mode} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(ssm_compact_graph_${mode} PRIVATE
      -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL "sanitized")
      target_compile_options(ssm_compact_graph_${mode} PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(ssm_compact_graph_${mode} PRIVATE
        -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ssm_compact_graph_${mode} COMMAND ssm_compact_graph_${mode})
  endforeach()
endif()
