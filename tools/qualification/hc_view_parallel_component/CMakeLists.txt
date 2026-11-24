# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC view publication qualification requires gfx1151")
endif()
project(lie_hc_view_parallel_component LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
foreach(role IN ITEMS PRODUCER DOWN NATIVE CANDIDATE)
  if(NOT LIE_HVP_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "The audited ${role} symbol is required")
  endif()
endforeach()
configure_file(symbols.h.in hc-view-parallel-symbols.h @ONLY)
set(objects "${LIE_HVP_MIX_OBJECT}")
foreach(name IN ITEMS hc hc_down_f16 activations q8_stage)
  list(APPEND objects "${LIE_HVP_SELECTED_OBJECT_DIR}/selected-${name}.hip.o")
endforeach()
foreach(object IN LISTS objects)
  if(NOT IS_ABSOLUTE "${object}" OR NOT EXISTS "${object}")
    message(FATAL_ERROR "The exact audited numerical object is required: ${object}")
  endif()
endforeach()
set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE)
set(owners "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c" "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c" "${LIE_ROOT}/src/models/qwen_q8_planar.c")
add_executable(lie-hc-view-parallel-qualify ../hc-q8-norm-view-gpu.cpp
  ../hc-view-parallel-chain.cpp ${objects} ${owners})
set_source_files_properties(../hc-q8-norm-view-gpu.cpp ../hc-view-parallel-chain.cpp
  PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_compile_definitions(lie-hc-view-parallel-qualify PRIVATE
  LIE_HC_VIEW_PARALLEL_QUALIFICATION=1 LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC=1
  LIE_QWEN_HC_DOWN_CHAIN_ENABLED=1)
target_include_directories(lie-hc-view-parallel-qualify PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(lie-hc-view-parallel-qualify PRIVATE ZLIB::ZLIB)
find_library(LIE_HSA_LIBRARY NAMES hsa-runtime64 HINTS /opt/rocm/lib REQUIRED)
find_path(LIE_HSA_INCLUDE_DIR NAMES hsa/hsa_ven_amd_loader.h HINTS /opt/rocm/include REQUIRED)
target_include_directories(lie-hc-view-parallel-qualify SYSTEM PRIVATE "${LIE_HSA_INCLUDE_DIR}")
target_link_libraries(lie-hc-view-parallel-qualify PRIVATE "${LIE_HSA_LIBRARY}")
target_link_options(lie-hc-view-parallel-qualify PRIVATE -no-pie)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME hc_view_parallel_reader COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-view-parallel-review.py")
add_test(NAME hc_view_parallel_legacy_reader COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-q8-register-even-review.py")
