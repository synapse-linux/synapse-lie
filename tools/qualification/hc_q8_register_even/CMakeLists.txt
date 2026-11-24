# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC register delivery qualification requires gfx1151")
endif()
project(lie_hc_q8_register_even LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
foreach(role IN ITEMS NATIVE CANDIDATE DOWN MIX)
  if(NOT LIE_HQRE_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "The audited ${role} symbol is required")
  endif()
endforeach()
configure_file(symbols.h.in hc-q8-register-even-symbols.h @ONLY)
set(objects "${LIE_HQRE_PRODUCER_OBJECT}")
foreach(name IN ITEMS f16_projection hc_down_f16 activations q8_stage)
  list(APPEND objects "${LIE_HQRE_SELECTED_OBJECT_DIR}/selected-${name}.hip.o")
endforeach()
foreach(object IN LISTS objects)
  if(NOT IS_ABSOLUTE "${object}" OR NOT EXISTS "${object}")
    message(FATAL_ERROR "The exact audited numerical object is required: ${object}")
  endif()
endforeach()
set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE)
set(owners "${LIE_ROOT}/src/models/qwen_hc.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
add_executable(lie-hc-q8-register-even-qualify ../hc-q8-norm-view-gpu.cpp
  ../hc-q8-register-even-chain.cpp ${objects} ${owners})
set_source_files_properties(../hc-q8-norm-view-gpu.cpp ../hc-q8-register-even-chain.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_compile_definitions(lie-hc-q8-register-even-qualify PRIVATE
  LIE_HC_Q8_REGISTER_EVEN_QUALIFICATION=1 LIE_QWEN_HC_DOWN_CHAIN_ENABLED=1)
target_include_directories(lie-hc-q8-register-even-qualify PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(lie-hc-q8-register-even-qualify PRIVATE ZLIB::ZLIB)
find_library(LIE_HSA_LIBRARY NAMES hsa-runtime64 HINTS /opt/rocm/lib REQUIRED)
target_link_libraries(lie-hc-q8-register-even-qualify PRIVATE "${LIE_HSA_LIBRARY}")
target_link_options(lie-hc-q8-register-even-qualify PRIVATE -no-pie)
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  foreach(mode IN ITEMS normal sanitized)
    add_executable(hc_q8_graph_${mode} ../test-hc-q8-register-even-graph.c ${owners})
    target_include_directories(hc_q8_graph_${mode} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(hc_q8_graph_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL "sanitized")
      target_compile_options(hc_q8_graph_${mode} PRIVATE -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(hc_q8_graph_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME hc_q8_graph_${mode} COMMAND hc_q8_graph_${mode})
  endforeach()
  add_test(NAME hc_q8_view_reader_legacy COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-hc-q8-norm-view-review.py")
  add_test(NAME hc_q8_register_even_reader COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../test-hc-q8-register-even-review.py")
endif()
