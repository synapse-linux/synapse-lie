# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Q8 parallel-pair qualification requires gfx1151")
endif()
project(lie_q8_k_parallel_pairs_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT IS_ABSOLUTE "${LIE_VECTOR_OBJECT}" OR NOT EXISTS "${LIE_VECTOR_OBJECT}")
  message(FATAL_ERROR "The audited complete native/private vector object is required")
endif()
if(NOT LIE_Q8_K_PARALLEL_PAIR_SYMBOL MATCHES "mul_mat_vec_q8_k_parallel_pairs")
  message(FATAL_ERROR "The ISA-audited candidate symbol is required")
endif()
set_source_files_properties("${LIE_VECTOR_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
find_package(ZLIB REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
add_executable(lie-q8-k-parallel-pairs-qualify ../q8-k-row-pairs-gpu.cpp
  ../capture-loaded-main.cpp "${LIE_VECTOR_OBJECT}" "${LIE_ROOT}/src/models/qwen_vector.c")
set_source_files_properties(../q8-k-row-pairs-gpu.cpp ../capture-loaded-main.cpp
  PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-q8-k-parallel-pairs-qualify PRIVATE "${LIE_ROOT}/include")
target_compile_definitions(lie-q8-k-parallel-pairs-qualify PRIVATE
  LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1 LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION=1
  LIE_Q8_K_PARALLEL_PAIR_SYMBOL="${LIE_Q8_K_PARALLEL_PAIR_SYMBOL}")
target_link_libraries(lie-q8-k-parallel-pairs-qualify PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-q8-k-parallel-pairs-qualify PRIVATE -no-pie -Wl,--wrap=main)
enable_testing()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME original-pair-reviewer COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-k-row-pairs-review.py")
add_test(NAME parallel-pair-reviewer COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-k-parallel-pairs-review.py")
