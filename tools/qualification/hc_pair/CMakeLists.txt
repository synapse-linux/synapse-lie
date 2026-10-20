# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC short verifier qualification requires explicit gfx1151")
endif()
project(lie_hc_pair_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(numerical "${LIE_ROOT}/kernels/hip/qwen_flash/hc_pair.hip"
              "${LIE_ROOT}/kernels/hip/qwen_flash/small.hip")
# A qualification of an already-built product must execute its actual modules.
# Keep the standalone build available for development; do not equate its flags
# or code-object identity with a provider build.
if(DEFINED LIE_HC_PAIR_OBJECT OR DEFINED LIE_HC_SMALL_OBJECT)
  foreach(object LIE_HC_PAIR_OBJECT LIE_HC_SMALL_OBJECT)
    if(NOT IS_ABSOLUTE "${${object}}" OR NOT EXISTS "${${object}}")
      message(FATAL_ERROR "Both retained provider HC object paths are required")
    endif()
  endforeach()
  set(numerical "${LIE_HC_PAIR_OBJECT}" "${LIE_HC_SMALL_OBJECT}")
  set_source_files_properties(${numerical} PROPERTIES EXTERNAL_OBJECT TRUE)
endif()
add_executable(lie-hc-pair-qualify ../hc-pair-gpu.cpp reference.hip ${numerical}
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_token_ops.c")
set_source_files_properties(../hc-pair-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
set_source_files_properties(reference.hip PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
if(NOT DEFINED LIE_HC_PAIR_OBJECT)
  set_source_files_properties(${numerical} PROPERTIES LANGUAGE HIP
    COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-include;chrono")
endif()
target_include_directories(lie-hc-pair-qualify PRIVATE "${LIE_ROOT}/include")
target_link_options(lie-hc-pair-qualify PRIVATE -no-pie)
