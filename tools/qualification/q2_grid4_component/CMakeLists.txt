# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Q2 grid4 component qualification requires gfx1151")
endif()
project(lie_q2_grid4_component LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(ZLIB REQUIRED)
foreach(role NATIVE CANDIDATE)
  if(NOT IS_ABSOLUTE "${LIE_Q2_${role}_OBJECT}" OR NOT EXISTS "${LIE_Q2_${role}_OBJECT}")
    message(FATAL_ERROR "Pin the actual unchanged R657 numerical objects")
  endif()
  set_source_files_properties("${LIE_Q2_${role}_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
endforeach()
set(source "${CMAKE_CURRENT_BINARY_DIR}/q2-grid4-component.cpp")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${LIE_ROOT}/tools/qualification/q2-grid4-compose.py"
  --canonical "${LIE_ROOT}/kernels/hip/qwen_flash/routed.hpp"
  --output "${CMAKE_CURRENT_BINARY_DIR}/unused-canonical-composition.hpp"
  --fixture "${LIE_ROOT}/tools/qualification/q2-wave-gpu.cpp" --fixture-output "${source}"
  COMMAND_ERROR_IS_FATAL ANY)
set_source_files_properties("${source}" PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off;-include;array")
add_executable(lie-q2-grid4-component "${source}" "${LIE_Q2_NATIVE_OBJECT}"
  "${LIE_Q2_CANDIDATE_OBJECT}" "${LIE_ROOT}/src/models/qwen_routed.c"
  "${LIE_ROOT}/tools/qualification/capture-loaded-main.cpp")
target_include_directories(lie-q2-grid4-component PRIVATE "${LIE_ROOT}/include"
  "${LIE_ROOT}/tools/qualification" /opt/rocm/include)
target_compile_definitions(lie-q2-grid4-component PRIVATE LIE_Q2_CANDIDATE_GRID4=1 LIE_Q2_TIMING_CONDITIONED=1)
target_link_directories(lie-q2-grid4-component PRIVATE /opt/rocm/lib)
target_link_libraries(lie-q2-grid4-component PRIVATE ZLIB::ZLIB hsa-runtime64)
target_link_options(lie-q2-grid4-component PRIVATE -Wl,--wrap=main -no-pie)
