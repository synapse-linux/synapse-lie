# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "This private fixture requires explicit gfx1151")
endif()
project(lie_shared_sampling_qualification LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT DEFINED LIE_SAMPLING_REFERENCE OR NOT EXISTS "${LIE_SAMPLING_REFERENCE}/src/models/qwen/hip/kernels/sample.hip")
  message(FATAL_ERROR "Explicit retained reference source required")
endif()
add_library(lie-shared-sampling-compile STATIC
 "${LIE_ROOT}/kernels/hip/sampling.hip" "${LIE_ROOT}/src/gpu_sampling.c")
target_include_directories(lie-shared-sampling-compile PRIVATE "${LIE_ROOT}/include")
# Same gufo_core numerical context as retained sample.hip, not text fast-math.
target_compile_options(lie-shared-sampling-compile PRIVATE -O2)

add_executable(test-shared-sampling-adapter "${LIE_ROOT}/tests/test_gpu_sampling_adapter.cpp")
target_sources(test-shared-sampling-adapter PRIVATE "${LIE_ROOT}/src/gpu_sampling.c")
target_link_libraries(test-shared-sampling-adapter PRIVATE m)
target_include_directories(test-shared-sampling-adapter PRIVATE "${LIE_SAMPLING_REFERENCE}"
  "${LIE_ROOT}/include" "${LIE_ROOT}/adapters" /opt/rocm/include)
target_compile_definitions(test-shared-sampling-adapter PRIVATE ENGINE_ENABLE_HIP=1
  LIE_C17_SAMPLING=1 LIE_QWEN_Q2_OPTIMIZED=1 __HIP_PLATFORM_AMD__=1)
target_compile_options(test-shared-sampling-adapter PRIVATE -UNDEBUG)
if(LIE_TEST_SANITIZERS)
  target_compile_options(test-shared-sampling-adapter PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(test-shared-sampling-adapter PRIVATE -fsanitize=address,undefined)
endif()

if(LIE_SAMPLING_DONOR)
  add_executable(lie-shared-sampling-qualify ../shared-sampling-gpu.cpp
    "${LIE_SAMPLING_DONOR}/src/models/qwen/hip/kernels/sample.hip")
  set_source_files_properties(../shared-sampling-gpu.cpp PROPERTIES LANGUAGE HIP)
  target_include_directories(lie-shared-sampling-qualify PRIVATE "${LIE_SAMPLING_DONOR}"
    "${LIE_ROOT}/include" "${LIE_ROOT}/adapters" "${LIE_ROOT}/kernels/hip")
  target_compile_definitions(lie-shared-sampling-qualify PRIVATE ENGINE_ENABLE_HIP=1
    LIE_C17_SAMPLING=1 LIE_QWEN_Q2_OPTIMIZED=1)
  target_compile_options(lie-shared-sampling-qualify PRIVATE -O2)
  target_link_libraries(lie-shared-sampling-qualify PRIVATE lie-shared-sampling-compile)
  target_link_options(lie-shared-sampling-qualify PRIVATE -no-pie)
endif()
