# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private indexer word qualification requires gfx1151")
endif()
project(lie_indexer_word_build LANGUAGES C CXX HIP)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
enable_testing()
add_subdirectory("${LIE_ROOT}/tools/qualification/indexer_word" host-contract)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/indexer-word-sentinel-compose.py"
  --parent "${LIE_ROOT}/kernels/hip/qwen_flash/indexer.hpp"
  --output "${CMAKE_CURRENT_BINARY_DIR}/sentinel"
  --reuse-exact
  COMMAND_ERROR_IS_FATAL ANY)
foreach(role IN ITEMS candidate sentinel)
  if(role STREQUAL "candidate")
    set(source "${CMAKE_CURRENT_BINARY_DIR}/host-contract/composed/indexer-word-mark.hip")
  else()
    set(source "${CMAKE_CURRENT_BINARY_DIR}/sentinel/indexer-word-sentinel.hip")
  endif()
  add_library(indexer_word_${role} OBJECT "${source}")
  target_include_directories(indexer_word_${role} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(indexer_word_${role} PRIVATE
    -O3 -g -ffast-math -fno-finite-math-only)
endforeach()
# Native code is imported/audited separately. The extraction sentinel is never
# linked into any GPU fixture, benchmark or serving executable.
add_test(NAME indexer-word-sentinel-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-indexer-word-sentinel.py")
add_test(NAME indexer-word-static-audit-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-indexer-word-audit.py")
set_tests_properties(indexer-word-sentinel-composition indexer-word-static-audit-controls
  PROPERTIES TIMEOUT 60)
