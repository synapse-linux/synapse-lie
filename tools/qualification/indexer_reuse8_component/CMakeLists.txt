# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_indexer_reuse8_component LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151" OR
    NOT IS_DIRECTORY "${PRIVATE_BUILD}" OR NOT IS_DIRECTORY "${METHOD_SOURCE}")
  message(FATAL_ERROR "Qualified gfx1151 objects and private method source required")
endif()
find_package(ZLIB REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_library(HSA hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
set(objects "${METHOD_SOURCE}/native-indexer.hip.o"
  "${PRIVATE_BUILD}/selected-indexer_float_carry.hip.o"
  "${PRIVATE_BUILD}/reuse8.hip.o")
set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE)
set_source_files_properties("${METHOD_SOURCE}/indexer-query-pair-gpu.cpp" PROPERTIES LANGUAGE HIP)
add_executable(lie-indexer-reuse8-qualify
  "${METHOD_SOURCE}/indexer-query-pair-gpu.cpp" "${METHOD_SOURCE}/probe.hip"
  ${objects} "${LIE_ROOT}/src/models/qwen_indexer_pair.c"
  "${LIE_ROOT}/src/models/qwen_indexer.c" "${LIE_ROOT}/src/models/qwen_launch.c")
target_include_directories(lie-indexer-reuse8-qualify PRIVATE
  "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification" /opt/rocm/include)
target_compile_definitions(lie-indexer-reuse8-qualify PRIVATE LIE_QUALIFY_INDEXER_FLOAT_CARRY=1)
target_compile_options(lie-indexer-reuse8-qualify PRIVATE -fno-fast-math -ffp-contract=off)
target_link_libraries(lie-indexer-reuse8-qualify PRIVATE ZLIB::ZLIB "${HSA}")
target_link_options(lie-indexer-reuse8-qualify PRIVATE -no-pie)
include(CTest)
add_test(NAME indexer-reuse8-independent-review COMMAND "${Python3_EXECUTABLE}"
  -B "${METHOD_SOURCE}/test-review.py")
foreach(mode IN ITEMS normal sanitized)
  add_executable(indexer-reuse8-binding-${mode}
    "${LIE_ROOT}/tools/qualification/test-indexer-query-pair-plan.c"
    "${LIE_ROOT}/tools/qualification/indexer-query-pair-plan.c"
    "${LIE_ROOT}/src/models/qwen_indexer_pair.c" "${LIE_ROOT}/src/models/qwen_indexer.c")
  add_executable(indexer-reuse8-graph-${mode}
    "${LIE_ROOT}/tools/qualification/test-indexer-reuse-graph.c"
    "${LIE_ROOT}/src/models/qwen_indexer_pair.c" "${LIE_ROOT}/src/models/qwen_indexer.c")
  add_executable(indexer-reuse8-loaded-${mode}
    "${LIE_ROOT}/tools/qualification/test-loaded-hip-code.cpp"
    "${LIE_ROOT}/tools/qualification/capture-loaded-main.cpp")
  foreach(kind IN ITEMS binding graph loaded)
    set(target indexer-reuse8-${kind}-${mode})
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include" /opt/rocm/include)
    target_compile_options(${target} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL sanitized)
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES TIMEOUT 120
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
