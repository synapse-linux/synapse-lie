# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_iq2_feature_wave_output_ownership LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(iq2-wave-output-${mode} ../test-iq2-feature-wave-output.c)
  target_compile_options(iq2-wave-output-${mode} PRIVATE
    -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL "sanitized")
    target_compile_options(iq2-wave-output-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(iq2-wave-output-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME iq2-wave-output-${mode} COMMAND iq2-wave-output-${mode})
  add_executable(iq2-wave-graph-${mode} ../test-iq2-feature-wave-output-graph.c
    "${CMAKE_CURRENT_LIST_DIR}/../../../src/models/qwen_routed.c")
  target_include_directories(iq2-wave-graph-${mode} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../../include")
  target_compile_options(iq2-wave-graph-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL "sanitized")
    target_compile_options(iq2-wave-graph-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(iq2-wave-graph-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME iq2-wave-graph-${mode} COMMAND iq2-wave-graph-${mode})
  add_executable(iq2-legacy-feature-graph-${mode} ../test-iq2-feature-wide-graph.c
    "${CMAKE_CURRENT_LIST_DIR}/../../../src/models/qwen_routed.c")
  target_include_directories(iq2-legacy-feature-graph-${mode} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../../include")
  target_compile_options(iq2-legacy-feature-graph-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL "sanitized")
    target_compile_options(iq2-legacy-feature-graph-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(iq2-legacy-feature-graph-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME iq2-legacy-feature-graph-${mode} COMMAND iq2-legacy-feature-graph-${mode})
endforeach()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
foreach(script IN ITEMS test-iq2-feature-wide-review.py test-iq2-feature-wave-output-review.py
    test-iq2-real-route-review.py)
  add_test(NAME ${script} COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../${script}")
endforeach()

option(LIE_IQ2_WAVE_OUTPUT_GPU_QUALIFIER "Build the isolated numerical qualifier" OFF)
if(LIE_IQ2_WAVE_OUTPUT_GPU_QUALIFIER)
  if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
    message(FATAL_ERROR "Wave-output qualification requires gfx1151")
  endif()
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
  foreach(role IN ITEMS ROUTED WIDE CANDIDATE)
    if(NOT IS_ABSOLUTE "${LIE_IQ2_${role}_OBJECT}" OR NOT EXISTS "${LIE_IQ2_${role}_OBJECT}")
      message(FATAL_ERROR "An audited ${role} numerical object is required")
    endif()
    file(SHA256 "${LIE_IQ2_${role}_OBJECT}" actual_sha)
    if(NOT actual_sha STREQUAL "${LIE_IQ2_${role}_OBJECT_SHA256}")
      message(FATAL_ERROR "The ${role} numerical object digest differs")
    endif()
    set_source_files_properties("${LIE_IQ2_${role}_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
  endforeach()
  foreach(role IN ITEMS NATIVE64 CONTROL CANDIDATE)
    if(NOT LIE_IQ2_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
      message(FATAL_ERROR "The exact audited ${role} symbol is required")
    endif()
  endforeach()
  if(NOT IS_ABSOLUTE "${LIE_REAL_ROUTE_HEADER}" OR NOT EXISTS "${LIE_REAL_ROUTE_HEADER}")
    message(FATAL_ERROR "The validated captured-route header is required")
  endif()
  configure_file("${LIE_REAL_ROUTE_HEADER}" iq2-real-route-data.h COPYONLY)
  find_package(ZLIB REQUIRED)
  find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
  add_executable(lie-iq2-wave-output-qualify ../iq2-feature-wave-output-gpu.cpp
    ../iq2-real-route-fixture.c "${LIE_IQ2_ROUTED_OBJECT}" "${LIE_IQ2_WIDE_OBJECT}"
    "${LIE_IQ2_CANDIDATE_OBJECT}" "${LIE_ROOT}/src/models/qwen_routed.c"
    "${LIE_ROOT}/src/models/qwen_iq2_commit.c" "${LIE_ROOT}/src/models/qwen_route.c")
  set_source_files_properties(../iq2-feature-wave-output-gpu.cpp PROPERTIES LANGUAGE HIP
    COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
  target_compile_definitions(lie-iq2-wave-output-qualify PRIVATE
    LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1 LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER=1
    LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=128
    LIE_IQ2_FEATURE_NATIVE64_SYMBOL="${LIE_IQ2_NATIVE64_SYMBOL}"
    LIE_REAL_WIDE_SYMBOL="${LIE_IQ2_CONTROL_SYMBOL}"
    LIE_IQ2_FEATURE_CANDIDATE_SYMBOL="${LIE_IQ2_CANDIDATE_SYMBOL}")
  target_include_directories(lie-iq2-wave-output-qualify PRIVATE
    "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}" /opt/rocm/include)
  target_link_libraries(lie-iq2-wave-output-qualify PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
  target_link_options(lie-iq2-wave-output-qualify PRIVATE -no-pie)
endif()
