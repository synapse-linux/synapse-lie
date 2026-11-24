# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
set(LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION ON)
include("${CMAKE_CURRENT_LIST_DIR}/../q8_compact_scales_component/CMakeLists.txt")
add_executable(lie-q8-ar-weight-raw ../q8-ar-weight-raw.cpp ../q8-ar-weight-raw-probe.hip ../capture-loaded-main.cpp
  "${LIE_ROOT}/src/models/qwen_vector.c")
set_source_files_properties(../q8-ar-weight-raw.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-q8-ar-weight-raw PRIVATE "${LIE_ROOT}/include")
target_include_directories(lie-q8-ar-weight-raw SYSTEM PRIVATE "${LIE_HSA_INCLUDE}")
target_link_libraries(lie-q8-ar-weight-raw PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-q8-ar-weight-raw PRIVATE -no-pie -Wl,--wrap=main)
add_test(NAME q8-ar-weight-raw-reader COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-ar-weight-raw-review.py")
