# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q2_panel_row_coordinates LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../prepare-q2-panel-row-coordinates.py" "${CMAKE_CURRENT_BINARY_DIR}"
  RESULT_VARIABLE generated)
if(NOT generated EQUAL 0)
  message(FATAL_ERROR "Could not recover original numerical bodies")
endif()
enable_testing()
foreach(mode normal sanitized)
  add_executable(q2-panel-row-map-${mode} ../test-q2-panel-row-coordinates.cpp)
  target_include_directories(q2-panel-row-map-${mode} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_LIST_DIR}/..")
  target_compile_options(q2-panel-row-map-${mode} PRIVATE -Wall -Wextra -Werror -Wno-unknown-pragmas -UNDEBUG)
  add_test(NAME q2-panel-row-map-${mode} COMMAND q2-panel-row-map-${mode})
  add_executable(q2-panel-row-entry-${mode} "${CMAKE_CURRENT_BINARY_DIR}/actual-row-binding.cpp"
    "${LIE_ROOT}/src/models/qwen_moe_vector.c" "${LIE_ROOT}/src/models/qwen_hc_state.c")
  target_include_directories(q2-panel-row-entry-${mode} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${LIE_ROOT}/include" "${CMAKE_CURRENT_LIST_DIR}/..")
  target_compile_options(q2-panel-row-entry-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  add_test(NAME q2-panel-row-entry-${mode} COMMAND q2-panel-row-entry-${mode})
  foreach(role map entry)
    if(mode STREQUAL "sanitized")
      target_compile_options(q2-panel-row-${role}-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(q2-panel-row-${role}-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    set_tests_properties(q2-panel-row-${role}-${mode} PROPERTIES
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
