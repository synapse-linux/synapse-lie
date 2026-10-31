# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(lie_hc_up_panel_coordinates C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc-panel-${mode}
    "${LIE_ROOT}/tests/test_qwen_hc_up_panel_layout.c")
  target_include_directories(hc-panel-${mode} PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash")
  target_compile_options(hc-panel-${mode} PRIVATE
    -Wall -Wextra -Werror -Wconversion -Wshadow -O1 -g)
  if(mode STREQUAL sanitized)
    target_compile_options(hc-panel-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(hc-panel-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME hc-panel-${mode} COMMAND hc-panel-${mode})
  set_tests_properties(hc-panel-${mode} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
