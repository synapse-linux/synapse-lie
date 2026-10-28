# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_deferred_tile LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc-tile-${mode} ../test-hc-deferred-tile.c)
  target_include_directories(hc-tile-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(hc-tile-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc-tile-${mode} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc-tile-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc-tile-${mode} COMMAND hc-tile-${mode})
  set_tests_properties(hc-tile-${mode} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
