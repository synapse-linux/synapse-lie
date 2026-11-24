# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_deferred_surface LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  set(name hc-deferred-surface-${mode})
  add_executable(${name} ../test-hc-deferred-surface.c
    "${LIE_ROOT}/src/models/qwen_hc.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c")
  target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
  if(mode STREQUAL "sanitized")
    target_compile_options(${name} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
