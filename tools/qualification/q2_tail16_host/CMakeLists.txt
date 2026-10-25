# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q2_tail16_host LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
if(DEFINED LIE_REAL_ROUTE_HEADER)
  if(NOT IS_ABSOLUTE "${LIE_REAL_ROUTE_HEADER}" OR NOT EXISTS "${LIE_REAL_ROUTE_HEADER}")
    message(FATAL_ERROR "Validated original-model route data header required")
  endif()
  configure_file("${LIE_REAL_ROUTE_HEADER}" iq2-real-route-data.h COPYONLY)
endif()
foreach(mode IN ITEMS normal sanitized)
  set(name tail16-${mode})
  add_executable(${name} "${LIE_ROOT}/tests/test_qwen_route_tail16.c"
    "${LIE_ROOT}/src/models/qwen_route.c"
    "${LIE_ROOT}/src/models/qwen_route_tail16.c"
    "${LIE_ROOT}/src/models/qwen_routed.c"
    "${LIE_ROOT}/src/models/qwen_launch.c")
  target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${name} PRIVATE -O2 -Wall -Wextra -Werror -UNDEBUG)
  if(DEFINED LIE_REAL_ROUTE_HEADER)
    target_sources(${name} PRIVATE ../iq2-real-route-fixture.c)
    target_compile_definitions(${name} PRIVATE LIE_Q2_TAIL16_REAL_ROUTE=1)
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/tools/qualification"
      "${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  if(mode STREQUAL "sanitized")
    target_compile_options(${name} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${name} COMMAND ${name})
endforeach()
