# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_iq2_real_route_host LANGUAGES C)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT IS_ABSOLUTE "${LIE_REAL_ROUTE_HEADER}" OR NOT EXISTS "${LIE_REAL_ROUTE_HEADER}")
  message(FATAL_ERROR "Validated original-model route data header required")
endif()
configure_file("${LIE_REAL_ROUTE_HEADER}" iq2-real-route-data.h COPYONLY)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  set(name iq2_real_route_${mode})
  add_executable(${name} ../test-iq2-real-route-fixture.c
    ../iq2-real-route-fixture.c "${ROOT}/src/models/qwen_route.c")
  target_include_directories(${name} PRIVATE "${ROOT}/include"
    "${ROOT}/tools/qualification" "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_options(${name} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(${name} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${name} COMMAND ${name})
endforeach()
add_test(NAME iq2_real_route_review COMMAND "${Python3_EXECUTABLE}" -B
  "${ROOT}/tools/qualification/test-iq2-real-route-review.py")
