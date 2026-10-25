# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q8_k_planar_host LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(q8_k_planar_${mode} ../test-q8-k-planar-binding.c
    "${LIE_ROOT}/src/models/qwen_vector.c"
    "${LIE_ROOT}/src/models/qwen_q8_planar.c")
  target_include_directories(q8_k_planar_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_k_planar_${mode} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(q8_k_planar_${mode} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(q8_k_planar_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME q8_k_planar_${mode} COMMAND q8_k_planar_${mode})
  add_executable(q8_k_planar_graph_${mode} ../test-q8-k-planar-graph.c
    "${LIE_ROOT}/src/models/qwen_vector.c"
    "${LIE_ROOT}/src/models/qwen_q8_planar.c")
  target_include_directories(q8_k_planar_graph_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_k_planar_graph_${mode} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(q8_k_planar_graph_${mode} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(q8_k_planar_graph_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME q8_k_planar_graph_${mode} COMMAND q8_k_planar_graph_${mode})
endforeach()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME q8_k_planar_reader COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-q8-input-planar-review.py")
