# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q2_reuse4_model LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  set(name q2-reuse4-model-${mode})
  add_executable(${name} "${LIE_ROOT}/tests/test_qwen_q2_reuse4_model.c"
    "${LIE_ROOT}/src/models/qwen_q2_reuse4_submit.c"
    "${LIE_ROOT}/src/models/qwen_routed.c")
  target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
  target_compile_definitions(${name} PRIVATE LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1)
  target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL sanitized)
    target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 120
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
add_test(NAME q2-reuse4-model-recipe COMMAND ${CMAKE_COMMAND}
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/executor.cpp"
  "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/executor.hpp"
  -P "${LIE_ROOT}/tests/qwen_q2_reuse4_model_recipe.cmake")
set_tests_properties(q2-reuse4-model-recipe PROPERTIES TIMEOUT 180)
