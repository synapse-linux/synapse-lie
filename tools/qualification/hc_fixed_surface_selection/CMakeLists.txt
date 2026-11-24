# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_fixed_surface_selection LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc-${mode}
    "${LIE_ROOT}/tests/test_qwen_hc.c"
    "${LIE_ROOT}/src/models/qwen_hc.c"
    "${LIE_ROOT}/src/models/qwen_hc_state.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c")
  target_include_directories(hc-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(hc-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL sanitized)
    target_compile_options(hc-${mode} PRIVATE -fsanitize=address,undefined
      -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(hc-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME hc-${mode} COMMAND hc-${mode})
  set_tests_properties(hc-${mode} PROPERTIES TIMEOUT 60
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
endforeach()
add_test(NAME hc-shared-source-contract COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" -DREQUIRE_PINNED_SOURCE=ON
  "-DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/executor.cpp"
  "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/executor.hpp"
  "-DOUTPUT_PARENT=${CMAKE_CURRENT_BINARY_DIR}/native-executor.cpp"
  -P "${LIE_ROOT}/tests/qwen_hc_fixed_surface_recipe.cmake")
add_test(NAME hc-executable-selection-contract COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/selection"
  "-DCXX=${CMAKE_CXX_COMPILER}"
  -P "${LIE_ROOT}/tests/qwen_hc_fixed_surface_selection.cmake")
set_tests_properties(hc-shared-source-contract hc-executable-selection-contract
  PROPERTIES TIMEOUT 180 LABELS "host;source-contract;not-inference")
add_test(NAME hc-production-build-contract COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/build-contract"
  -P "${LIE_ROOT}/tests/qwen_hc_fixed_surface_build_contract.cmake")
set_tests_properties(hc-production-build-contract PROPERTIES TIMEOUT 60
  LABELS "host;source-contract;not-inference")
