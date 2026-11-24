# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_fixed_surface_selection LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
file(READ "${LIE_ROOT}/adapters/gufo-state/qwen-attention-fixed-surface-candidate-edits.json" recipe)
string(JSON enqueue GET "${recipe}" edits 0 new)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/attention_enqueue.inc" "${enqueue}\n")
foreach(mode IN ITEMS normal sanitized)
  add_library(attention-policy-${mode} STATIC
    "${LIE_ROOT}/src/models/qwen_attention.c"
    "${LIE_ROOT}/src/models/qwen_dense.c" "${LIE_ROOT}/src/dispatch.c")
  target_include_directories(attention-policy-${mode} PUBLIC "${LIE_ROOT}/include")
  add_executable(policy-${mode} "${LIE_ROOT}/tests/test_qwen_attention_fixed_surface.c")
  target_link_libraries(policy-${mode} PRIVATE attention-policy-${mode})
  set(targets attention-policy-${mode} policy-${mode})
  foreach(build native diagnostic normal)
    set(name enqueue-${build}-${mode})
    add_executable(${name} "${LIE_ROOT}/tests/test_qwen_attention_fixed_enqueue.cpp")
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(${name} PRIVATE attention-policy-${mode})
    target_compile_definitions(${name} PRIVATE
      "LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=$<STREQUAL:${build},normal>"
      "LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC=$<STREQUAL:${build},diagnostic>")
    list(APPEND targets ${name})
  endforeach()
  foreach(name IN LISTS targets)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
    if(mode STREQUAL sanitized)
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined
        -fno-sanitize-recover=all -fno-omit-frame-pointer)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined)
    endif()
  endforeach()
  add_test(NAME policy-${mode} COMMAND policy-${mode})
  set_tests_properties(policy-${mode} PROPERTIES TIMEOUT 60
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
endforeach()
add_test(NAME attention-shared-source-contract COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" -DREQUIRE_PINNED_SOURCE=ON
  "-DRETAINED_PARENT=${LIE_ROOT}/build/hc-fixed-surface-normal-tests-r467/executor.cpp"
  "-DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/executor.cpp"
  "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/executor.hpp"
  "-DOUTPUT_PARENT=${CMAKE_CURRENT_BINARY_DIR}/native-executor.cpp"
  -P "${LIE_ROOT}/tests/qwen_attention_fixed_surface_recipe.cmake")
add_test(NAME attention-executable-selection-contract COMMAND "${CMAKE_COMMAND}"
  "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}"
  -P "${LIE_ROOT}/tests/qwen_attention_fixed_surface_selection.cmake")
set_tests_properties(attention-shared-source-contract attention-executable-selection-contract
  PROPERTIES TIMEOUT 180 LABELS "host;source-contract;not-inference")
add_test(NAME attention-production-build-contract COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/build-contract"
  -P "${LIE_ROOT}/tests/qwen_attention_fixed_surface_build_contract.cmake")
set_tests_properties(attention-production-build-contract PROPERTIES TIMEOUT 60
  LABELS "host;source-contract;not-inference")
