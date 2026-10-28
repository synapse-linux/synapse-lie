# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_indexer_reuse_model LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS plan entry)
    set(target indexer-reuse-model-${kind}-${mode})
    if(kind STREQUAL plan)
      set(source tests/test_qwen_indexer_reuse.c)
    else()
      set(source tests/test_indexer_reuse_model_entry.cpp)
    endif()
    add_executable(${target} "${LIE_ROOT}/${source}"
      "${LIE_ROOT}/src/models/qwen_indexer_reuse.c"
      "${LIE_ROOT}/src/models/qwen_indexer_pair.c"
      "${LIE_ROOT}/src/models/qwen_indexer.c")
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(${target} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL sanitized)
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    if(kind STREQUAL plan)
      add_test(NAME ${target} COMMAND ${target})
      set_tests_properties(${target} PROPERTIES ENVIRONMENT
        "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
    else()
      foreach(value IN ITEMS absent 0 1 invalid empty)
        if(value STREQUAL absent)
          set(env --unset=LIE_DIAG_INDEXER_QUERY_REUSE8)
        elseif(value STREQUAL empty)
          set(env "LIE_DIAG_INDEXER_QUERY_REUSE8=")
        else()
          set(env "LIE_DIAG_INDEXER_QUERY_REUSE8=${value}")
        endif()
        add_test(NAME ${target}-${value} COMMAND "${CMAKE_COMMAND}" -E env
          ${env} "$<TARGET_FILE:${target}>")
        set_tests_properties(${target}-${value} PROPERTIES ENVIRONMENT
          "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
      endforeach()
    endif()
  endforeach()
endforeach()
add_test(NAME indexer-reuse-existing-owner COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" -DHC_MOE_SIGNATURE=native
  -P "${LIE_ROOT}/tests/qwen_indexer_pair_recipe.cmake")
add_test(NAME indexer-reuse-actual-build-policy COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/test-policy.py" "${LIE_ROOT}"
  "${CMAKE_CURRENT_BINARY_DIR}/policy-cases")
