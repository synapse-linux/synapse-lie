# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_indexer_word_model_checks LANGUAGES C CXX)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
if(NOT IS_ABSOLUTE "${LIE_INDEXER_SELECTED_EXECUTOR}" OR
    NOT EXISTS "${LIE_INDEXER_SELECTED_EXECUTOR}")
  message(FATAL_ERROR "The actual selected executor is required")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/indexer-word-model-compose.py"
  --root "${LIE_ROOT}" --parent "${LIE_INDEXER_SELECTED_EXECUTOR}"
  --output "${CMAKE_CURRENT_BINARY_DIR}/model-caller" --reuse-exact
  COMMAND_ERROR_IS_FATAL ANY)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS policy entry private normal unqualified)
    if(kind STREQUAL policy)
      set(source "${LIE_ROOT}/tests/test_qwen_indexer_mark.c")
    elseif(kind STREQUAL entry)
      set(source "${LIE_ROOT}/tools/qualification/test-indexer-word-model-entry.cpp")
    else()
      set(source "${LIE_ROOT}/tools/qualification/test-indexer-word-model-dispatch.cpp")
    endif()
    set(target indexer-word-model-${kind}-${mode})
    add_executable(${target} "${source}"
      "${LIE_ROOT}/src/models/qwen_indexer.c"
      "${LIE_ROOT}/src/models/qwen_indexer_pair.c"
      "${LIE_ROOT}/src/models/qwen_indexer_mark.c")
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include"
      "${LIE_ROOT}/kernels/hip/qwen_flash")
    set_target_properties(${target} PROPERTIES
      C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
      CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
    target_compile_options(${target} PRIVATE -UNDEBUG -Wall -Wextra -Werror
      -g -fno-fast-math -ffp-contract=off)
    if(mode STREQUAL sanitized)
      target_compile_options(${target} PRIVATE -O1 -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    else()
      target_compile_options(${target} PRIVATE -O3)
    endif()
    if(kind STREQUAL private)
      target_compile_definitions(${target} PRIVATE
        LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1 LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC=1
        TEST_CARRY_ENTRY=1 TEST_WORD_ENTRY=1)
    elseif(kind STREQUAL normal)
      target_compile_definitions(${target} PRIVATE
        LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1 TEST_CARRY_ENTRY=1)
    endif()
    if(kind STREQUAL policy OR kind STREQUAL entry)
      add_test(NAME ${target} COMMAND ${target})
      set(tests "${target}")
    else()
      # Prove unsupported clients link at O0 with no HIP entry definitions.
      target_compile_options(${target} PRIVATE -O0)
      target_compile_definitions(${target} PRIVATE
        LIE_INDEXER_WORD_MODEL_CALLER="${CMAKE_CURRENT_BINARY_DIR}/model-caller/caller.inc")
      set(tests)
      foreach(override IN ITEMS unset 0 1 invalid)
        add_test(NAME ${target}-${override} COMMAND ${target} ${override})
        list(APPEND tests ${target}-${override})
      endforeach()
    endif()
    set_tests_properties(${tests} PROPERTIES TIMEOUT 120
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
add_test(NAME indexer-word-model-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-indexer-word-model-compose.py"
  --root "${LIE_ROOT}" --parent "${LIE_INDEXER_SELECTED_EXECUTOR}")
add_test(NAME indexer-word-model-provider-recipe COMMAND "${CMAKE_COMMAND}"
  -DREPOSITORY=${LIE_ROOT} -DHC_MOE_SIGNATURE=native
  -P "${LIE_ROOT}/tests/qwen_indexer_word_recipe.cmake")
set_tests_properties(indexer-word-model-composition indexer-word-model-provider-recipe
  PROPERTIES TIMEOUT 180)
