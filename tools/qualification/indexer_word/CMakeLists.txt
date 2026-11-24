# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(lie_indexer_word_contract LANGUAGES C CXX)
enable_testing()
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

foreach(mode IN ITEMS normal sanitized)
  add_executable(indexer-word-${mode} "${LIE_ROOT}/tests/test_qwen_indexer_word.c")
  set_target_properties(indexer-word-${mode} PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  target_include_directories(indexer-word-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(indexer-word-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(indexer-word-${mode} PRIVATE -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined)
    target_link_options(indexer-word-${mode} PRIVATE -fsanitize=address,undefined)
  else()
    target_compile_options(indexer-word-${mode} PRIVATE -O2)
  endif()
  add_test(NAME indexer-word-${mode} COMMAND indexer-word-${mode})
  set_tests_properties(indexer-word-${mode} PROPERTIES TIMEOUT 120)
endforeach()
set_tests_properties(indexer-word-sanitized PROPERTIES
  ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
add_executable(indexer-word-cxx20 header_probe.cpp)
target_include_directories(indexer-word-cxx20 PRIVATE "${LIE_ROOT}/include")
set_target_properties(indexer-word-cxx20 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(indexer-word-cxx20 PRIVATE -Wall -Wextra -Werror)
add_test(NAME indexer-word-cxx20 COMMAND indexer-word-cxx20)
set_tests_properties(indexer-word-cxx20 PROPERTIES TIMEOUT 10)

# Compose the private source, then extract its exact enqueue-only suffix. The
# recorder probe below compiles no HIP and executes no numerical kernel.
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
set(entry_source "${CMAKE_CURRENT_BINARY_DIR}/composed/indexer-word-mark.hip")
set(entry_header "${CMAKE_CURRENT_BINARY_DIR}/indexer-word-entry.inc")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/indexer-word-mark-compose.py"
  --parent "${LIE_ROOT}/kernels/hip/qwen_flash/indexer.hpp"
  --output "${CMAKE_CURRENT_BINARY_DIR}/composed"
  --reuse-exact
  COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/indexer-word-host-entry.py"
  --source "${entry_source}" --output "${entry_header}"
  --reuse-exact
  COMMAND_ERROR_IS_FATAL ANY)
foreach(mode IN ITEMS normal sanitized)
  add_executable(indexer-word-entry-${mode}
    "${LIE_ROOT}/tests/test_qwen_indexer_word_entry.cpp"
    "${LIE_ROOT}/src/models/qwen_indexer.c"
    "${LIE_ROOT}/src/models/qwen_indexer_pair.c")
  target_include_directories(indexer-word-entry-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_definitions(indexer-word-entry-${mode} PRIVATE
    LIE_INDEXER_WORD_ENTRY="${entry_header}")
  set_target_properties(indexer-word-entry-${mode} PROPERTIES
    C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
  target_compile_options(indexer-word-entry-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(indexer-word-entry-${mode} PRIVATE -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined)
    target_link_options(indexer-word-entry-${mode} PRIVATE -fsanitize=address,undefined)
  else()
    target_compile_options(indexer-word-entry-${mode} PRIVATE -O2)
  endif()
  add_test(NAME indexer-word-entry-${mode} COMMAND indexer-word-entry-${mode})
  set_tests_properties(indexer-word-entry-${mode} PROPERTIES TIMEOUT 120)
endforeach()
set_tests_properties(indexer-word-entry-sanitized PROPERTIES
  ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
