# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Indexer word operator qualification requires gfx1151")
endif()
project(lie_indexer_word_operator LANGUAGES C CXX HIP)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)
find_library(HSA NAMES hsa-runtime64 REQUIRED HINTS /opt/rocm/lib)
foreach(role IN ITEMS NATIVE SCORER CANDIDATE)
  if(NOT IS_ABSOLUTE "${LIE_INDEXER_${role}_OBJECT}" OR NOT EXISTS "${LIE_INDEXER_${role}_OBJECT}")
    message(FATAL_ERROR "Missing imported ${role} indexer object")
  endif()
endforeach()
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/indexer-word-gpu-compose.py"
  --parent "${LIE_ROOT}/tools/qualification/indexer-query-pair-gpu.cpp"
  --output "${CMAKE_CURRENT_BINARY_DIR}/indexer-word-gpu.cpp" --reuse-exact
  COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/indexer-word-launch-hosts.py"
  --root "${LIE_ROOT}" --output "${CMAKE_CURRENT_BINARY_DIR}/source-bound-hosts.inc" --reuse-exact
  COMMAND_ERROR_IS_FATAL ANY)
set(objects "${LIE_INDEXER_NATIVE_OBJECT}" "${LIE_INDEXER_SCORER_OBJECT}" "${LIE_INDEXER_CANDIDATE_OBJECT}")
set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE)
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/indexer-word-gpu.cpp" PROPERTIES LANGUAGE HIP)
add_executable(lie-indexer-word-qualify
  "${CMAKE_CURRENT_BINARY_DIR}/indexer-word-gpu.cpp"
  "${LIE_ROOT}/tools/qualification/indexer-word-launch-adapter.cpp"
  "${LIE_ROOT}/tools/qualification/indexer-word-launch.c"
  "${LIE_ROOT}/src/models/qwen_indexer_pair.c"
  "${LIE_ROOT}/src/models/qwen_indexer.c"
  "${LIE_ROOT}/src/models/qwen_launch.c" ${objects})
target_include_directories(lie-indexer-word-qualify PRIVATE "${LIE_ROOT}/include"
  "${LIE_ROOT}/tools/qualification" /opt/rocm/include)
set_target_properties(lie-indexer-word-qualify PROPERTIES
  C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES HIP_EXTENSIONS NO)
target_compile_options(lie-indexer-word-qualify PRIVATE -fno-fast-math -ffp-contract=off)
target_compile_definitions(lie-indexer-word-qualify PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>")
target_link_options(lie-indexer-word-qualify PRIVATE -no-pie "LINKER:--wrap=hipLaunchKernel")
target_link_libraries(lie-indexer-word-qualify PRIVATE ZLIB::ZLIB "${HSA}")
include(CTest)
foreach(mode IN ITEMS normal sanitized)
 foreach(kind IN ITEMS launch graph)
  set(test_target indexer-word-${kind}-${mode})
  add_executable(${test_target}
    "${LIE_ROOT}/tools/qualification/test-indexer-word-${kind}.cpp"
    "${LIE_ROOT}/tools/qualification/indexer-word-launch.c"
    "${LIE_ROOT}/src/models/qwen_indexer_pair.c"
    "${LIE_ROOT}/src/models/qwen_indexer.c")
  target_include_directories(${test_target} PRIVATE
    "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification")
  target_compile_definitions(${test_target} PRIVATE
    LIE_INDEXER_WORD_HOSTS="${CMAKE_CURRENT_BINARY_DIR}/source-bound-hosts.inc")
  set_target_properties(${test_target} PROPERTIES
    C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
  target_compile_options(${test_target} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(${test_target} PRIVATE Threads::Threads)
  if(mode STREQUAL sanitized)
    target_compile_options(${test_target} PRIVATE
      -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(${test_target} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME ${test_target} COMMAND ${test_target})
  set_tests_properties(${test_target} PROPERTIES TIMEOUT 120
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
 endforeach()
endforeach()
foreach(name IN ITEMS indexer-word-review indexer-query-pair-review indexer-word-operator-link)
  add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/test-${name}.py")
  set_tests_properties(${name} PROPERTIES TIMEOUT 120)
endforeach()
