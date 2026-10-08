# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_glm53 LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(LIE_GLM53_HIP "Build the explicit C17 GLM executor with HIP numerical ports" OFF)
option(LIE_GLM53_BENCH "Link the owned GLM provider into the existing synapse-lie-bench" OFF)
option(LIE_GLM53_QWEN_PROJECTIONS "Explicit unqualified Qwen Q8_1 projection candidate" OFF)
option(LIE_GLM53_GPU_SCOPES "Explicit completed-token GPU submission scope candidate" OFF)
if(LIE_SANITIZERS)
  # Host C17 instrumentation; gfx1151 device ASan is not supported. Numerical
  # GPU qualification is separate, never reported as device sanitizer coverage.
  add_compile_options("$<$<COMPILE_LANGUAGE:C>:-fsanitize=address,undefined>"
    "$<$<COMPILE_LANGUAGE:C>:-fno-omit-frame-pointer>")
  add_link_options(-fsanitize=address,undefined)
endif()
add_compile_options(-Wall -Wextra -Wpedantic -Werror -fno-common)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
add_library(lie_glm53 STATIC
  "${LIE_ROOT}/src/gguf.c"
  "${LIE_ROOT}/src/models/glm53/tokenizer.c"
  "${LIE_ROOT}/src/models/glm53.c"
  "${LIE_ROOT}/src/state_layout.c")
target_include_directories(lie_glm53 PUBLIC "${LIE_ROOT}/include")
target_link_libraries(lie_glm53 PUBLIC PkgConfig::PCRE2)
add_executable(synapse-lie-glm53-inspect "${LIE_ROOT}/tools/glm53_inspect.c")
target_link_libraries(synapse-lie-glm53-inspect PRIVATE lie_glm53)
add_executable(synapse-lie-glm53-tokenize "${LIE_ROOT}/tools/glm53_tokenize.c")
target_link_libraries(synapse-lie-glm53-tokenize PRIVATE lie_glm53)
if(LIE_GLM53_HIP)
  # Explicit architecture avoids querying a live GPU during configure/build.
  set(CMAKE_HIP_ARCHITECTURES "gfx1151" CACHE STRING "GLM numerical GPU architecture")
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(glm_qwen_port "${LIE_ROOT}/.deps/glm53-qwen-quant-kernels-v2")
  file(READ "${LIE_ROOT}/config/glm53-qwen-quant-port.json" glm_qwen_manifest)
  string(JSON glm_qwen_count LENGTH "${glm_qwen_manifest}" files)
  math(EXPR glm_qwen_last "${glm_qwen_count}-1")
  foreach(i RANGE 0 ${glm_qwen_last})
    string(JSON name MEMBER "${glm_qwen_manifest}" files ${i})
    string(JSON expected GET "${glm_qwen_manifest}" files "${name}")
    file(SHA256 "${glm_qwen_port}/${name}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Selected Qwen numerical source differs: ${name}")
    endif()
  endforeach()
  set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_quant.hip.cpp" PROPERTIES LANGUAGE HIP)
  add_library(lie_glm53_qwen_quant STATIC "${LIE_ROOT}/src/models/glm53/qwen_quant.hip.cpp")
  target_include_directories(lie_glm53_qwen_quant SYSTEM PRIVATE "${glm_qwen_port}")
  target_compile_options(lie_glm53_qwen_quant PRIVATE -Wno-unused-function)
  set_source_files_properties("${LIE_ROOT}/src/models/glm53/gpu.hip.cpp" PROPERTIES LANGUAGE HIP)
  add_library(lie_glm53_gpu STATIC "${LIE_ROOT}/src/models/glm53/gpu.hip.cpp")
  target_include_directories(lie_glm53_gpu PRIVATE "${LIE_ROOT}/include")
  find_package(Threads REQUIRED)
  target_link_libraries(lie_glm53_gpu PRIVATE Threads::Threads lie_glm53_qwen_quant)
  add_executable(test_glm53_kda_gpu "${LIE_ROOT}/tests/glm53_kda_gpu.c")
  target_include_directories(test_glm53_kda_gpu PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models/glm53")
  target_link_libraries(test_glm53_kda_gpu PRIVATE lie_glm53_gpu m)
  add_executable(test_glm53_numeric_gpu "${LIE_ROOT}/tests/glm53_numeric_gpu.c")
  target_include_directories(test_glm53_numeric_gpu PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models/glm53")
  target_link_libraries(test_glm53_numeric_gpu PRIVATE lie_glm53_gpu m)
  add_executable(test_glm53_dsa_gpu "${LIE_ROOT}/tests/glm53_dsa_gpu.c")
  target_include_directories(test_glm53_dsa_gpu PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models/glm53")
  target_link_libraries(test_glm53_dsa_gpu PRIVATE lie_glm53_gpu m)
  add_library(lie_glm53_executor STATIC "${LIE_ROOT}/src/models/glm53/session.c")
  target_compile_definitions(lie_glm53_executor PUBLIC
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>
    LIE_GLM53_GPU_SCOPES=$<BOOL:${LIE_GLM53_GPU_SCOPES}>)
  target_link_libraries(lie_glm53_executor PUBLIC lie_glm53 lie_glm53_gpu Threads::Threads m)
  add_executable(synapse-lie-glm53 "${LIE_ROOT}/tools/glm53_generate.c")
  target_link_libraries(synapse-lie-glm53 PRIVATE lie_glm53_executor)
  if(LIE_GLM53_BENCH)
    include("${CMAKE_CURRENT_LIST_DIR}/ExistingBench.cmake")
  endif()
  # Deliberately not a CTest entry: running requires a fresh GPU lease.
endif()
if(LIE_GLM53_BENCH AND NOT LIE_GLM53_HIP)
  message(FATAL_ERROR "The GLM benchmark provider requires explicit HIP admission")
endif()
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_package(Threads REQUIRED)
  add_executable(test_gguf "${LIE_ROOT}/tests/gguf.c")
  target_link_libraries(test_gguf PRIVATE lie_glm53)
  add_test(NAME glm53_gguf_parser COMMAND test_gguf)
  add_executable(test_glm53_tokenizer "${LIE_ROOT}/tests/glm53_tokenizer.c")
  target_link_libraries(test_glm53_tokenizer PRIVATE lie_glm53)
  add_test(NAME glm53_tokenizer COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_tokenizer_test.py" "$<TARGET_FILE:synapse-lie-glm53-tokenize>"
    "$<TARGET_FILE:test_glm53_tokenizer>" "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-fixtures")
  add_executable(test_glm53_fixture "${LIE_ROOT}/tests/glm53_fixture.c")
  target_link_libraries(test_glm53_fixture PRIVATE lie_glm53)
  add_test(NAME glm53_binding_state COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_fixture_test.py" "$<TARGET_FILE:test_glm53_fixture>"
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
  add_executable(test_glm53_session_lifetime "${LIE_ROOT}/src/models/glm53/session.c"
    "${LIE_ROOT}/tests/glm53_session_lifetime.c")
  set_source_files_properties("${LIE_ROOT}/tests/glm53_session_lifetime.c"
    PROPERTIES COMPILE_OPTIONS "-Wno-unused-parameter")
  target_link_libraries(test_glm53_session_lifetime PRIVATE lie_glm53 Threads::Threads m)
  target_compile_definitions(test_glm53_session_lifetime PRIVATE
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>
    LIE_GLM53_GPU_SCOPES=$<BOOL:${LIE_GLM53_GPU_SCOPES}>)
  add_test(NAME glm53_session_lifetime COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_session_lifetime_test.py" "$<TARGET_FILE:test_glm53_session_lifetime>"
    "${CMAKE_CURRENT_BINARY_DIR}/session-fixtures")
  add_executable(test_glm53_executor_contract "${LIE_ROOT}/src/models/glm53/executor.c"
    "${LIE_ROOT}/tests/glm53_executor_contract.c")
  target_include_directories(test_glm53_executor_contract PRIVATE "${LIE_ROOT}/include")
  target_link_libraries(test_glm53_executor_contract PRIVATE Threads::Threads m)
  target_compile_definitions(test_glm53_executor_contract PRIVATE
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>)
  add_test(NAME glm53_executor_contract COMMAND test_glm53_executor_contract)
  set_tests_properties(glm53_gguf_parser glm53_binding_state PROPERTIES TIMEOUT 120)
  set_tests_properties(glm53_session_lifetime PROPERTIES TIMEOUT 120)
endif()
