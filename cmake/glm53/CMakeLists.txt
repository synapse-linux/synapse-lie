# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_glm53 LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
if(LIE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
add_compile_options(-Wall -Wextra -Wpedantic -Werror -fno-common)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_library(lie_glm53 STATIC
  "${LIE_ROOT}/src/gguf.c"
  "${LIE_ROOT}/src/models/glm53.c"
  "${LIE_ROOT}/src/state_layout.c")
target_include_directories(lie_glm53 PUBLIC "${LIE_ROOT}/include")
add_executable(synapse-lie-glm53-inspect "${LIE_ROOT}/tools/glm53_inspect.c")
target_link_libraries(synapse-lie-glm53-inspect PRIVATE lie_glm53)
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(test_gguf "${LIE_ROOT}/tests/gguf.c")
  target_link_libraries(test_gguf PRIVATE lie_glm53)
  add_test(NAME glm53_gguf_parser COMMAND test_gguf)
  add_executable(test_glm53_fixture "${LIE_ROOT}/tests/glm53_fixture.c")
  target_link_libraries(test_glm53_fixture PRIVATE lie_glm53)
  add_test(NAME glm53_binding_state COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_fixture_test.py" "$<TARGET_FILE:test_glm53_fixture>"
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
  set_tests_properties(glm53_gguf_parser glm53_binding_state PROPERTIES TIMEOUT 120)
endif()
