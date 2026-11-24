# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(lie_initial_target_review_HOST LANGUAGES C)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
option(LIE_FIXTURE_SANITIZERS "Use native ASan/UBSan/default LSan for HOST fixture" OFF)
get_filename_component(LIE_SOURCE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_executable(initial-target-HOST-fixture fixture.c "${LIE_SOURCE_ROOT}/src/sampling_trace.c")
target_include_directories(initial-target-HOST-fixture PRIVATE "${LIE_SOURCE_ROOT}/include")
target_compile_features(initial-target-HOST-fixture PRIVATE c_std_17)
target_compile_options(initial-target-HOST-fixture PRIVATE -Wall -Wextra -Werror -UNDEBUG)
target_link_libraries(initial-target-HOST-fixture PRIVATE Threads::Threads)
if(LIE_FIXTURE_SANITIZERS)
    target_compile_options(initial-target-HOST-fixture PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(initial-target-HOST-fixture PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME initial-target-data-contract-HOST
    COMMAND "${Python3_EXECUTABLE}" -B "${LIE_SOURCE_ROOT}/tests/test_initial_target_review.py"
            "$<TARGET_FILE:initial-target-HOST-fixture>")
set_tests_properties(initial-target-data-contract-HOST PROPERTIES
    TIMEOUT 120 LABELS "host;synthetic;not-inference")
