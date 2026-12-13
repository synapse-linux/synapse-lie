# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_pp_reuse C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_subdirectory(.. original)
add_custom_command(OUTPUT trial.c
    COMMAND ${CMAKE_COMMAND} -E rm -f trial.c
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/instrument.py"
        "${ROOT}/src/row_reader.c" trial.c
    DEPENDS instrument.py reuse.inc "${ROOT}/src/row_reader.c" VERBATIM)
add_executable(test-pp-reuse fixture.c trial.c "${ROOT}/src/weight_decode.c")
target_compile_definitions(test-pp-reuse PRIVATE G01_SMALL_FIXTURE=1)
target_compile_options(test-pp-reuse PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_libraries(test-pp-reuse PRIVATE lie_row_backing Threads::Threads m)
target_link_options(test-pp-reuse PRIVATE -Wl,--wrap=mincore,--wrap=pread)
if(LIE_SANITIZERS)
    target_compile_options(test-pp-reuse PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(test-pp-reuse PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME pp-reuse COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" $<TARGET_FILE:test-pp-reuse>)
