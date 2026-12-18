# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_row_clock C)
enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_custom_command(OUTPUT trial-reader.c
    COMMAND ${CMAKE_COMMAND} -E rm -f trial-reader.c
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/instrument.py"
        "${root}/src/row_reader.c" trial-reader.c
    DEPENDS instrument.py clock.inc "${root}/src/row_reader.c" VERBATIM)
add_executable(row-clock fixture.c trial-reader.c "${root}/src/weight_decode.c")
target_include_directories(row-clock PRIVATE "${root}/include")
target_link_libraries(row-clock PRIVATE Threads::Threads m)
target_compile_options(row-clock PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic -Werror)
set_target_properties(row-clock PROPERTIES C_STANDARD 17 C_EXTENSIONS OFF)
option(CLOCK_SANITIZE "Instrument the CPU-only fixture" OFF)
if(CLOCK_SANITIZE)
    target_compile_options(row-clock PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(row-clock PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME row-clock-records COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check_fixture.py" $<TARGET_FILE:row-clock>)
