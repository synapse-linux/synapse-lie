# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_hold C)
enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_custom_command(OUTPUT trial-reader.c
    COMMAND ${CMAKE_COMMAND} -E rm -f trial-reader.c
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/generate.py"
        "${root}/src/row_reader.c" trial-reader.c
    DEPENDS generate.py ../primary_hint/generate.py ../primary_hint/observe.inc
        ../primary_cold/generate.py ../row_clock/instrument.py ../row_clock/clock.inc
        ../../row-backing/cold/private.inc "${root}/src/row_reader.c" VERBATIM)
add_executable(hold-reader ../primary_hint/fixture.c trial-reader.c "${root}/src/weight_decode.c")
target_include_directories(hold-reader PRIVATE "${root}/include")
target_link_libraries(hold-reader PRIVATE Threads::Threads m)
target_compile_definitions(hold-reader PRIVATE G01_SMALL_FIXTURE)
target_compile_options(hold-reader PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic -Werror)
set_target_properties(hold-reader PROPERTIES C_STANDARD 17 C_EXTENSIONS OFF)
option(CLOCK_SANITIZE "Instrument the CPU-only fixture" OFF)
if(CLOCK_SANITIZE)
    target_compile_options(hold-reader PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(hold-reader PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME hold-and-handoff COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" $<TARGET_FILE:hold-reader>)
