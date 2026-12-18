# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_page_observer C)
enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(clock "${CMAKE_CURRENT_SOURCE_DIR}/../row_clock")
add_subdirectory("${clock}" control)
add_custom_command(OUTPUT pages-reader.c
    COMMAND ${CMAKE_COMMAND} -E rm -f pages-reader.c
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/instrument.py"
        "${root}/src/row_reader.c" pages-reader.c
    DEPENDS instrument.py pages.inc "${clock}/clock.inc" "${clock}/instrument.py"
        "${root}/src/row_reader.c" VERBATIM)
add_executable(pages "${clock}/fixture.c" pages-reader.c "${root}/src/weight_decode.c")
target_include_directories(pages PRIVATE "${root}/include")
target_link_libraries(pages PRIVATE Threads::Threads m)
target_compile_options(pages PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic -Werror)
set_target_properties(pages PROPERTIES C_STANDARD 17 C_EXTENSIONS OFF)
if(CLOCK_SANITIZE)
    target_compile_options(pages PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(pages PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME pages-records COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check_fixture.py" $<TARGET_FILE:row-clock> $<TARGET_FILE:pages>)
