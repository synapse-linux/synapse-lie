# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_reader_walk C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_subdirectory("../prefill" prefill)
set(probes "${ROOT}/tools/qualification/qwen-mtp-confidence")
add_custom_command(OUTPUT reader.c fixture.c owner.c
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" .
    DEPENDS generate.py walk.inc owner.inc ../prefill/instrument.py ../prefill/reuse.inc
        "${probes}/row_clock/fixture.c" "${probes}/row_pages/pages.inc"
        "${probes}/seed_peers/decode-waits.c" "${ROOT}/src/row_reader.c" VERBATIM)
add_executable(walk-test reader.c fixture.c "${ROOT}/src/weight_decode.c")
target_compile_options(walk-test PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_libraries(walk-test PRIVATE lie_row_backing Threads::Threads m)
if(LIE_SANITIZERS)
    target_compile_options(walk-test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(walk-test PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME walk-boundaries COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" $<TARGET_FILE:walk-test>)
