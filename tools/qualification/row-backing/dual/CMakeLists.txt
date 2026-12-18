# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_dual_rows C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_subdirectory("../walk" walk)
set(probes "${ROOT}/tools/qualification/qwen-mtp-confidence")
add_custom_command(OUTPUT reader.c fixture.c owner.c
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" .
    DEPENDS generate.py dual.inc masks.inc ../walk/generate.py ../walk/walk.inc ../walk/owner.inc
        ../prefill/fixture.c ../prefill/instrument.py ../prefill/reuse.inc
        "${probes}/row_clock/fixture.c" "${probes}/row_pages/pages.inc"
        "${probes}/seed_peers/decode-waits.c" "${ROOT}/src/row_reader.c" VERBATIM)
add_executable(dual-test reader.c fixture.c "${ROOT}/src/weight_decode.c")
target_compile_definitions(dual-test PRIVATE G01_SMALL_FIXTURE=1)
target_link_options(dual-test PRIVATE -Wl,--wrap=mmap,--wrap=mincore,--wrap=pread)
target_compile_options(dual-test PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_libraries(dual-test PRIVATE lie_row_backing Threads::Threads m)
if(LIE_SANITIZERS)
    target_compile_options(dual-test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(dual-test PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME dual-rows COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" $<TARGET_FILE:dual-test>)
