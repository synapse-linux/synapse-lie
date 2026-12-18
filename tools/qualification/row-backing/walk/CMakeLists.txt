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
set(survey "${CMAKE_CURRENT_SOURCE_DIR}/../residency")
set(long_sources ten/survey.c ten/fixture.c ten/owner.c)
add_custom_command(OUTPUT reader.c fixture.c owner.c survey.c ${long_sources}
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" .
    COMMAND ${Python3_EXECUTABLE} -B "${survey}/generate.py" survey.c
    COMMAND ${Python3_EXECUTABLE} -B "${survey}/generate.py" ten --bundle-frontiers 10
    DEPENDS generate.py walk.inc owner.inc ../prefill/instrument.py ../prefill/reuse.inc
        "${survey}/generate.py" "${survey}/survey.inc"
        "${probes}/row_clock/fixture.c" "${probes}/row_pages/pages.inc"
        "${probes}/seed_peers/decode-waits.c" "${ROOT}/src/row_reader.c" VERBATIM)
add_custom_target(walk-sources DEPENDS reader.c fixture.c owner.c survey.c ${long_sources})
add_executable(walk-test reader.c fixture.c "${ROOT}/src/weight_decode.c")
add_executable(walk-survey survey.c fixture.c "${ROOT}/src/weight_decode.c")
add_executable(walk-long ten/survey.c ten/fixture.c "${ROOT}/src/weight_decode.c")
foreach(target walk-test walk-survey walk-long)
    add_dependencies(${target} walk-sources)
    target_compile_options(${target} PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
    target_link_libraries(${target} PRIVATE lie_row_backing Threads::Threads m)
    if(LIE_SANITIZERS)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endforeach()
add_test(NAME walk-boundaries COMMAND ${Python3_EXECUTABLE} -B
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" $<TARGET_FILE:walk-test>)
add_test(NAME survey-four-prompts COMMAND ${Python3_EXECUTABLE} -B
    "${survey}/check.py" $<TARGET_FILE:walk-survey>)
add_test(NAME survey-ten-prompts COMMAND ${Python3_EXECUTABLE} -B
    "${survey}/check.py" $<TARGET_FILE:walk-long> 10)
