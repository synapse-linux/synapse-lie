# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_ple_startup C)
enable_testing()
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indices.inc" "
#define PROMPT_PAGES 2
#define PLE_START 4096u
#define PLE_END 16384u
static const uint32_t indices[] = {1, 3, 0, 2};
")
add_executable(startup fixture.c "${root}/src/models/qwen_model_construction.c")
target_include_directories(startup PRIVATE "${root}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(startup PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
set_target_properties(startup PROPERTIES C_STANDARD 17 C_EXTENSIONS OFF)
option(STARTUP_SANITIZE "Instrument the CPU-only fixture" OFF)
if(STARTUP_SANITIZE)
    target_compile_options(startup PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(startup PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME preserved-stage-order-and-counters COMMAND startup)
