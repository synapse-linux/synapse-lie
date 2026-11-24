# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_moe_input_trace_host C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan/default LSan" OFF)
add_executable(moe-input-trace
 "${REPO}/tools/qualification/test-moe-input-trace.c"
 "${REPO}/tools/qualification/moe_input_trace.c"
 "${REPO}/tools/qualification/moe_input_wrap.c")
target_include_directories(moe-input-trace PRIVATE "${REPO}/include")
target_compile_options(moe-input-trace PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
if(LIE_SANITIZERS)
 target_compile_options(moe-input-trace PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
 target_link_options(moe-input-trace PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME moe-input-trace COMMAND moe-input-trace)
set_tests_properties(moe-input-trace PROPERTIES TIMEOUT 60)
