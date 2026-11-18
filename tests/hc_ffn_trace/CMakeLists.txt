# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_ffn_trace_host C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan/default LSan" OFF)
add_executable(hc-ffn-trace
 "${REPO}/tools/qualification/test-hc-ffn-trace.c"
 "${REPO}/tools/qualification/hc_ffn_trace.c"
 "${REPO}/tools/qualification/hc_ffn_wrap.c"
 "${REPO}/tools/qualification/hc_combine_trace.c")
target_include_directories(hc-ffn-trace PRIVATE "${REPO}/include")
target_compile_options(hc-ffn-trace PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
if(LIE_SANITIZERS)
 target_compile_options(hc-ffn-trace PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
 target_link_options(hc-ffn-trace PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME hc-ffn-trace COMMAND hc-ffn-trace)
set_tests_properties(hc-ffn-trace PROPERTIES TIMEOUT 60)
