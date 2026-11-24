# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_combine_trace_host C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan/default LSan" OFF)
add_executable(hc-combine-trace
 "${REPO}/tools/qualification/test-hc-combine-trace.c"
 "${REPO}/tools/qualification/hc_combine_trace.c"
 "${REPO}/tools/qualification/hc_combine_wrap.c")
target_include_directories(hc-combine-trace PRIVATE "${REPO}/include")
target_compile_options(hc-combine-trace PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
if(LIE_SANITIZERS)
 target_compile_options(hc-combine-trace PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
 target_link_options(hc-combine-trace PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME hc-combine-trace COMMAND hc-combine-trace)
set_tests_properties(hc-combine-trace PROPERTIES TIMEOUT 60)
