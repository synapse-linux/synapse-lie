# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_gdn_output_trace_host C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan/default LSan" OFF)
add_executable(gdn-output-trace
 "${REPO}/tools/qualification/test-gdn-output-trace.c"
 "${REPO}/tools/qualification/gdn_output_trace.c"
 "${REPO}/tools/qualification/gdn_output_wrap.c")
target_include_directories(gdn-output-trace PRIVATE "${REPO}/include")
target_compile_options(gdn-output-trace PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
if(LIE_SANITIZERS)
 target_compile_options(gdn-output-trace PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
 target_link_options(gdn-output-trace PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME gdn-output-trace COMMAND gdn-output-trace)
set_tests_properties(gdn-output-trace PROPERTIES TIMEOUT 60)
