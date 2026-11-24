# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_gdn_state_trace_host C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan/default LSan" OFF)
add_executable(gdn-state-trace
 "${REPO}/tools/qualification/test-gdn-state-trace.c"
 "${REPO}/tools/qualification/gdn_state_trace.c"
 "${REPO}/tools/qualification/gdn_state_wrap.c")
target_include_directories(gdn-state-trace PRIVATE "${REPO}/include")
target_compile_options(gdn-state-trace PRIVATE -Wall -Wextra -Wpedantic -Werror -Wno-misleading-indentation -UNDEBUG)
if(LIE_SANITIZERS)
 target_compile_options(gdn-state-trace PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
 target_link_options(gdn-state-trace PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME gdn-state-trace COMMAND gdn-state-trace)
set_tests_properties(gdn-state-trace PROPERTIES TIMEOUT 60)
