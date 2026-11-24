# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_ssm_projection_trace_checks LANGUAGES C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan complete HOST copy/lifetime fixture" OFF)
add_executable(ssm-projection-trace-contract
  "${REPO}/tools/qualification/test-ssm-projection-trace.c"
  "${REPO}/tools/qualification/ssm_projection_trace.c"
  "${REPO}/tools/qualification/ssm_projection_wrap.c")
target_include_directories(ssm-projection-trace-contract PRIVATE "${REPO}/include")
target_compile_options(ssm-projection-trace-contract PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
if(LIE_SANITIZERS)
  target_compile_options(ssm-projection-trace-contract PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(ssm-projection-trace-contract PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME ssm-projection-passive-copy-lifetime COMMAND ssm-projection-trace-contract)
set_tests_properties(ssm-projection-passive-copy-lifetime PROPERTIES TIMEOUT 60)
