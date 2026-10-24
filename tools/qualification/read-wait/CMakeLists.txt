# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_read_wait_qualification LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_RW_SANITIZERS "Use host ASan/UBSan in the private collector" OFF)
find_package(PkgConfig REQUIRED)
pkg_check_modules(BPF REQUIRED IMPORTED_TARGET libbpf)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(BPF_CLANG clang REQUIRED)
add_executable(read-wait-capture ../read-wait-capture.c)
target_compile_options(read-wait-capture PRIVATE -Wall -Wextra -Werror -Wpedantic)
target_link_libraries(read-wait-capture PRIVATE PkgConfig::BPF)
if(LIE_RW_SANITIZERS)
  target_compile_options(read-wait-capture PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(read-wait-capture PRIVATE -fsanitize=address,undefined)
endif()
add_custom_command(OUTPUT read-wait-probe.bpf.o
  COMMAND "${BPF_CLANG}" -target bpfel -D__BPF__ -g -O2 -Wall -Wextra -Werror
          -c "${CMAKE_CURRENT_SOURCE_DIR}/../read-wait-probe.bpf.c" -o read-wait-probe.bpf.o
  DEPENDS ../read-wait-probe.bpf.c ../read-wait-wire.h VERBATIM)
add_custom_target(read-wait-bpf ALL DEPENDS read-wait-probe.bpf.o)
enable_testing()
add_test(NAME read_wait_collector COMMAND read-wait-capture --self-test)
add_test(NAME read_wait_cli COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/../test-read-wait.py" --helper $<TARGET_FILE:read-wait-capture>)
add_test(NAME read_wait_decoder COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/../test-read-wait.py")
set_tests_properties(read_wait_collector read_wait_cli read_wait_decoder PROPERTIES TIMEOUT 30)
