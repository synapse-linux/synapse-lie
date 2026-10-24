# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_read_wait_qualification LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_RW_SANITIZERS "Use host ASan/UBSan in the private collector" OFF)
option(LIE_RW_FUNCTION_HOOK "Use owned x86-64 syscall function probes instead of syscall tracepoints" OFF)
if(LIE_RW_FUNCTION_HOOK AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "The qualified syscall function boundary requires x86-64")
endif()
find_package(PkgConfig REQUIRED)
pkg_check_modules(BPF REQUIRED IMPORTED_TARGET libbpf)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(BPF_CLANG clang REQUIRED)
add_executable(read-wait-capture ../read-wait-capture.c)
target_compile_options(read-wait-capture PRIVATE -Wall -Wextra -Werror -Wpedantic)
target_link_libraries(read-wait-capture PRIVATE PkgConfig::BPF)
if(LIE_RW_FUNCTION_HOOK)
  target_compile_definitions(read-wait-capture PRIVATE LIE_RW_FUNCTION_HOOK=1)
  set(RW_BPF_DEFINITIONS -DLIE_RW_FUNCTION_HOOK=1)
endif()
find_package(Threads REQUIRED)
add_executable(row-service-fixture ../row-service-probe.c ../test-row-service-probe.c
  ../../../src/weight_decode.c)
target_include_directories(row-service-fixture PRIVATE ../../../include)
target_compile_options(row-service-fixture PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG)
target_link_libraries(row-service-fixture PRIVATE Threads::Threads)
if(LIE_RW_SANITIZERS)
  foreach(target read-wait-capture row-service-fixture)
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endforeach()
endif()
add_custom_command(OUTPUT read-wait-probe.bpf.o
  COMMAND "${BPF_CLANG}" -target bpfel -D__BPF__ -g -O2 -Wall -Wextra -Werror
          ${RW_BPF_DEFINITIONS}
          -c "${CMAKE_CURRENT_SOURCE_DIR}/../read-wait-probe.bpf.c" -o read-wait-probe.bpf.o
  DEPENDS ../read-wait-probe.bpf.c ../read-wait-wire.h VERBATIM)
add_custom_target(read-wait-bpf ALL DEPENDS read-wait-probe.bpf.o)
enable_testing()
add_test(NAME read_wait_collector COMMAND read-wait-capture --self-test)
add_test(NAME read_wait_cli COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/../test-read-wait.py" --helper $<TARGET_FILE:read-wait-capture>)
add_test(NAME read_wait_decoder COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/../test-read-wait.py")
add_test(NAME row_service_identity COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/../test-row-service-records.py" $<TARGET_FILE:row-service-fixture>)
add_test(NAME kernel_symbol_ranges COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/../test-kernel-symbol-ranges.py")
set_tests_properties(read_wait_collector read_wait_cli read_wait_decoder row_service_identity kernel_symbol_ranges PROPERTIES TIMEOUT 30)
