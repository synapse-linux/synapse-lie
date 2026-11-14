# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_trace_replay_checks LANGUAGES C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "Sanitize the native C17 replay/writer lifetime fixture" OFF)
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(numerical "${REPO}/src/sampling.c" "${REPO}/src/sampling_distribution.c" "${REPO}/src/dry.c")
add_library(sampling-trace-replay SHARED "${REPO}/tools/qualification/sampling_trace_replay.c" ${numerical})
add_executable(trace-replay-contract "${REPO}/tests/test_sampling_trace_replay.c"
  "${REPO}/tools/qualification/sampling_trace_replay.c" ${numerical} "${REPO}/src/sampling_trace.c")
foreach(target IN ITEMS sampling-trace-replay trace-replay-contract)
  target_include_directories(${target} PRIVATE "${REPO}/include" "${REPO}/tools/qualification")
  target_compile_definitions(${target} PRIVATE _POSIX_C_SOURCE=200809L)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  target_link_libraries(${target} PRIVATE Threads::Threads m)
endforeach()
if(LIE_SANITIZERS)
  # Loading an ASan DSO into an unsanitized Python interpreter is unsupported.
  # Sanitize the complete native replay/numerical/writer fixture instead.
  # The Python/ctypes transport uses the explicitly unsanitized HOST DSO.
  target_compile_options(trace-replay-contract PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(trace-replay-contract PRIVATE -fsanitize=address,undefined)
endif()
include(CTest)
add_test(NAME trace-replay-native-law-and-lifetime COMMAND trace-replay-contract)
add_test(NAME trace-replay-wire-and-binding COMMAND "${Python3_EXECUTABLE}" -B
  "${REPO}/tests/test_sampling_trace_replay.py" $<TARGET_FILE:trace-replay-contract>
  $<TARGET_FILE:sampling-trace-replay>)
add_test(NAME trace-physical-witness-and-final-io COMMAND "${Python3_EXECUTABLE}" -B
  "${REPO}/tests/test_sampling_trace_witness.py" $<TARGET_FILE:trace-replay-contract>)
set_tests_properties(trace-replay-native-law-and-lifetime trace-replay-wire-and-binding
  trace-physical-witness-and-final-io PROPERTIES TIMEOUT 90)
