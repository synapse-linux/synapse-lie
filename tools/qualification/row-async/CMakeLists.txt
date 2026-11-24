# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_row_async_qualification LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_ROW_ASYNC_SANITIZERS "ASan/UBSan for private CPU qualification" OFF)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
find_package(Threads REQUIRED)
add_executable(test-row-async ../test-row-async.c
  "${ROOT}/src/row_async_batch.c" "${ROOT}/src/row_reader.c" "${ROOT}/src/weight_decode.c")
target_include_directories(test-row-async PRIVATE "${ROOT}/include" "${ROOT}/src")
target_compile_definitions(test-row-async PRIVATE LIE_ROW_ASYNC_BATCH_DIAGNOSTIC=1)
target_compile_options(test-row-async PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
  -fno-fast-math -ffp-contract=off)
target_link_libraries(test-row-async PRIVATE Threads::Threads)
target_link_options(test-row-async PRIVATE -Wl,--wrap=syscall,--wrap=mmap,--wrap=munmap,--wrap=close)
if(LIE_ROW_ASYNC_SANITIZERS)
  target_compile_options(test-row-async PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(test-row-async PRIVATE -fsanitize=address,undefined)
endif()
enable_testing()
foreach(case IN ITEMS exact partial short interrupt eof bad-fd setup-failure worker-failure
    budget poison close-retry cache native-fallback format-fallback small cancel reader-budget reader-create-failure)
  add_test(NAME row_async_${case} COMMAND test-row-async "${case}")
  set_tests_properties(row_async_${case} PROPERTIES TIMEOUT 30)
endforeach()
# Real-kernel tests deliberately fail rather than report a skip as qualification.
# A sandbox refusal is retained; the same bounded test may be run unsandboxed.
add_test(NAME row_async_kernel COMMAND test-row-async kernel)
add_test(NAME row_async_reader_kernel COMMAND test-row-async reader-kernel)
add_test(NAME row_async_kernel_eof COMMAND test-row-async kernel-eof)
add_test(NAME row_async_kernel_poison COMMAND test-row-async kernel-poison)
set_tests_properties(row_async_kernel row_async_reader_kernel row_async_kernel_eof row_async_kernel_poison PROPERTIES TIMEOUT 30)
