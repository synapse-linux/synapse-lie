# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(lie_private_row_backing C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "Enable host ASan/UBSan checks" OFF)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
find_package(Threads REQUIRED)
add_executable(test-row-backing test.c probe.c "${ROOT}/src/row_reader.c"
    "${ROOT}/src/weight_decode.c")
target_include_directories(test-row-backing PRIVATE "${ROOT}/include")
target_link_libraries(test-row-backing PRIVATE Threads::Threads)
target_compile_options(test-row-backing PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror
    -fno-fast-math -ffp-contract=off -UNDEBUG)
target_link_options(test-row-backing PRIVATE -Wl,--wrap=lie_row_reader_create)
if(LIE_SANITIZERS)
    target_compile_options(test-row-backing PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(test-row-backing PRIVATE -fsanitize=address,undefined)
endif()
enable_testing()
foreach(case exact off invalid-flag fd-leading-zero fd-overflow wrong-source
        wrong-backing stale-time writable-mode writable-fd alias truncated format
        geometry invalid-ABI offset range closed-fd extra-metadata)
    add_test(NAME backing-${case} COMMAND test-row-backing ${case})
endforeach()
