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
add_library(lie_row_backing STATIC "${ROOT}/src/row_backing.c" "${ROOT}/src/artifact_sha256.c")
target_include_directories(lie_row_backing PUBLIC "${ROOT}/include" PRIVATE "${ROOT}/src")
add_library(lie_row_reader STATIC "${ROOT}/src/row_reader.c" "${ROOT}/src/weight_decode.c")
target_include_directories(lie_row_reader PUBLIC "${ROOT}/include")
target_compile_definitions(lie_row_reader PRIVATE LIE_ROW_RANDOM_ACCESS=0)
target_link_libraries(lie_row_reader PUBLIC Threads::Threads)
add_library(lie_qwen_ngram STATIC "${ROOT}/src/models/qwen_row_storage.c"
    "${ROOT}/src/models/qwen_row_backing.c")
target_include_directories(lie_qwen_ngram PUBLIC "${ROOT}/include")
target_link_libraries(lie_qwen_ngram PUBLIC lie_row_reader lie_row_backing)
set(LIE_ROW_STORAGE_SOURCE_ROOT "${ROOT}")
include("${ROOT}/cmake/qwen-row-storage-tests.cmake")
foreach(target lie_row_backing lie_row_reader lie_qwen_ngram)
    target_compile_options(${target} PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror
        -fno-fast-math -ffp-contract=off -UNDEBUG)
endforeach()
if(LIE_SANITIZERS)
    foreach(target lie_row_backing lie_row_reader lie_qwen_ngram test-qwen-row-storage)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endforeach()
endif()
foreach(case exact off invalid-flag fd-leading-zero fd-overflow wrong-source
        wrong-backing stale-time writable-mode writable-fd alias truncated format
        geometry invalid-ABI offset range closed-fd extra-metadata)
    add_test(NAME backing-${case} COMMAND test-row-backing ${case})
endforeach()
add_executable(test-row-backing-auto test-auto.c "${ROOT}/src/models/qwen_row_backing.c"
    "${ROOT}/src/row_backing.c" "${ROOT}/src/artifact_sha256.c")
target_include_directories(test-row-backing-auto PRIVATE "${ROOT}/src" "${ROOT}/include")
target_compile_options(test-row-backing-auto PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_options(test-row-backing-auto PRIVATE -Wl,--wrap=lie_backing_open,--wrap=ioctl,--wrap=close,--wrap=getenv)
if(LIE_SANITIZERS)
    target_compile_options(test-row-backing-auto PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(test-row-backing-auto PRIVATE -fsanitize=address,undefined)
endif()
foreach(case exact reuse home suffix unknown-target wrong-format wrong-rows wrong-width
        direct bad-abi unencoded map-error later-extent relative-base unsafe-directory
        symlink-directory cache-busy cache-limit cache-stale cache-io cache-deadline
        directory-close final-close occupied-result)
    add_test(NAME backing-auto-${case} COMMAND test-row-backing-auto ${case})
endforeach()
add_executable(test-row-backing-cache test-cache.c "${ROOT}/src/row_backing.c" "${ROOT}/src/artifact_sha256.c")
target_include_directories(test-row-backing-cache PRIVATE "${ROOT}/src" "${ROOT}/include")
target_compile_options(test-row-backing-cache PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_options(test-row-backing-cache PRIVATE -Wl,--wrap=pread,--wrap=pwrite,--wrap=clock_gettime,--wrap=close)
if(LIE_SANITIZERS)
    target_compile_options(test-row-backing-cache PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(test-row-backing-cache PRIVATE -fsanitize=address,undefined)
endif()
foreach(case exact short-io read-eintr write-eintr stale-source damaged-data
        damaged-receipt incomplete symlink-data busy-builder over-budget disk-floor
        bad-range writable-source nonprivate-directory deadline lookup-miss
        corrupt-copy mutating-source read-eof write-zero deadline-mid-copy
        occupied-result close-fail reuse-close-fail)
    add_test(NAME backing-cache-${case} COMMAND test-row-backing-cache ${case})
endforeach()
