# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(g01_qwen_context_pages C)
enable_testing()
find_path(HIP_INCLUDE_DIR hip/hip_runtime_api.h REQUIRED)
add_executable(pages_fixture pages_fixture.c)
add_test(NAME pages-lifetime-and-corruption COMMAND pages_fixture)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_custom_command(OUTPUT owner.inc
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/context/generate.py" .
    DEPENDS context/generate.py "${ROOT}/src/gpu_resources.c" VERBATIM)
add_executable(context_fixture context/context.c context/fixture.c owner.inc)
target_include_directories(context_fixture PRIVATE "${ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(context_fixture PRIVATE Threads::Threads)
add_test(NAME pages-resource-owner COMMAND context_fixture)

set(probe "${CMAKE_CURRENT_SOURCE_DIR}/context/horizon")
add_custom_command(OUTPUT sized/sized.c sized/owner.inc sized/sized_fixture.c
    COMMAND "${Python3_EXECUTABLE}" -B "${probe}/generate.py" sized
    DEPENDS "${probe}/generate.py" context/generate.py context/context.c context/fixture.c
            "${ROOT}/src/gpu_resources.c" VERBATIM)
add_custom_target(sized_sources DEPENDS sized/sized.c sized/owner.inc sized/sized_fixture.c)
foreach(scale 1 2)
    add_executable(sized_${scale} sized/sized.c sized/sized_fixture.c)
    add_dependencies(sized_${scale} sized_sources)
    target_compile_definitions(sized_${scale} PRIVATE SCALE=${scale})
    add_test(NAME bounded-context-${scale} COMMAND sized_${scale})
endforeach()
add_executable(acquisition_scope "${probe}/scope.c" "${probe}/scope_fixture.c")
add_test(NAME isolation-between-concurrent-owners COMMAND acquisition_scope)
foreach(target sized_1 sized_2 acquisition_scope)
    target_include_directories(${target} PRIVATE "${ROOT}/include" "${ROOT}/src" "${probe}" context)
    target_link_libraries(${target} PRIVATE Threads::Threads)
endforeach()

option(PAGES_SANITIZE "Instrument the CPU-only fixtures" OFF)
foreach(target pages_fixture context_fixture sized_1 sized_2 acquisition_scope)
    target_include_directories(${target} SYSTEM PRIVATE "${HIP_INCLUDE_DIR}")
    target_compile_definitions(${target} PRIVATE __HIP_PLATFORM_AMD__)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
    set_target_properties(${target} PROPERTIES C_STANDARD 17 C_EXTENSIONS OFF)
    if(PAGES_SANITIZE)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endforeach()
