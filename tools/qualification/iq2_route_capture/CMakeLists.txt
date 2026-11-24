# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_iq2_route_capture LANGUAGES C)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS test replay wrap)
    if(kind STREQUAL "test")
      set(source test-qwen-route-capture.c)
    elseif(kind STREQUAL "replay")
      set(source qwen-route-replay.c)
    else()
      set(source test-qwen-route-wrap.c)
    endif()
    set(name route_capture_${kind}_${mode})
    add_executable(${name} "${ROOT}/tools/qualification/${source}"
      "${ROOT}/tools/qualification/qwen-route-capture.c"
      "${ROOT}/src/models/qwen_route.c")
    target_include_directories(${name} PRIVATE "${ROOT}/include"
      "${ROOT}/tools/qualification")
    target_compile_options(${name} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
    if(kind STREQUAL "wrap")
      target_sources(${name} PRIVATE "${ROOT}/tools/qualification/qwen-route-capture-wrap.c")
      target_link_options(${name} PRIVATE -Wl,--wrap=lie_qwen_route_prepare)
    endif()
    if(mode STREQUAL "sanitized")
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    if(kind STREQUAL "test")
      add_test(NAME ${name} COMMAND ${name})
    endif()
  endforeach()
endforeach()
foreach(mode IN ITEMS normal sanitized)
  add_test(NAME route_capture_independent_${mode}
    COMMAND "${Python3_EXECUTABLE}" -B
      "${ROOT}/tools/qualification/test-qwen-route-capture.py"
      "$<TARGET_FILE:route_capture_replay_${mode}>"
      "$<TARGET_FILE:route_capture_wrap_${mode}>")
endforeach()
