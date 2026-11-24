# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_attention_mask_observer_checks LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
include(CTest)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
foreach(mode IN ITEMS normal sanitized)
  add_executable(attention_observer_${mode}
    ../test-attention-mask-observer.cpp ../attention-mask-observer.c
    ../attention-mask-observer-main.c ../attention-mask-observer-hip.cpp
    ../attention-mask-union-plan.c)
  target_include_directories(attention_observer_${mode} PRIVATE
    "${LIE_ROOT}/include" /opt/rocm/include)
  target_compile_definitions(attention_observer_${mode} PRIVATE __HIP_PLATFORM_AMD__)
  target_compile_options(attention_observer_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(attention_observer_${mode} PRIVATE Threads::Threads)
  if(mode STREQUAL "sanitized")
    target_compile_options(attention_observer_${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(attention_observer_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME attention_observer_${mode} COMMAND attention_observer_${mode})
  set_tests_properties(attention_observer_${mode} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME attention_observer_archive_oracle COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-attention-mask-observer-review.py"
  "$<TARGET_FILE:attention_observer_normal>")
