# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_iq2_feature_wave_output_ownership LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(iq2-wave-output-${mode} ../test-iq2-feature-wave-output.c)
  target_compile_options(iq2-wave-output-${mode} PRIVATE
    -Wall -Wextra -Werror -UNDEBUG)
  if(mode STREQUAL "sanitized")
    target_compile_options(iq2-wave-output-${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(iq2-wave-output-${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME iq2-wave-output-${mode} COMMAND iq2-wave-output-${mode})
endforeach()
