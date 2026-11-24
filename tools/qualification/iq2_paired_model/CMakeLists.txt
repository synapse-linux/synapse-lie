# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_iq2_paired_model_host LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS paired wide narrow feature feature_context)
    if(kind STREQUAL "paired")
      set(source tests/test_qwen_iq2_paired_wave.c)
    elseif(kind STREQUAL "wide")
      set(source tests/test_qwen_iq2_commit.c)
    elseif(kind STREQUAL "narrow")
      set(source tests/test_qwen_iq2_narrow_commit.c)
    elseif(kind STREQUAL "feature")
      set(source tests/test_qwen_iq2_feature_wide.c)
    else()
      set(source tests/test_qwen_iq2_feature_context.c)
    endif()
    set(name iq2_paired_model_${kind}_${mode})
    add_executable(${name} "${LIE_ROOT}/${source}"
      "${LIE_ROOT}/src/models/qwen_iq2_commit.c"
      "${LIE_ROOT}/src/models/qwen_routed.c")
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(${name} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
    if(mode STREQUAL "sanitized")
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
endforeach()
foreach(kind IN ITEMS paired_wave commit narrow_commit feature_wide feature_context)
  add_test(NAME iq2_model_${kind}_source COMMAND "${CMAKE_COMMAND}"
    -DREPOSITORY=${LIE_ROOT} -DHC_MOE_SIGNATURE=native
    -DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/model-${kind}.cpp
    -DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/model-${kind}.hpp
    -P "${LIE_ROOT}/tests/qwen_iq2_${kind}_recipe.cmake")
  set_tests_properties(iq2_model_${kind}_source PROPERTIES TIMEOUT 180)
endforeach()
# This contract composes normal/stale-cache/private variants and rejection
# controls. They are sequential source checks, never model or GPU workloads.
set_tests_properties(iq2_model_feature_wide_source PROPERTIES TIMEOUT 600)
