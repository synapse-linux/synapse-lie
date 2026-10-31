# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q2_panel_model LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Threads REQUIRED)
enable_testing()
foreach(mode normal sanitized)
  add_executable(q2-panel-model-${mode}
    "${LIE_ROOT}/tests/test_qwen_q2_panel_model.cpp"
    "${LIE_ROOT}/src/models/qwen_q2_panel_model.c"
    "${LIE_ROOT}/src/models/qwen_q2_panel_owner.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_owner.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_budget.c"
    "${LIE_ROOT}/src/memory_live.c"
    "${LIE_ROOT}/src/models/qwen_routed.c"
    "${LIE_ROOT}/src/gpu_resources.c")
  target_include_directories(q2-panel-model-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q2-panel-model-${mode} PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG)
  target_link_libraries(q2-panel-model-${mode} PRIVATE Threads::Threads m)
  if(mode STREQUAL "sanitized")
    target_compile_options(q2-panel-model-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(q2-panel-model-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME q2-panel-model-${mode} COMMAND q2-panel-model-${mode})
  set_tests_properties(q2-panel-model-${mode} PROPERTIES TIMEOUT 30
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
