# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q2_panel_owner LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Threads REQUIRED)
enable_testing()
add_test(NAME q2-panel-owner-shared-build-contract COMMAND ${CMAKE_COMMAND}
  -DLIE_ROOT=${LIE_ROOT}
  -P "${LIE_ROOT}/tests/qwen_q2_panel_owner_build_contract.cmake")
foreach(mode normal sanitized)
  add_executable(q2-panel-owner-${mode}
    "${LIE_ROOT}/tests/test_qwen_q2_panel_owner.c"
    "${LIE_ROOT}/src/models/qwen_q2_panel_owner.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_owner.c"
    "${LIE_ROOT}/src/models/qwen_routed.c"
    "${LIE_ROOT}/src/gpu_resources.c")
  target_include_directories(q2-panel-owner-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q2-panel-owner-${mode} PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG)
  target_link_libraries(q2-panel-owner-${mode} PRIVATE Threads::Threads)
  if(mode STREQUAL "sanitized")
    target_compile_options(q2-panel-owner-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(q2-panel-owner-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME q2-panel-owner-${mode} COMMAND q2-panel-owner-${mode})
  set_tests_properties(q2-panel-owner-${mode} PROPERTIES TIMEOUT 30
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
# Unchanged pre-existing owner contracts exercise the affected resource root.
foreach(mode normal sanitized)
  foreach(contract q8-planar-owner gpu-resources)
    if(contract STREQUAL "q8-planar-owner")
      set(sources "${LIE_ROOT}/tests/test_qwen_q8_planar_owner.c"
        "${LIE_ROOT}/src/models/qwen_q8_planar_owner.c"
        "${LIE_ROOT}/src/models/qwen_q8_planar.c")
    else()
      set(sources "${LIE_ROOT}/tests/test_gpu_resources.cpp"
        "${LIE_ROOT}/src/gpu_execution_resources.c"
        "${LIE_ROOT}/src/gpu_scratch.c" "${LIE_ROOT}/src/gpu_graphs.c"
        "${LIE_ROOT}/src/matrix_runtime.c")
    endif()
    add_executable(${contract}-${mode} ${sources} "${LIE_ROOT}/src/gpu_resources.c")
    target_include_directories(${contract}-${mode} PRIVATE
      "${LIE_ROOT}/include" "${LIE_ROOT}/tests/fake_retirement_sdk" "${LIE_ROOT}/tests")
    target_compile_options(${contract}-${mode} PRIVATE -Wall -Wextra -Werror -UNDEBUG)
    target_link_libraries(${contract}-${mode} PRIVATE Threads::Threads)
    if(mode STREQUAL "sanitized")
      target_compile_options(${contract}-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${contract}-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${contract}-${mode} COMMAND ${contract}-${mode})
    set_tests_properties(${contract}-${mode} PROPERTIES TIMEOUT 30
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
