# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_balanced_delivery_host LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT EXISTS "${LIE_PROSPECTIVE}/source-proof.json")
  message(FATAL_ERROR "Prospective source preparation is required")
endif()
include(CTest)
foreach(mode IN ITEMS plain sanitized)
  foreach(kind IN ITEMS parent automatic diagnostic)
    set(name "hc-balanced-delivery-${kind}-${mode}")
    add_executable(${name} "${LIE_PROSPECTIVE}/prospective-entry-test.cpp"
      "${LIE_ROOT}/src/models/qwen_hc.c")
    target_include_directories(${name} PRIVATE "${LIE_ROOT}/include" "${LIE_PROSPECTIVE}")
    target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror
      -ffunction-sections -fdata-sections)
    target_link_options(${name} PRIVATE -Wl,--gc-sections)
    target_link_libraries(${name} PRIVATE m)
    set(normal 0)
    set(diagnostic 0)
    if(kind STREQUAL "automatic")
      set(normal 1)
    elseif(kind STREQUAL "diagnostic")
      set(diagnostic 1)
    endif()
    target_compile_definitions(${name} PRIVATE LIE_QWEN_HC_REGISTER_EVEN_ENABLED=1
      LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=1
      LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC=0
      LIE_QWEN_HC_MOE_BALANCED_ENABLED=${normal}
      LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=${diagnostic})
    if(mode STREQUAL "sanitized")
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    foreach(setting IN ITEMS unset 0 1 invalid empty)
      if(setting STREQUAL unset)
        set(environment --unset=LIE_DIAG_HC_MOE_BALANCED)
      elseif(setting STREQUAL empty)
        set(environment "LIE_DIAG_HC_MOE_BALANCED=")
      else()
        set(environment "LIE_DIAG_HC_MOE_BALANCED=${setting}")
      endif()
      add_test(NAME ${name}-${setting} COMMAND "${CMAKE_COMMAND}" -E env
        LIE_DIAG_HC_MOE_ISSUE_FENCE=0 ${environment} "$<TARGET_FILE:${name}>")
      set_tests_properties(${name}-${setting} PROPERTIES TIMEOUT 60
        ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
    endforeach()
  endforeach()
endforeach()
add_test(NAME hc-balanced-delivery-build-policy COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DPROSPECTIVE=${LIE_PROSPECTIVE}"
  "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/policy"
  -P "${CMAKE_CURRENT_LIST_DIR}/policy.cmake")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME hc-balanced-delivery-conflicts COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/conflicts.py" "${CMAKE_CXX_COMPILER}"
  "${LIE_ROOT}" "${LIE_PROSPECTIVE}" "${CMAKE_CURRENT_BINARY_DIR}/conflicts.json")
set_tests_properties(hc-balanced-delivery-build-policy hc-balanced-delivery-conflicts PROPERTIES TIMEOUT 120)
