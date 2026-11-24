# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_moe_balanced_model LANGUAGES C CXX)
# Retain all existing selector, caller, phase/context and build-policy checks.
include("${CMAKE_CURRENT_LIST_DIR}/../hc_moe_issue_fence_model/CMakeLists.txt")
foreach(mode IN ITEMS normal sanitized)
  set(name "hc-balanced-model-entry-${mode}")
  add_executable(${name} "${LIE_ROOT}/tests/test_hc_moe_model_entry.cpp"
    "${LIE_ROOT}/src/models/qwen_hc.c")
  target_include_directories(${name} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(${name} PRIVATE -UNDEBUG -Wall -Wextra -Werror
    -ffunction-sections -fdata-sections)
  target_link_options(${name} PRIVATE -Wl,--gc-sections)
  target_link_libraries(${name} PRIVATE m)
  target_compile_definitions(${name} PRIVATE LIE_QWEN_HC_REGISTER_EVEN_ENABLED=1
    LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC=0
    LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=1
    LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=1)
  if(mode STREQUAL sanitized)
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
      --unset=LIE_DIAG_HC_MOE_ISSUE_FENCE ${environment} "$<TARGET_FILE:${name}>")
    set_tests_properties(${name}-${setting} PROPERTIES TIMEOUT 60
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
endforeach()
add_test(NAME hc-balanced-model-build-contract COMMAND "${CMAKE_COMMAND}"
  "-DREPOSITORY=${LIE_ROOT}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/balanced-build-contract"
  -P "${LIE_ROOT}/tests/qwen_hc_moe_balanced_build_contract.cmake")
set_tests_properties(hc-balanced-model-build-contract PROPERTIES TIMEOUT 120)
