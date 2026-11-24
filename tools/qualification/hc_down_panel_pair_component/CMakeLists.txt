# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private HC paired-panel component requires gfx1151")
endif()
project(lie_hc_down_panel_pair_component LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(ZLIB REQUIRED)
find_path(LIE_HSA_INCLUDE NAMES hsa/hsa_ven_amd_loader.h HINTS /opt/rocm/include REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 HINTS /opt/rocm/lib REQUIRED)
foreach(role IN ITEMS NUMERICAL FALLBACK)
  if(NOT IS_ABSOLUTE "${LIE_${role}_OBJECT}" OR NOT EXISTS "${LIE_${role}_OBJECT}")
    message(FATAL_ERROR "Pin the actual audited ${role} object")
  endif()
  file(SHA256 "${LIE_${role}_OBJECT}" actual)
  if(NOT actual STREQUAL LIE_${role}_SHA256)
    message(FATAL_ERROR "${role} object SHA256 mismatch")
  endif()
  set_source_files_properties("${LIE_${role}_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
endforeach()
if(NOT LIE_HCD_NATIVE_SYMBOL MATCHES "^_ZN3lie8qwen_hip7hc_down" OR
   NOT LIE_HCD_PANEL_PAIR_SYMBOL MATCHES "^_ZN3lie8qwen_hip7hc_down" OR
   LIE_HCD_NATIVE_SYMBOL STREQUAL LIE_HCD_PANEL_PAIR_SYMBOL)
  message(FATAL_ERROR "Pin distinct actual native/paired symbols from the audited object")
endif()
configure_file(symbols.h.in hc-down-panel-pair-symbols.h @ONLY)
function(lie_panel_compose kind source target)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${LIE_ROOT}/tools/qualification/${source}"
    "${LIE_ROOT}/tools/qualification/hc-down-panel-pair-fixture-compose.py")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/hc-down-panel-pair-fixture-compose.py" "${kind}"
    "${LIE_ROOT}/tools/qualification/${source}" "${CMAKE_CURRENT_BINARY_DIR}/${target}"
    RESULT_VARIABLE composed)
  if(NOT composed EQUAL 0)
    message(FATAL_ERROR "The retained HC ${kind} protocol changed")
  endif()
endfunction()
lie_panel_compose(fixture hc-down-chain-gpu.cpp hc-down-panel-pair-fixture-body.inc)
lie_panel_compose(reader-base review-hc-down-chain.py review-hc-down-panel-pair-base.py)
configure_file(../review-hc-down-panel-pair.py review-hc-down-panel-pair.py COPYONLY)
set_source_files_properties(../hc-down-panel-pair-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
add_executable(lie-hc-down-panel-pair-qualify ../hc-down-panel-pair-gpu.cpp
  ../capture-loaded-main.cpp "${LIE_NUMERICAL_OBJECT}" "${LIE_FALLBACK_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_hc.c" "${LIE_ROOT}/src/models/qwen_hc_state.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c")
target_include_directories(lie-hc-down-panel-pair-qualify PRIVATE "${LIE_ROOT}/include"
  "${LIE_ROOT}/tools/qualification" "${LIE_HSA_INCLUDE}" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(lie-hc-down-panel-pair-qualify PRIVATE
  LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC=1)
target_link_libraries(lie-hc-down-panel-pair-qualify PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-hc-down-panel-pair-qualify PRIVATE -no-pie -Wl,--wrap=main)
enable_testing()
add_test(NAME hc-down-panel-pair-real-reader COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-panel-pair-review.py"
  --reader "${CMAKE_CURRENT_BINARY_DIR}/review-hc-down-panel-pair.py")
set_tests_properties(hc-down-panel-pair-real-reader PROPERTIES TIMEOUT 300)
