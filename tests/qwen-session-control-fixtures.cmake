# SPDX-License-Identifier: MIT
include(cmake/qwen-session-control.cmake)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  adapters/gufo-state/qwen-session-control-owned-edits.json
  tools/prepare-qwen-session-control-fixtures.py)
set(lie_session_control_fixture "${CMAKE_CURRENT_BINARY_DIR}/generated-test/qwen-control")
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare-qwen-session-control-fixtures.py"
  --output "${lie_session_control_fixture}" RESULT_VARIABLE lie_session_control_result)
if(NOT lie_session_control_result EQUAL 0)
  message(FATAL_ERROR "Cannot extract Qwen session control oracles")
endif()
add_executable(test-qwen-session-control tests/test_qwen_session_control.cpp)
target_compile_features(test-qwen-session-control PRIVATE cxx_std_20)
target_compile_options(test-qwen-session-control PRIVATE -UNDEBUG -fno-fast-math -ffp-contract=off)
target_include_directories(test-qwen-session-control PRIVATE "${lie_session_control_fixture}")
target_link_libraries(test-qwen-session-control PRIVATE lie_qwen_session_control)
target_link_options(test-qwen-session-control PRIVATE -Wl,--wrap=malloc)
add_test(NAME C17-qwen-session-control-original-oracle COMMAND test-qwen-session-control)
set_tests_properties(C17-qwen-session-control-original-oracle PROPERTIES TIMEOUT 90)
add_executable(test-qwen-decode-cycle tests/test_qwen_decode_cycle.c)
target_link_libraries(test-qwen-decode-cycle PRIVATE lie_qwen_session_control)
add_test(NAME C17-qwen-decode-cycle-validity COMMAND test-qwen-decode-cycle)
unset(lie_session_control_fixture)
unset(lie_session_control_result)
