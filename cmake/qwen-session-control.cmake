# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/session-storage.cmake")
get_filename_component(lie_session_control_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_library(lie_qwen_session_control STATIC "${lie_session_control_root}/src/models/qwen_session_control.c")
target_include_directories(lie_qwen_session_control PUBLIC "${lie_session_control_root}/include")
target_compile_features(lie_qwen_session_control PUBLIC c_std_17)
target_link_libraries(lie_qwen_session_control PUBLIC lie_session_storage)
unset(lie_session_control_root)
