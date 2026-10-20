# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/session-storage.cmake")
get_filename_component(lie_session_control_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_library(lie_qwen_session_control STATIC
  "${lie_session_control_root}/src/models/qwen_session_control.c"
  "${lie_session_control_root}/src/models/qwen_pending_values.c")
target_include_directories(lie_qwen_session_control PUBLIC "${lie_session_control_root}/include")
target_compile_features(lie_qwen_session_control PUBLIC c_std_17)
target_link_libraries(lie_qwen_session_control PUBLIC lie_session_storage)
add_library(lie_qwen_mtp_batch STATIC
  "${lie_session_control_root}/src/models/qwen_mtp_cache.c"
  "${lie_session_control_root}/src/models/qwen_mtp_batch.c"
  "${lie_session_control_root}/src/models/qwen_mtp_length.c")
target_include_directories(lie_qwen_mtp_batch PUBLIC "${lie_session_control_root}/include")
target_compile_features(lie_qwen_mtp_batch PUBLIC c_std_17)
target_compile_options(lie_qwen_mtp_batch PRIVATE -ffp-contract=off)
target_link_libraries(lie_qwen_mtp_batch PUBLIC m)
target_link_libraries(lie_qwen_session_control PUBLIC lie_qwen_mtp_batch)
unset(lie_session_control_root)
