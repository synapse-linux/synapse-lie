# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
get_filename_component(lie_session_storage_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_library(lie_session_storage STATIC
  "${lie_session_storage_root}/src/session_storage.c"
  "${lie_session_storage_root}/src/models/qwen_mtp_vocab.c"
  "${lie_session_storage_root}/src/models/qwen_prompt_lookup.c")
target_include_directories(lie_session_storage PUBLIC "${lie_session_storage_root}/include")
target_compile_features(lie_session_storage PUBLIC c_std_17)
unset(lie_session_storage_root)
