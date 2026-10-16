# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
if(NOT TARGET lie_gguf_metadata)
  get_filename_component(lie_metadata_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  add_library(lie_gguf_metadata STATIC "${lie_metadata_root}/src/gguf_metadata.c")
  target_include_directories(lie_gguf_metadata PUBLIC "${lie_metadata_root}/include")
  target_compile_features(lie_gguf_metadata PUBLIC c_std_17)
  unset(lie_metadata_root)
endif()
