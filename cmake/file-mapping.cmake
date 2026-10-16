# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
if(NOT TARGET lie_file_mapping)
  get_filename_component(lie_mapping_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  add_library(lie_file_mapping STATIC "${lie_mapping_root}/src/file_mapping.c")
  target_include_directories(lie_file_mapping PUBLIC "${lie_mapping_root}/include")
  unset(lie_mapping_root)
endif()
