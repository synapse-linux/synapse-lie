# SPDX-License-Identifier: MIT
# Shared C17 weight/row storage and GGUF reader for every model composition.
include_guard(GLOBAL)
get_filename_component(lie_storage_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
find_package(Threads REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/file-mapping.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gguf-metadata.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gguf-tensors.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gguf-reader.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qwen-gguf-catalog.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/session-storage.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qwen-session-control.cmake")
add_library(lie_row_gather STATIC
  "${lie_storage_root}/src/row_gather.c"
  "${lie_storage_root}/src/row_read.c")
add_library(lie_weights STATIC
  "${lie_storage_root}/src/weights.c"
  "${lie_storage_root}/src/table_pages.c"
  "${lie_storage_root}/src/affine4.c"
  "${lie_storage_root}/src/affine4_tiled.c"
  "${lie_storage_root}/src/expert4.c"
  "${lie_storage_root}/src/nvfp4_expert.c")
add_library(lie_gguf STATIC "${lie_storage_root}/src/gguf.c")
foreach(target IN ITEMS lie_row_gather lie_weights lie_gguf)
  target_include_directories(${target} PUBLIC "${lie_storage_root}/include")
  target_compile_features(${target} PUBLIC c_std_17)
endforeach()
target_link_libraries(lie_weights PUBLIC lie_row_gather Threads::Threads)
target_link_libraries(lie_gguf PUBLIC lie_weights lie_file_mapping lie_gguf_geometry)
unset(lie_storage_root)
