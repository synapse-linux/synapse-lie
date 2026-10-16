# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/gguf-reader.cmake")
get_filename_component(lie_qcfg_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_library(lie_qwen_gguf_catalog STATIC "${lie_qcfg_root}/src/models/qwen_gguf_config.c" "${lie_qcfg_root}/src/models/qwen_gguf_catalog.c")
target_include_directories(lie_qwen_gguf_catalog PUBLIC "${lie_qcfg_root}/include")
target_compile_features(lie_qwen_gguf_catalog PUBLIC c_std_17)
target_link_libraries(lie_qwen_gguf_catalog PUBLIC lie_gguf_reader)
unset(lie_qcfg_root)
