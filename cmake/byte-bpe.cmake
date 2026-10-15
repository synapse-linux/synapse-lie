# SPDX-License-Identifier: MIT
# One ranked byte-pair merge implementation for model-specific tokenizers.
include_guard(GLOBAL)
get_filename_component(lie_bpe_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_library(lie_byte_bpe STATIC "${lie_bpe_root}/src/models/byte_bpe.c")
target_include_directories(lie_byte_bpe PUBLIC "${lie_bpe_root}/include")
target_compile_features(lie_byte_bpe PUBLIC c_std_17)
unset(lie_bpe_root)
