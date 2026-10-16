# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
get_filename_component(lie_registry_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_library(lie_glm53_buffer_registry STATIC
  "${lie_registry_root}/src/models/glm53/gpu_buffer_registry.c")
target_include_directories(lie_glm53_buffer_registry PUBLIC "${lie_registry_root}/include")
target_compile_features(lie_glm53_buffer_registry PUBLIC c_std_17)
unset(lie_registry_root)
