# SPDX-License-Identifier: MIT
if(NOT TARGET lie_resource_slot)
  get_filename_component(lie_resource_slot_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  add_library(lie_resource_slot STATIC "${lie_resource_slot_root}/src/resource_slot.c")
  target_include_directories(lie_resource_slot PUBLIC "${lie_resource_slot_root}/include")
  target_compile_features(lie_resource_slot PUBLIC c_std_17)
  target_link_libraries(lie_resource_slot PUBLIC Threads::Threads)
  unset(lie_resource_slot_root)
endif()
