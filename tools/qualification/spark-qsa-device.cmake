# SPDX-License-Identifier: MIT
# Private diagnostic only. Never link the observer into a published build.
include("${CMAKE_CURRENT_LIST_DIR}/spark-serial-slots.cmake")
function(lie_qualify_qsa_activity)
  target_sources(synapse-lie-bench PRIVATE tools/qualification/spark-qsa-device.c)
  target_include_directories(synapse-lie-bench PRIVATE src)
  target_link_libraries(synapse-lie-bench PRIVATE CUDA::cupti)
  target_link_options(synapse-lie-bench PRIVATE
    "LINKER:--wrap=lie_cuda_qwen4exp_runtime_begin_slot_window"
    "LINKER:--wrap=lie_cuda_qwen4exp_runtime_advance"
    "LINKER:--wrap=lie_qwen4exp_workspace_decoder_bind_staged")
  set_target_properties(synapse-lie-bench PROPERTIES OUTPUT_NAME spark-qsa-device)
endfunction()
cmake_language(DEFER CALL lie_qualify_qsa_activity)
