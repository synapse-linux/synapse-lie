# SPDX-License-Identifier: MIT
# Private G01 HTTP observer. Include only from the diagnostic top-level project.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  return()
endif()
cmake_language(DEFER CALL target_sources synapse-lie-server PRIVATE
    "${CMAKE_SOURCE_DIR}/tools/qualification/qwen-mtp-confidence/spark-q4-http-dispatch.c")
cmake_language(DEFER CALL target_include_directories synapse-lie-server PRIVATE "${CMAKE_SOURCE_DIR}/src")
cmake_language(DEFER CALL target_link_options synapse-lie-server PRIVATE
    LINKER:--wrap=lie_cuda_qwen4exp_moe_enqueue
    LINKER:--wrap=lie_cuda_qwen4exp_q4_gate_up_grouped_kernel
    LINKER:--wrap=lie_cuda_qwen4exp_q4_down_grouped_kernel
    LINKER:--wrap=lie_cuda_qwen4exp_q4_gate_up_kernel
    LINKER:--wrap=lie_cuda_qwen4exp_q4_down_kernel
    LINKER:--wrap=lie_cuda_qwen4exp_q4_decode_c1_kernels
    LINKER:--wrap=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode)
