# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
# One feature source owner shared by the product and transitional provider.
set(LIE_QWEN_MATRIX_BINDING_SOURCES src/models/qwen_matrix.c)
set(LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_dense.c src/models/qwen_kernel_plan.c src/models/qwen_stage.c)
set(LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_matrix.h include/lie/qwen_stage.h
  adapters/gufo_matrix_observer.hpp adapters/gufo_matrix_plan.hpp)
set(LIE_QWEN_DISPATCH_RECEIPT_FILES src/dispatch.c include/lie/dispatch.h
  ${LIE_QWEN_MATRIX_BINDING_SOURCES} ${LIE_QWEN_DENSE_POLICY_SOURCES}
  ${LIE_QWEN_MATRIX_CONTRACT_FILES} include/lie/kernel_plan.h include/lie/gguf.h
  cmake/qwen-matrix.cmake adapters/gufo-state/matrix-plan-edits.json)
set(LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/small.hip kernels/hip/qwen_flash/activations.hip
  kernels/hip/qwen_flash/q8_stage.hip)
set(LIE_QWEN_NUMERICAL_CONTRACT_FILES kernels/hip/qwen_flash/scalar.hpp
  include/lie/hip_qwen_small.h include/lie/hip_qwen_activations.h
  include/lie/hip_qwen_q8_stage.h kernels/hip/qwen_flash/q8_layout.hpp)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES ${LIE_QWEN_NUMERICAL_SOURCES}
  ${LIE_QWEN_NUMERICAL_CONTRACT_FILES} adapters/gufo-state/small-gemm-owned-edits.json
  third_party/gufo/qwen-small-port.json adapters/gufo-state/activations-owned-edits.json
  third_party/gufo/qwen-activations-port.json adapters/gufo-state/q8-stage-owned-edits.json
  third_party/gufo/qwen-q8-stage-port.json)
