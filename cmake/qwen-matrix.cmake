# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
# Original-F32 projection is an unpromoted qualifier. The private matched build
# defines its matrix-runtime macro and links the HIP unit explicitly; normal
# provider recipes do not compile/select this numerical variant.
list(APPEND LIE_QWEN_F32_PROJECTION_DIAGNOSTIC_FILES
  include/lie/qwen_f32_projection.h include/lie/hip_qwen_f32_projection.h
  kernels/hip/qwen_flash/f32_projection.hip)
list(APPEND LIE_QWEN_SSM_OPERAND_FILES include/lie/qwen_ssm_operand.h
  include/lie/hip_qwen_ssm_operand.h src/models/qwen_ssm_operand.c
  kernels/hip/qwen_flash/ssm_operand.hip third_party/gufo/qwen-ssm-operand.json)
list(APPEND LIE_QWEN_MTP_CACHE_RECEIPT_FILES
  include/lie/qwen_mtp_cache.h src/models/qwen_mtp_cache.c
  adapters/gufo-state/qwen-mtp-lazy-prefill-candidate-edits.json
  adapters/gufo-state/qwen-mtp-ds4-default-candidate-edits.json
  adapters/gufo-state/qwen-mtp-cache-replay-candidate-edits.json
  third_party/gufo/qwen-mtp-cache-replay.json)
list(APPEND LIE_QWEN_MTP_CACHE_RECEIPT_FILES
  include/lie/qwen_mtp_policy.h
  include/lie/qwen_mtp_length.h include/lie/qwen_mtp_batch.h
  src/models/qwen_mtp_length.c src/models/qwen_mtp_batch.c
  src/models/qwen_mtp_costs_internal.h
  adapters/gufo-state/qwen-mtp-native-candidate-edits.json
  third_party/gufo/qwen-mtp-native.json)
# One feature source owner shared by the product and transitional provider.
set(LIE_QWEN_MATRIX_BINDING_SOURCES src/models/qwen_matrix.c)
list(APPEND LIE_QWEN_MATRIX_BINDING_SOURCES src/models/qwen_route_tail16.c)
set(LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_vision_sidecar.c src/models/qwen_dense.c src/models/qwen_kernel_plan.c src/models/qwen_stage.c src/models/qwen_gemm.c src/models/qwen_f16_projection.c src/models/qwen_output_q8_address.c src/models/qwen_ssm_tap_cache.c src/models/qwen_ssm_component.c src/models/qwen_blas.c src/matrix_runtime.c src/models/qwen_vector.c src/models/qwen_hc.c src/models/qwen_hc_state.c src/models/qwen_attention.c src/models/qwen_indexer.c src/models/qwen_recurrent.c src/models/qwen_routed.c src/models/qwen_token_ops.c src/models/qwen_launch.c src/gpu_selection.c src/gpu_penalty_batch.c src/gpu_sampling.c src/models/qwen_moe_vector.c src/models/qwen_route.c src/quantized_matrix.c src/gpu_scratch.c src/gpu_graphs.c src/gpu_resources.c src/gpu_transfers.c src/gpu_execution_resources.c src/models/qwen_snapshot_host.c src/models/qwen_vision_layout.c src/models/qwen_vision_input.c src/models/qwen_vision_matrix.c src/models/qwen_vision_launch.c src/models/qwen_vision_resize.c src/models/qwen_vision_identity.c src/models/qwen_vision_prompt_plan.c src/models/qwen_vision_prompt_scope.c src/models/qwen_vision_prepare.c src/models/qwen_vision_pixels.c src/vision_image_orientation.c)
set(LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_matrix.h include/lie/qwen_stage.h include/lie/qwen_gemm.h include/lie/qwen_f16_projection.h include/lie/qwen_output_q8_address.h include/lie/qwen_ssm_tap_cache.h include/lie/qwen_ssm_component.h include/lie/qwen_device_rope.h include/lie/qwen_blas.h include/lie/matrix_runtime.h include/lie/status.h include/lie/qwen_vector.h include/lie/qwen_hc.h include/lie/qwen_hc_state.h include/lie/qwen_attention.h include/lie/qwen_indexer.h include/lie/qwen_launch.h include/lie/qwen_recurrent.h include/lie/qwen_routed.h include/lie/qwen_token_ops.h include/lie/gpu_selection.h include/lie/gpu_launch.h include/lie/qwen_moe_vector.h include/lie/qwen_route.h include/lie/quantized_matrix.h include/lie/gpu_scratch.h include/lie/hip_gpu_scratch.h include/lie/host_allocator.h include/lie/gpu_graphs.h include/lie/hip_gpu_graphs.h include/lie/gpu_resources.h include/lie/gpu_transfers.h include/lie/hip_gpu_transfers.h include/lie/hip_vision_resources.hpp include/lie/gpu_execution_resources.h include/lie/hip_gpu_resources.h include/lie/hip_gpu_resources.hpp include/lie/qwen_vision_layout.h include/lie/qwen_vision_input.h include/lie/hip_qwen_vision_input.h include/lie/qwen_vision_matrix.h include/lie/hip_qwen_vision_matrix.h include/lie/qwen_vision_launch.h include/lie/hip_qwen_vision_kernels.h include/lie/hip_vision_kernels.hpp include/lie/release_plan.h include/lie/checked_release.hpp
  include/lie/qwen_snapshot_host.h include/lie/qwen_vision_sidecar.h include/lie/qwen_vision_resize.h include/lie/qwen_vision_identity.h include/lie/qwen_vision_prompt_plan.h include/lie/qwen_vision_prompt_scope.h include/lie/qwen_vision_prepare.h include/lie/qwen_vision_pixels.h include/lie/vision_image_orientation.h adapters/gufo_matrix_observer.hpp adapters/gufo_matrix_plan.hpp)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_route_tail16.h)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES
  src/models/qwen_attention_view.c src/models/qwen_attention_model.c src/models/qwen_attention_wave_model.c
  src/models/qwen_ssm_project_conv.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES
  include/lie/qwen_attention_view.h include/lie/qwen_attention_model.h include/lie/qwen_attention_wave_model.h
  include/lie/hip_qwen_ssm_project_conv.h)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_ssm_q8_address.h)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_ssm_lds_layout.h)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES cmake/qwen-ssm-delivery.cmake)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_ssm_grid.h)
set(LIE_QWEN_DISPATCH_RECEIPT_FILES src/dispatch.c include/lie/dispatch.h
  ${LIE_QWEN_MATRIX_BINDING_SOURCES} ${LIE_QWEN_DENSE_POLICY_SOURCES}
  ${LIE_QWEN_MATRIX_CONTRACT_FILES} include/lie/kernel_plan.h include/lie/gguf.h
  cmake/qwen-matrix.cmake adapters/gufo-state/matrix-plan-edits.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES ${LIE_QWEN_F32_PROJECTION_DIAGNOSTIC_FILES})
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/hip_qwen_attention_wave_model.h
  src/models/qwen_attention_wave_submit.c
  kernels/hip/qwen_flash/attention_wave_residency.hip
  tools/qualification/attention-wave-staging.hip
  tools/qualification/attention-query-group-plan.c
  adapters/gufo-state/qwen-attention-wave-model-entry-edits.json
  cmake/qwen-attention-wave-model.cmake)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/hip_qwen_attention_tagged_model.h src/models/qwen_attention_tagged_submit.c
  kernels/hip/qwen_flash/attention_tagged_residency.hip
  tools/qualification/attention-qk-tagged.h tools/qualification/attention-qk-tagged.hip
  tools/qualification/attention-qk-prune-entry.inc kernels/hip/qwen_flash/attention_qk_compact_tag.h
  kernels/hip/qwen_flash/attention_uniform_keys_normal.hip
  kernels/hip/qwen_flash/attention_uniform_keys_normal_entry.inc
  tools/qualification/attention-uniform-keys-compose.py
  tools/qualification/attention-chunk2048.h tools/qualification/attention-chunk2048-plan.c
  tools/qualification/attention-chunk2048-entry.inc tools/qualification/test-attention-chunk2048-entry.cpp
  third_party/gufo/qwen-attention-uniform-keys.json
  adapters/gufo-state/qwen-attention-tagged-model-entry-edits.json
  cmake/qwen-attention-tagged-model.cmake)
set(LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/small.hip kernels/hip/qwen_flash/activations.hip
  kernels/hip/qwen_flash/q8_stage.hip kernels/hip/qwen_flash/q8_gemm.hip
  kernels/hip/qwen_flash/q8_wave64.hip kernels/hip/qwen_flash/f16_projection.hip kernels/hip/qwen_flash/hc_down_f16.hip kernels/hip/qwen_flash/vector.hip kernels/hip/qwen_flash/hc.hip kernels/hip/qwen_flash/attention_prepare.hip kernels/hip/qwen_flash/indexer.hip kernels/hip/qwen_flash/attention.hip kernels/hip/qwen_flash/recurrent.hip kernels/hip/qwen_flash/routed.hip kernels/hip/qwen_flash/embedding_norm.hip kernels/hip/qwen_flash/router_moe.hip kernels/hip/qwen_flash/mtp_hidden.hip kernels/hip/selection.hip kernels/hip/qwen_flash/moe_vector.hip kernels/hip/qwen_flash/moe_batch_wave64.hip)
list(APPEND LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/draft_vocab.hip)
list(APPEND LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/hc_pair.hip)
list(APPEND LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/routed_gate_pack.hip)
list(APPEND LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/iq2_cohort_gate.hip)
set(LIE_QWEN_NUMERICAL_CONTRACT_FILES kernels/hip/qwen_flash/scalar.hpp
  include/lie/hip_qwen_small.h include/lie/hip_qwen_activations.h
  include/lie/hip_qwen_q8_stage.h kernels/hip/qwen_flash/q8_layout.hpp
  include/lie/hip_qwen_q8_gemm.h kernels/hip/qwen_flash/q8_math.hpp kernels/hip/qwen_flash/q8_wave64.hpp
  include/lie/hip_qwen_f16_projection.h kernels/hip/qwen_flash/f16_math.hpp
  kernels/hip/qwen_flash/hc_mix_epilogue.hpp kernels/hip/qwen_flash/rope.hpp include/lie/hip_qwen_matrix.h include/lie/hip_qwen_vector.h kernels/hip/qwen_flash/vector_math.hpp
  kernels/hip/qwen_flash/matrix_runtime.cpp kernels/hip/gpu_scratch.cpp kernels/hip/gpu_graphs.cpp kernels/hip/gpu_resources.cpp kernels/hip/gpu_transfers.cpp kernels/hip/qwen_flash/vision_input.cpp kernels/hip/qwen_flash/vision_matrix.cpp include/lie/hip_qwen_hc.h kernels/hip/qwen_flash/hc_combine.hpp kernels/hip/qwen_flash/hc_combine_f32_half.inc kernels/hip/qwen_flash/hc_deferred.hpp kernels/hip/qwen_flash/reductions.hpp include/lie/hip_qwen_attention.h kernels/hip/qwen_flash/attention_prepare.hpp kernels/hip/qwen_flash/indexer.hpp kernels/hip/qwen_flash/attention.hpp kernels/hip/qwen_flash/attention_scalar_tiles.inc include/lie/hip_qwen_recurrent.h kernels/hip/qwen_flash/recurrent.hpp kernels/hip/qwen_flash/gdn_prefill_fused.inc include/lie/hip_qwen_routed.h kernels/hip/qwen_flash/routed.hpp kernels/hip/qwen_flash/iq2_signs.hpp include/lie/hip_qwen_token_ops.h include/lie/hip_gpu_selection.h kernels/hip/qwen_flash/embedding_norm.hpp kernels/hip/qwen_flash/router_moe.hpp kernels/hip/qwen_flash/mtp_hidden.hpp kernels/hip/selection.hpp include/lie/hip_qwen_moe_vector.h kernels/hip/qwen_flash/moe_layout.hpp kernels/hip/qwen_flash/moe_dot.hpp kernels/hip/qwen_flash/iq2_fragment.hpp kernels/hip/qwen_flash/moe_vector.hpp kernels/hip/qwen_flash/moe_batch_wave64.hpp kernels/hip/qwen_flash/iq2_magnitudes.hpp kernels/hip/matrix_fragments.hpp adapters/hip/matrix-fragments-compat.hpp kernels/hip/packed_dot.hpp kernels/hip/mmq_quantizer.hpp adapters/hip/mmq-quantizer-compat.inc kernels/hip/quantized_formats.hpp kernels/hip/quantized_codebooks.hpp adapters/hip/quantized-formats-compat.hpp kernels/hip/architecture.inc kernels/hip/quantized_support.hpp kernels/hip/quantized_traits.hpp kernels/hip/quantized_dot.hpp kernels/hip/mmq_matrix.hpp adapters/hip/mmq-matrix-compat.inc include/lie/fast_division.h include/lie/quantized_geometry.h)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES include/lie/hip_mtp_vocab.h
  include/lie/sampling.h include/lie/hip_qwen_hc_pair.h)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/ssm_q8_buffer.hpp
  kernels/hip/qwen_flash/ssm_packed.hpp
  kernels/hip/qwen_flash/ssm_packed_rolling_epilogue.inc
  kernels/hip/qwen_flash/ssm_q8_address_kernel.inc
  kernels/hip/qwen_flash/ssm_lds_layout_kernel.inc
  kernels/hip/qwen_flash/ssm_q8_model_entry.inc)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  tools/qualification/ssm-grid4-fixed-compose.py
  tools/qualification/ssm-grid4-fixed-probe.hip)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-mtp-hc-pair-candidate-edits.json
  third_party/gufo/qwen-hc-pair-candidate.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES third_party/gufo/qwen-mtp-kernels-port.json)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/routed_compact_final.hpp
  kernels/hip/qwen_flash/routed_wide_pair.hpp
  kernels/hip/qwen_flash/routed_wide_pair_body.inc
  kernels/hip/qwen_flash/routed_wide_down.hpp
  kernels/hip/qwen_flash/routed_wide_down_body.inc
  kernels/hip/qwen_flash/attention_wmma.hpp
  kernels/hip/qwen_flash/attention_packed_v.hip
  kernels/hip/qwen_flash/ssm_conv4.hpp)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-q4-mixed-gate-edits.json
  adapters/gufo-state/qwen-packed-ssm-edits.json
  adapters/gufo-state/qwen-q2-ssm-panel-edits.json
  adapters/gufo-state/qwen-q2-native-gdn-edits.json
  adapters/gufo-state/qwen-gdn-panel16-edits.json
  adapters/gufo-state/qwen-q4-route-wait-edits.json
  adapters/gufo-state/qwen-q4-compact-final-edits.json
  adapters/gufo-state/qwen-q4-prefill-recovery-edits.json
  adapters/gufo-state/qwen-q4-mtp-late-prefill-edits.json
  adapters/gufo-state/qwen-q2-prefill-deferred-residual-edits.json
  adapters/gufo-state/qwen-q2-mtp-prefill-hc-edits.json
  adapters/gufo-state/qwen-q4-prefill-epilogue-edits.json
  adapters/gufo-state/qwen-q4-gate-ds-edits.json
  adapters/gufo-state/qwen-q4-gdn-packed-boundary-edits.json
  adapters/gufo-state/qwen-q4-terminal-ffn-edits.json
  adapters/gufo-state/qwen-q4-packed-dense-v-edits.json
  adapters/gufo-state/qwen-halo-prompt-edits.json
  adapters/gufo-state/qwen-target-prompt-bindings-edits.json
  adapters/gufo-state/qwen-mtp-target-prefill-edits.json)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES kernels/hip/qwen_flash/shared_gate_pack.hpp)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES ${LIE_QWEN_NUMERICAL_SOURCES}
  adapters/gufo-state/qwen-q2-iq2-cohort-gate-edits.json
  adapters/gufo-state/qwen-q4-wide-mxfp4-rows4-edits.json
  adapters/gufo-state/qwen-c1-shared-gate-pack-edits.json
  adapters/gufo-state/qwen-c1-routed-gate-pack-edits.json
  adapters/gufo-state/qwen-c1-moe-input-loan-edits.json
  adapters/gufo-state/qwen-c1-fused-expert-input-edits.json
  ${LIE_QWEN_NUMERICAL_CONTRACT_FILES} adapters/gufo-state/small-gemm-owned-edits.json
  third_party/gufo/qwen-small-port.json adapters/gufo-state/activations-owned-edits.json
  third_party/gufo/qwen-activations-port.json adapters/gufo-state/q8-stage-owned-edits.json
  third_party/gufo/qwen-q8-stage-port.json adapters/gufo-state/q8-gemm-owned-edits.json
  third_party/gufo/qwen-q8-gemm-port.json adapters/gufo-state/f16-projection-owned-edits.json
  third_party/gufo/qwen-f16-projection-port.json adapters/gufo-state/matrix-runtime-owned-edits.json
  third_party/gufo/qwen-matrix-runtime-port.json adapters/gufo-state/vector-owned-edits.json
  third_party/gufo/qwen-vector-port.json adapters/gufo-state/hc-owned-edits.json third_party/gufo/qwen-hc-port.json adapters/gufo-state/attention-owned-edits.json third_party/gufo/qwen-attention-port.json adapters/gufo-state/recurrent-owned-edits.json third_party/gufo/qwen-recurrent-port.json adapters/gufo-state/routed-owned-edits.json third_party/gufo/qwen-routed-port.json adapters/gufo-state/token-ops-owned-edits.json third_party/gufo/qwen-token-ops-port.json adapters/gufo-state/moe-vector-owned-edits.json third_party/gufo/qwen-moe-vector-port.json adapters/gufo-state/route-owned-edits.json third_party/gufo/qwen-route-port.json adapters/gufo-state/mmq-policy-owned-edits.json third_party/gufo/mmq-policy-port.json adapters/gufo-state/matrix-fragments-owned-edits.json third_party/gufo/matrix-fragments-port.json adapters/gufo-state/packed-dot-owned-edits.json third_party/gufo/packed-dot-port.json adapters/gufo-state/mmq-quantizer-owned-edits.json third_party/gufo/mmq-quantizer-port.json adapters/gufo-state/quantized-formats-owned-edits.json third_party/gufo/quantized-formats-port.json adapters/gufo-state/quantized-support-owned-edits.json third_party/gufo/quantized-support-port.json adapters/gufo-state/quantized-dot-owned-edits.json third_party/gufo/quantized-dot-port.json adapters/gufo-state/mmq-matrix-owned-edits.json third_party/gufo/mmq-matrix-port.json adapters/gufo-state/gpu-scratch-owned-edits.json third_party/gufo/gpu-scratch-port.json adapters/gufo-state/gpu-graphs-owned-edits.json third_party/gufo/gpu-graphs-port.json adapters/gufo-state/gpu-resources-owned-edits.json third_party/gufo/gpu-resources-port.json adapters/gufo-state/vision-storage-owned-edits.json third_party/gufo/vision-storage-port.json adapters/gufo-state/vision-matrix-owned-edits.json third_party/gufo/vision-matrix-port.json adapters/gufo-state/vision-resources-owned-edits.json third_party/gufo/vision-resources-port.json)

set(LIE_QWEN_WAVE64_NUMERICAL_SOURCES kernels/hip/qwen_flash/q8_wave64.hip kernels/hip/qwen_flash/moe_batch_wave64.hip)

set(LIE_QWEN_VENDOR_SOURCES kernels/hip/qwen_flash/matrix_runtime.cpp kernels/hip/gpu_scratch.cpp kernels/hip/gpu_graphs.cpp kernels/hip/gpu_resources.cpp kernels/hip/gpu_transfers.cpp kernels/hip/qwen_flash/vision_input.cpp kernels/hip/qwen_flash/vision_matrix.cpp)

# Qualification-only instance; never part of the normal numerical source list.
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/hc_down_retire.hip
  third_party/gufo/qwen-hc-down-retire.json)

list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_q8_planar.c)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_q8_planar_owner.c)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES
  src/gpu_weight_mirror_budget.c src/models/qwen_hc_up_panel_model.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES
  include/lie/gpu_weight_mirror_budget.h include/lie/qwen_hc_up_panel_model.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/gpu_weight_mirror_budget.c include/lie/gpu_weight_mirror_budget.h
  src/models/qwen_hc_up_panel_model.c include/lie/qwen_hc_up_panel_model.h
  kernels/hip/qwen_flash/hc_up_panel_layout.h)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/gpu_weight_mirror_owner.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/gpu_weight_mirror_owner.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/gpu_weight_mirror_owner.c include/lie/gpu_weight_mirror_owner.h)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_hc_down_tile12.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_hc_down_tile12.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/models/qwen_hc_down_tile12.c include/lie/qwen_hc_down_tile12.h
  kernels/hip/qwen_flash/hc_down_tile12.hip kernels/hip/qwen_flash/hc_down_tile12_layout.h
  adapters/hip/qwen-hc-down-tile12-model.inc adapters/hip/qwen-hc-down-tile12-executor.inc
  adapters/gufo-state/qwen-hc-down-tile12-edits.json)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_hc_up_tile12.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_hc_up_tile12.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/models/qwen_hc_up_tile12.c include/lie/qwen_hc_up_tile12.h
  kernels/hip/qwen_flash/hc_up_tile12.hip kernels/hip/qwen_flash/hc_up_tile12_layout.h
  kernels/hip/qwen_flash/hc_up_tile12_dot.inc
  adapters/gufo-state/qwen-hc-up-tile12-edits.json
  adapters/gufo-state/qwen-hc-up-c1-pack-edits.json
  adapters/gufo-state/qwen-c1-indexer-partition-edits.json
  kernels/hip/qwen_flash/attention_scalar_split_body.inc
  kernels/hip/qwen_flash/attention_merge_pack_q8.hpp
  kernels/hip/qwen_flash/indexer_ordered_merge.inc
  kernels/hip/qwen_flash/indexer_partition_body.inc)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-c1-f16-stack-edits.json
  adapters/gufo-state/qwen-q4-ar-router-rows-edits.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  cmake/qwen-hc-up-panel-delivery.cmake
  adapters/hip/qwen-hc-up-panel-model.inc adapters/hip/qwen-hc-up-panel-executor.inc
  adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json
  tools/qualification/hc-up-panel-compose.py tools/qualification/hc-up-panel-probe.h
  tools/qualification/hc-up-panel-entry.c tools/qualification/hc-up-panel-pack.hip
  tools/qualification/hc-up-panel-deferred.hip tools/qualification/hc-up-panel-view.hip
  adapters/gufo-state/qwen-hc-q4-residual-edits.json
  include/lie/qwen_hc_q4_residual.h)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/hc_moe_f32_half.inc kernels/hip/qwen_flash/hc_q4_residual.hpp
  kernels/hip/qwen_flash/hc_down_input_panel.hpp
  kernels/hip/qwen_flash/hc_q4_register_epilogue.inc
  kernels/hip/qwen_flash/hc_f32_inject_ordered.inc
  kernels/hip/qwen_flash/hc_q4_residual_panel.hpp kernels/hip/qwen_flash/hc_q4_residual_math.hpp)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_q2_panel_owner.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_q2_panel_owner.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/models/qwen_q2_panel_owner.c include/lie/qwen_q2_panel_owner.h)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_q2_panel_model.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_q2_panel_model.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/models/qwen_q2_panel_model.c include/lie/qwen_q2_panel_model.h
  src/memory_live.c include/lie/memory_live.h
  adapters/hip/qwen-q2-panel-model.inc adapters/hip/qwen-q2-panel-executor.inc
  adapters/gufo-state/qwen-q2-weight-panel-model-candidate-edits.json)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_q8_planar_owner.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/qwen_q8_planar_owner.h
  src/models/qwen_q8_planar_owner.c
  adapters/gufo-state/qwen-q8-planar-vocabulary-candidate-edits.json)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_ssm_operand.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_ssm_operand.h)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES include/lie/hip_qwen_ssm_operand.h)
list(APPEND LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/ssm_operand.hip)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES ${LIE_QWEN_SSM_OPERAND_FILES})
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_q8_planar.h
  include/lie/hip_qwen_q8_planar.h third_party/gufo/qwen-q8-planar-vocabulary.json)
list(APPEND LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/q8_planar.hip)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES src/models/qwen_q8_planar.c
  include/lie/qwen_q8_planar.h include/lie/hip_qwen_q8_planar.h
  kernels/hip/qwen_flash/q8_planar.hip third_party/gufo/qwen-q8-planar-vocabulary.json)

# Vision retains the encoder target's O2 context, separate from text fast-math.
set(LIE_QWEN_VISION_NUMERICAL_SOURCES kernels/hip/qwen_vision/launch.hip)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES ${LIE_QWEN_VISION_NUMERICAL_SOURCES}
  kernels/hip/qwen_vision/kernels.hpp adapters/gufo-state/vision-kernels-owned-edits.json
  third_party/gufo/vision-kernels-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES adapters/gufo-state/checked-roots-owned-edits.json third_party/gufo/checked-roots-port.json src/release_plan.c cmake/release-plan.cmake)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/weight_upload.h include/lie/hip_weight_upload.h include/lie/hip_weight_upload.hpp
  src/weight_upload.c kernels/hip/weight_upload.cpp cmake/weight-upload.cmake cmake/provider/Link.cmake
  adapters/gufo-state/construction-owned-edits.json third_party/gufo/weight-upload-port.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/row_reader.h include/lie/row_stage.h src/row_reader.c src/row_stage.c
  adapters/gufo_ngram.hpp adapters/gufo-state/reader-retirement-owned-edits.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/file_mapping.h src/file_mapping.c cmake/file-mapping.cmake adapters/gufo-state/file-mapping-owned-edits.json third_party/gufo/file-mapping-port.json src/gguf.c cmake/model-storage.cmake)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/gguf_string.h include/lie/gguf_metadata.h src/gguf_metadata.c cmake/gguf-metadata.cmake adapters/gufo-state/gguf-metadata-owned-edits.json third_party/gufo/gguf-metadata-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/gguf_tensor_store.h src/gguf_tensor_store.c src/gguf_geometry.c src/gguf_decode_internal.h cmake/gguf-tensors.cmake adapters/gufo-state/gguf-tensors-owned-edits.json third_party/gufo/gguf-tensors-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/gguf_reader.h include/lie/gguf_split_path.h src/gguf_reader.c src/gguf_split_path.c cmake/gguf-reader.cmake adapters/gufo-state/gguf-reader-owned-edits.json third_party/gufo/gguf-reader-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_gguf_config.h include/lie/qwen_gguf_catalog.h
  src/models/qwen_gguf_config.c src/models/qwen_gguf_catalog.c
  cmake/qwen-gguf-catalog.cmake adapters/gufo-state/qwen-catalog-owned-edits.json
  third_party/gufo/qwen-catalog-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/session_storage.h include/lie/session_storage.hpp src/session_storage.c
  cmake/session-storage.cmake adapters/gufo-state/qwen-session-host-owned-edits.json
  third_party/gufo/qwen-session-host-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_session_control.h src/models/qwen_session_control.c
  include/lie/qwen_pending_values.h include/lie/qwen_pending_values.hpp
  src/models/qwen_pending_values.c adapters/gufo-state/qwen-pending-values-owned-edits.json
  cmake/qwen-session-control.cmake adapters/gufo-state/qwen-session-control-owned-edits.json
  third_party/gufo/qwen-session-control-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_model_construction.h src/models/qwen_model_construction.c
  adapters/gufo-state/qwen-model-construction-owned-edits.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-snapshot-host-owned-edits.json
  adapters/gufo-state/qwen-vision-resize-owned-edits.json
  third_party/gufo/qwen-vision-resize-port.json
  adapters/gufo-state/qwen-vision-identity-owned-edits.json
  third_party/gufo/qwen-vision-identity-port.json
  adapters/gufo-state/qwen-vision-tokenizer-owned-edits.json
  adapters/gufo-state/qwen-vision-render-owned-edits.json
  adapters/gufo-state/qwen-vision-prompt-plan-owned-edits.json
  adapters/gufo-state/qwen-vision-pixels-owned-edits.json
  adapters/gufo-state/qwen-vision-prompt-scope-owned-edits.json
  adapters/gufo-state/qwen-vision-prompt-rgb-owned-edits.json
  adapters/gufo-state/qwen-vision-prompt-tokens-owned-edits.json
  adapters/gufo-state/qwen-vision-prompt-grids-owned-edits.json
  adapters/gufo-state/qwen-vision-session-grids-owned-edits.json
  adapters/gufo-state/vision-image-orientation-owned-edits.json
  adapters/gufo-state/vision-image-decode-owned-edits.json
  adapters/gufo-state/qwen-vision-retained-construction-owned-edits.json
  adapters/gufo-state/qwen-vision-sidecar-owned-edits.json
  adapters/gufo-state/qwen-vision-input-policy-owned-edits.json
  adapters/gufo-state/qwen-session-vision-control-owned-edits.json
  include/lie/vision_image_decode.h src/vision_image_decode.c)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES adapters/gufo_vision_tokenizer.hpp)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_mtp_vocab.h src/models/qwen_mtp_vocab.c
  adapters/gufo-state/qwen-mtp-draft-vocab-candidate-edits.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES third_party/gufo/qwen-mtp-vocab-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_prompt_lookup.h src/models/qwen_prompt_lookup.c
  third_party/gufo/qwen-prompt-lookup-port.json
  third_party/gufo/qwen-prompt-lookup-candidate.json
  adapters/gufo-state/qwen-mtp-prompt-lookup-candidate-edits.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES third_party/gufo/qwen-hc-down8-candidate.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/gpu_penalty_batch.h)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES third_party/gufo/qwen-mtp-penalized-caller.json)

# Shared sampling must keep gufo_core's original O2/non-fast-math context.
set(LIE_SHARED_SAMPLING_NUMERICAL_SOURCES kernels/hip/sampling.hip)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/gpu_sampling.h include/lie/hip_gpu_sampling.h
  kernels/hip/sampling.hpp kernels/hip/sampling.hip
  adapters/hip/gpu-sampling-compat.hpp adapters/hip/gpu-sampling-workspace-compat.inc
  adapters/gufo-state/shared-sampling-owned-edits.json third_party/gufo/shared-sampling-port.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-mtp-wide-down-candidate-edits.json)

# Native Q8 leaf intake must bind its device helper to the loaded provider.
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES kernels/hip/qwen_flash/q8_native_math.hpp)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-hc-next-inject-candidate-edits.json
  third_party/gufo/qwen-hc-next-inject.json third_party/gufo/qwen-gdn-window8.json)

list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES kernels/hip/qwen_flash/f16_projection_body.inc)

list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES kernels/hip/qwen_flash/q8_ahead_body.inc)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES kernels/hip/qwen_flash/q8_k_cooperative_body.inc
  kernels/hip/qwen_flash/ssm_project_conv_c1.hip kernels/hip/qwen_flash/ssm_project_conv_c1_epilogue.inc)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES kernels/hip/qwen_flash/q8_k_cooperative_body.inc
  kernels/hip/qwen_flash/ssm_project_conv_c1.hip kernels/hip/qwen_flash/ssm_project_conv_c1_epilogue.inc
  adapters/gufo-state/qwen-c1-ssm-project-conv-edits.json)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/q8_vector_body.inc
  kernels/hip/qwen_flash/q8_fixed6144_entry.inc)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_q8_fixed6144.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/qwen_q8_fixed6144.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  cmake/qwen-q8-fixed6144-model.cmake
  adapters/gufo-state/qwen-q8-fixed6144-model-edits.json)

list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/gdn_apply_update.inc
  kernels/hip/qwen_flash/gdn_save_update.inc
  kernels/hip/qwen_flash/gdn_rows_body.inc
  kernels/hip/qwen_flash/gdn_epilogue_body.inc
  kernels/hip/qwen_flash/gdn_local_qk_c1.inc)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES kernels/hip/qwen_flash/gdn_local_qk_c1.inc)

# Producer epilogue source and semantic caller are part of the shared receipt.
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/hc_down_f16_body.inc)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/hc_down_f16_body.inc
  adapters/gufo-state/qwen-hc-down-chain-owned-edits.json
  third_party/gufo/qwen-hc-down-chain.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/hc_down_fixed_surface.hip
  adapters/gufo-state/qwen-hc-down-fixed-surface-candidate-edits.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-q8-k-cooperative-candidate-edits.json
  adapters/gufo-state/qwen-q8-k-cooperative-base-signature-edits.json
  adapters/gufo-state/qwen-q8-k-cooperative-native-signature-edits.json
  third_party/gufo/qwen-q8-k-cooperative.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  cmake/qwen-q8-cu-mode.cmake
  src/models/qwen_q8_cu_submit.c
  src/models/qwen_q8_cu_policy.c
  kernels/hip/qwen_flash/q8_cu_residency.hip
  adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json
  third_party/gufo/qwen-q8-cu-mode.json
  tools/qualification/q8-cu-mode-compose.py
  tools/qualification/q8-subwave-pairs-compose.py
  tools/qualification/q8-cu-mode-probe.h
  tools/qualification/q8-compact-scales-binding.h
  tools/qualification/q8-k-row-pairs-binding.h)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  tools/qualification/q8-cu-mode-probe.hip
  tools/qualification/q8-weight-cache-hint-probe.hip)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  tools/qualification/q8-weight-cache-hint-compose.py
  tools/qualification/q8-weight-cache-hint-probe.h
  tools/qualification/q8-weight-cache-hint-loads.h
  third_party/gufo/qwen-q8-weight-hint.json)
# Opt-in qualifier source/provenance is hashed, not compiled or model-selected.
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/q2_pair_load.hip
  third_party/gufo/qwen-q2-pair-load.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/q2_live_act.hip
  third_party/gufo/qwen-q2-live-act.json)

list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-q2-live-act-candidate-edits.json
  adapters/gufo-state/qwen-q2-live-act-base-signature-edits.json
  adapters/gufo-state/qwen-q2-live-act-grouped-signature-edits.json
  adapters/gufo-state/qwen-q2-live-act-native-signature-edits.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/iq2_halfwave.hip
  third_party/gufo/qwen-iq2-halfwave.json)

# Private fixed-surface instance and common session entry are part of identity.
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/hip_qwen_iq2_header_reuse_model.h
  src/models/qwen_iq2_header_reuse_submit.c
  kernels/hip/qwen_flash/iq2_header_reuse_residency.hip
  cmake/qwen-iq2-header-reuse-model.cmake
  adapters/gufo-state/qwen-iq2-header-reuse-model-entry-edits.json
  third_party/gufo/qwen-iq2-header-reuse-model.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/hip_qwen_q2_reuse4_model.h
  src/models/qwen_q2_reuse4_submit.c
  kernels/hip/qwen_flash/q2_reuse4_residency.hip
  cmake/qwen-q2-reuse4-model.cmake
  tools/qualification/q2-reuse4-compose.py
  tools/qualification/q2-reuse4-map.h
  tools/qualification/q2-grid4-map.h
  adapters/gufo-state/qwen-q2-reuse4-model-entry-edits.json
  third_party/gufo/qwen-q2-reuse4-model.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/q2_code_model_entry.hpp
  kernels/hip/qwen_flash/q2_code_address.hip
  adapters/gufo-state/qwen-q2-code-address-model-entry-edits.json
  kernels/hip/qwen_flash/q2_fixed_surface.hip
  adapters/gufo-state/qwen-q2-model-entry-candidate-edits.json
  third_party/gufo/qwen-q2-fixed-surface.json)

# Qualified component and actual adjacent-consumer contract share receipts.
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  include/lie/qwen_hc_moe_next.h kernels/hip/qwen_flash/hc_moe_half_body.inc
  include/lie/qwen_hc_q8_norm_view.h
  kernels/hip/qwen_flash/hc_q8_register_even.hpp)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-hc-moe-next-candidate-edits.json)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  include/lie/qwen_hc_mix_parallel.h
  kernels/hip/qwen_flash/hc_norm.hpp
  kernels/hip/qwen_flash/hc_mix_parallel.hpp
  kernels/hip/qwen_flash/hc_mix_parallel_epilogue.inc)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-hc-mix-parallel-candidate-edits.json
  third_party/gufo/qwen-hc-mix-parallel.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-hc-q8-norm-view-candidate-edits.json
  adapters/gufo-state/qwen-hc-q8-register-even-candidate-edits.json)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_indexer_pair.c
  src/models/qwen_indexer_reuse.c src/models/qwen_indexer_mark.c
  src/models/qwen_indexer_packed.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_indexer_pair.h
  include/lie/qwen_indexer_reuse.h include/lie/qwen_indexer_mark.h
  include/lie/qwen_indexer_packed.h)
# The numerical instance/caller remain diagnostic-only until model admission.
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/qwen_indexer_pair.h
  src/models/qwen_indexer_pair.c kernels/hip/qwen_flash/indexer_query_pair.hip
  kernels/hip/qwen_flash/indexer_float_carry.hip
  include/lie/qwen_indexer_reuse.h src/models/qwen_indexer_reuse.c
  kernels/hip/qwen_flash/indexer_reuse_compare.hip
  kernels/hip/qwen_flash/indexer_reuse_model_entry.inc
  adapters/gufo-state/qwen-indexer-pair-candidate-edits.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/qwen_indexer_mark.h
  src/models/qwen_indexer_mark.c kernels/hip/qwen_flash/indexer_word_model.hip
  kernels/hip/qwen_flash/indexer_word_model_entry.inc
  adapters/gufo-state/qwen-indexer-word-candidate-edits.json)
if(LIE_QWEN_INDEXER_PACKED_F16_SCREEN)
  list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/qwen_indexer_packed.h
    src/models/qwen_indexer_packed.c kernels/hip/qwen_flash/indexer_packed_f16.hip
    kernels/hip/qwen_flash/indexer_packed_bounds.hpp
    adapters/gufo-state/qwen-indexer-packed-f16-edits.json)
endif()

# R323/R327-qualified BN128 producer: shared ordinary-prefill policy. The
# distinct BN64 and interval experiments remain private and unselected.
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_iq2_commit.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_iq2_commit.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES include/lie/qwen_iq2_commit.h
  src/models/qwen_iq2_commit.c kernels/hip/qwen_flash/iq2_direct_commit.hip
  kernels/hip/qwen_flash/iq2_narrow_commit.hip
  adapters/gufo-state/qwen-iq2-direct-commit-candidate-edits.json
  adapters/gufo-state/qwen-iq2-narrow-commit-candidate-edits.json
  adapters/gufo-state/qwen-iq2-paired-wave-candidate-edits.json
  tools/qualification/iq2-paired-wave-probe.h
  tools/qualification/iq2-paired-wave-probe.hip
  third_party/gufo/qwen-iq2-direct-commit.json)
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/hc_moe_register_even.hpp
  kernels/hip/qwen_flash/hc_moe_issue_fence.hpp
  kernels/hip/qwen_flash/hc_moe_balanced.hpp
  kernels/hip/qwen_flash/hc_moe_balanced_map.h
  kernels/hip/qwen_flash/hc_moe_balanced_prepare.inc
  kernels/hip/qwen_flash/hc_moe_model_entry.inc
  kernels/hip/qwen_flash/hc_moe_register_even_map.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-hc-moe-register-even-candidate-edits.json
  third_party/gufo/qwen-hc-moe-balanced.json)

# Private publication instance shares one body between model and qualifier.
list(APPEND LIE_QWEN_NUMERICAL_CONTRACT_FILES
  kernels/hip/qwen_flash/hc_down_half_only.hpp)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  adapters/gufo-state/qwen-hc-down-half-only-candidate-edits.json
  third_party/gufo/qwen-hc-down-half-only.json)

list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_hc_half_only.c)
list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_q8_generic_cu.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/qwen_q8_generic_cu.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_q8_generic_cu.h src/models/qwen_q8_generic_cu.c
  src/models/qwen_q8_generic_cu_submit.c
  kernels/hip/qwen_flash/q8_generic_cu_residency.hip
  tools/qualification/q8-generic-cu-model-compose.py)

# The qualified attention caller and borrowed enqueue contract are shared by
# bench/server; normal target definitions retain unsupported native fallbacks.
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  kernels/hip/qwen_flash/attention_fixed_surface.hip
  adapters/gufo-state/qwen-attention-fixed-surface-candidate-edits.json
  third_party/gufo/qwen-attention-fixed-surface.json)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  include/lie/qwen_gdn_pair.h adapters/hip/qwen-gdn-pair.inc
  adapters/gufo-state/qwen-mtp-deferred-pair-edits.json
  adapters/hip/qwen-rollback-views.inc adapters/gufo-state/qwen-mtp-first-view-edits.json
  adapters/gufo-state/qwen-mtp-target-q8-output-edits.json
  adapters/gufo-state/qwen-mtp-target-hc-up-edits.json)
