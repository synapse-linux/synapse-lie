/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_ADMISSION_H
#define LIE_CUDA_QWEN4EXP_ADMISSION_H
#include "lie/cuda_qwen4exp_resources.h"
#include "lie/cuda_qwen4exp_runtime.h"
#include "lie/memory_live.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared model admission, used before payload loading by every core client.
 * Sampler and client buffers are explicit parts of the same memory budget. */
typedef struct {
    uint32_t context,chunk,outputs,sessions,kv_bits,io_workers,prompt_count;
    uint32_t expert_decode_grouped,shared_expert_fusion,gdn_projection_fusion,qsa_projection_fusion;
    uint32_t ple_read_ahead,packed_gate_up_prefill,packed_down_prefill;
    uint32_t packed_expert_decode,packed_dense_decode,packed_joint_decode,packed_gate_up_kind;
    uint64_t memory_budget,host_budget,workspace_budget,fp8_prefill_budget;
    uint64_t sampler_device_budget,sampler_pinned_budget,sampler_metadata_budget;
    uint64_t client_host_bytes;
} lie_cuda_qwen4exp_admission_options;
/* Internal policy sentinel: resolve joint packing from the dense and phase
 * selections. Explicit diagnostic OFF/ON remain 0/1. Never passed to weights. */
#define LIE_QWEN4EXP_PACKED_JOINT_AUTO 2u
/* C17 policy shared by serving and diagnostic clients; no CUDA calls or model
 * access. Callers set request geometry and resource limits, not kernel defaults. */
/* The retained ABI field fp8_prefill_budget must be zero. Model admission
 * preserves original weight precision on both bench and serving paths. */
lie_cuda_qwen4exp_admission_options lie_cuda_qwen4exp_policy_defaults(void);
/* Resolves dependent selections before memory planning. Output is unchanged
 * on refusal; input and output may alias. SSD persistence is outside this policy. */
lie_status lie_cuda_qwen4exp_policy_resolve(
    const lie_cuda_qwen4exp_admission_options *,
    lie_cuda_qwen4exp_admission_options *,lie_error *);
typedef struct {
    lie_cuda_qwen4exp_admission_options resolved;
    lie_cuda_qwen4exp_resources_options resources;
    lie_cuda_qwen4exp_runtime_options runtime;
    lie_cuda_qwen4exp_weights_sizes weights;
    lie_cuda_qwen_state_sizes state;
    lie_cuda_qwen4exp_graph_storage_sizes graph;
    lie_qwen4exp_ple_table_sizes ple;
    lie_qwen4exp_ple_pipeline_sizes pipeline;
    lie_memory_live_observation observation;
    int device,sms;
    size_t io_bytes;
    uint64_t packed_gate_up_bytes,packed_down_bytes;
    uint64_t device_accounted,host_accounted,combined_accounted,total_budget,total_host_budget;
    uint64_t gdn_prefill_charge_bytes,native_f32_charge_bytes,shared_pair_charge_bytes;
} lie_cuda_qwen4exp_admission;
/* Creator/current-device call: observes memory, prepares launch metadata and
 * admits weights, all states, graph, workspace, SSD readers and client buffers.
 * Reads GGUF metadata only; performs no model forward or payload conversion.
 * No HTTP/bench policy. Output remains unchanged on refusal. */
lie_status lie_cuda_qwen4exp_admit(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_admission_options *,const char *reserve_gib,
    lie_cuda_qwen4exp_admission *,lie_error *);
/* Create resources from the same complete admission used by every client. */
lie_status lie_cuda_qwen4exp_resources_create_admitted(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_admission *,lie_cuda_qwen4exp_resources **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
