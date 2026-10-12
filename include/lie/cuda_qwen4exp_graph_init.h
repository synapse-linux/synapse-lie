/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_GRAPH_INIT_H
#define LIE_CUDA_QWEN4EXP_GRAPH_INIT_H
#include "lie/cuda_qwen4exp_compute.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI 3u
#define LIE_CUDA_QWEN4EXP_GRAPH_STATUS_WORDS 101u

typedef struct {
    uint32_t abi_version,struct_bytes,rows,head_rows;
    uint32_t kv_bits,qsa_tile_rows,output_f32,reserved;
    void *stream;
    lie_cuda_gdn_launch gdn_launch;
    /* Caller-owned window and static QSA inputs. H/PSS and logits are device
     * spans; ple_words_host is pinned HOST memory; status_words is a device
     * array of LIE_CUDA_QWEN4EXP_GRAPH_STATUS_WORDS U32 values. */
    lie_cuda_span h,pss,logits,ple_words_host,inverse_frequency,tile_control,
                  status_words;
} lie_cuda_qwen4exp_graph_init_options;

typedef struct {
    uint64_t h_bytes,pss_bytes,logits_bytes,ple_words_host_bytes;
    uint64_t inverse_frequency_bytes,tile_control_bytes,status_words_bytes;
} lie_cuda_qwen4exp_graph_init_sizes;

/* Exact persistent per-window storage required by the TensorFold AR graph.
 * It excludes model weights, dynamic state/cache and interval-colored layer
 * scratch (see cuda_qwen4exp_workspace.h). A null stream is allowed for this
 * metadata-only plan; graph construction still requires its execution stream. */
lie_status lie_cuda_qwen4exp_graph_init_plan(
    const lie_qwen4exp_gguf *,const lie_cuda_qwen4exp_graph_init_options *,
    lie_cuda_qwen4exp_graph_init_sizes *,lie_error *);

/* Construct the static descriptors for the validated 48-layer Antirez graph.
 * This removes hand-built per-layer operation descriptors: weights, active
 * state, and transient scratch are then bound by their existing owners. The
 * launch geometry and inverse frequencies are supplied by the device owner;
 * no CUDA call, allocation or model payload read occurs here. The three
 * operation arrays are indexed by model layer; unused-kind entries are zero. */
lie_status lie_cuda_qwen4exp_graph_init(
    const lie_qwen4exp_gguf *,const lie_cuda_qwen4exp_weights *,
    const lie_cuda_qwen4exp_graph_init_options *,
    lie_cuda_qwen4exp_decoder_layer *,
    lie_cuda_qwen4exp_recurrent_layer_args [LIE_QWEN4EXP_Q2_LAYERS],
    lie_cuda_qwen4exp_attention_layer_args [LIE_QWEN4EXP_Q2_LAYERS],
    lie_cuda_qwen4exp_ple_args *,lie_cuda_qwen4exp_compute_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
