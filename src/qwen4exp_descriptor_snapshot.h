/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_DESCRIPTOR_SNAPSHOT_H
#define LIE_QWEN4EXP_DESCRIPTOR_SNAPSHOT_H
/* Runtime-private immutable descriptor snapshot. Weight/storage loans remain
 * owned by their original runtime owners. No State or workspace binding may
 * be saved here; those bindings must be refreshed for every admitted window. */
#include "lie/cuda_qwen4exp_graph_init.h"
#include <string.h>
/* A joined decode has one query row per request, never the serial prompt's
 * tiled QSA control. Persistent backing spans remain owned by graph storage. */
static inline lie_cuda_qwen4exp_graph_init_options lie_qwen4exp_cohort_graph_options(
    const lie_cuda_qwen4exp_graph_init_options *storage,uint32_t slots) {
    lie_cuda_qwen4exp_graph_init_options out=*storage;
    out.rows=slots;out.head_rows=slots;out.qsa_tile_rows=0;
    out.tile_control=(lie_cuda_span){0};return out;
}
typedef struct {
    lie_cuda_qwen4exp_decoder_layer layers[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_recurrent_layer_args recurrent[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_attention_layer_args attention[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_ple_args ple;
    lie_cuda_qwen4exp_compute_args compute;
} lie_qwen4exp_descriptor_snapshot;
static inline void lie_qwen4exp_descriptor_copy(
    lie_cuda_qwen4exp_decoder_layer *layers,
    lie_cuda_qwen4exp_recurrent_layer_args *recurrent,
    lie_cuda_qwen4exp_attention_layer_args *attention,
    lie_cuda_qwen4exp_ple_args *ple,lie_cuda_qwen4exp_compute_args *compute,
    const lie_cuda_qwen4exp_decoder_layer *from_layers,
    const lie_cuda_qwen4exp_recurrent_layer_args *from_recurrent,
    const lie_cuda_qwen4exp_attention_layer_args *from_attention,
    const lie_cuda_qwen4exp_ple_args *from_ple,
    const lie_cuda_qwen4exp_compute_args *from_compute) {
    memcpy(layers,from_layers,sizeof(*layers)*LIE_QWEN4EXP_Q2_LAYERS);
    memcpy(recurrent,from_recurrent,sizeof(*recurrent)*LIE_QWEN4EXP_Q2_LAYERS);
    memcpy(attention,from_attention,sizeof(*attention)*LIE_QWEN4EXP_Q2_LAYERS);
    *ple=*from_ple;*compute=*from_compute;
    compute->decoder.layers=layers;compute->decoder.ple=ple;
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT)
            layers[i].operation.recurrent=&recurrent[i];
        else layers[i].operation.attention=&attention[i];
    }
}
#endif
