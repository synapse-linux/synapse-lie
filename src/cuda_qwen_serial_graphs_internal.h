/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_GRAPHS_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_GRAPHS_INTERNAL_H
#include "lie/cuda_qwen_serial_graphs.h"
typedef struct {
    /* Original tensors belong to the enclosing retained serial owner. */
    lie_cuda_graph_capture capture;
    uint32_t rows,parity,context,mtp;
} lie_qser_graph_entry;
typedef struct {
    lie_cuda_qwen_serial_graph_layout layout;
    lie_cuda_qwen_serial_graph_phase phase;
    lie_qser_graph_entry *entries,*active;
    lie_cuda_graph_context *runtime;
    lie_cuda_completion_ticket frontier;
    uint32_t capture_open,frontier_owned;
    uint64_t captures,replays,eager_warmups;
} lie_qser_graphs;
#endif
