/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_INTERNAL_H
#include "lie/cuda_qwen_serial.h"
#include "cuda_qwen_collective_internal.h"
#include "cuda_qwen_serial_resources_internal.h"
#include "cuda_qwen_serial_graphs_internal.h"
struct lie_cuda_qwen_serial {
    lie_cuda_qwen_collective compute;
    lie_cuda_qwen_serial_options options;
    lie_cuda_qwen_serial_sizes sizes;
    lie_cuda_qwen_serial_resources *resources;
    lie_cuda_qwen_serial_resource_ticket resource_ticket;
    struct lie_cuda_qwen_serial *parent,*children,*next;
    int32_t *tokens;
    uint32_t children_count,resource_borrowed,pipeline_pinned,memory_pinned,weights_pinned,extra_charged,attached,closing,drained;
    lie_cuda_qwen_serial_phase phase;
    uint32_t role,rows,logits,ids_staged,output_borrowed,diagnostic_queued,finish_queued;
    uint64_t generation,windows,commits,ple_reads,prefetches,stage_queries;
    uint64_t frontier_generation,frontier_completed,commit_generation,commit_completed;
    uint64_t family_device_bytes,family_pinned_bytes,family_metadata_bytes;
    lie_qser_graphs *graphs;
};
/* Capturable compute only; IDs/PLE/MTP staging remains outside the graph.
 * The original completion bridge is borrowed only at a missing-key warmup
 * boundary. ready0 retains all resources; hot replay adds no HOST frontier.
 * mtp selects the original mbuf last_only=True,logits=True compute. The full
 * serial request still has to adopt that private MTP dispatch. */
lie_status lie_qser_graph_step(lie_cuda_qwen_serial *,uint32_t mtp,uint32_t *ready,lie_error *);
lie_status lie_qser_graph_abort(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_qser_graph_close(lie_cuda_qwen_serial *,lie_error *);
#endif
