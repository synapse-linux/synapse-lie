/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DRAFT_PACKET_INTERNAL_H
#define LIE_CUDA_DRAFT_PACKET_INTERNAL_H
#include "lie/cuda_draft_packet.h"
#include <pthread.h>
typedef enum {
    LIE_PACKET_FILTER,LIE_PACKET_F32,LIE_PACKET_INDEX_F32,
    LIE_PACKET_COLUMN_F32,LIE_PACKET_CAT,LIE_PACKET_STATUS
} lie_cuda_draft_packet_op;
typedef struct {
    lie_cuda_draft_packet_layout layout;
    lie_cuda_span source,arena,guard;
    uint32_t source_rows,selected[16],serial_greedy;
    void *stream;
} lie_cuda_draft_packet_launch_args;
struct lie_cuda_draft_packet {
    pthread_t owner;int device;
    lie_cuda_memory *memory;void *stream;uint32_t pinned,failed,busy,serial;
    lie_draft_sampling sampling[16];
    lie_draft_sampler *sampler;
    lie_cuda_topk_device topk_device;
    lie_cuda_row_reduce_device reduce_device;
    lie_cuda_topk_scan_plan scan[16];
    lie_cuda_draft_packet_sizes sizes;
    lie_cuda_span arena,scan_scratch,host;
    int32_t *columns;
    lie_cuda_draft_packet_launch_args args;
    uint32_t slots[16];uint64_t positions[16];
};
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_draft_packet_launch(uint32_t,const lie_cuda_draft_packet_launch_args *,lie_error *);
lie_status lie_cuda_draft_initial_packet_launch(const lie_cuda_draft_packet_launch_args *,lie_error *);
#ifdef __cplusplus
}
#endif
lie_status lie_cuda_draft_packet_check(lie_cuda_draft_packet *,uint32_t,lie_error *);
static inline lie_cuda_span lie_packet_slice(lie_cuda_span s,uint64_t offset,uint64_t bytes) {
    if(!s.data || !bytes || offset>s.bytes || bytes>s.bytes-offset)return (lie_cuda_span){0};
    return (lie_cuda_span){(char *)s.data+offset,bytes};
}
#endif
