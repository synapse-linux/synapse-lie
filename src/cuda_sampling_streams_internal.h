/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SAMPLING_STREAMS_INTERNAL_H
#define LIE_CUDA_SAMPLING_STREAMS_INTERNAL_H
#include "lie/cuda_sampling_streams.h"
#include <pthread.h>
enum {
    LIE_SS_CAT,LIE_SS_F32,LIE_SS_REDUCE,LIE_SS_TOPK,LIE_SS_SCAN,LIE_SS_GUARD,
    LIE_SS_VALUES=6,LIE_SS_IDS=22,
    LIE_SS_NSCALED=38,LIE_SS_NA,LIE_SS_NB,LIE_SS_NROWTOP,LIE_SS_NTOP,
    LIE_SS_NINDEX,LIE_SS_NREDUCE,LIE_SS_NVALUES,LIE_SS_NINDICES,
    LIE_SS_NTOPK,LIE_SS_NSCAN,LIE_SS_NSORTVAL,LIE_SS_NSORTID,
    LIE_SS_NSORTSCR,LIE_SS_NPRIMARY,LIE_SS_NSEGMENT,LIE_SS_NGATHER,
    LIE_SS_NIDS,LIE_SS_NKEPT,LIE_SS_NPAD,LIE_SS_NPADVAL,LIE_SS_NPADID,
    LIE_SS_NPADKEPT,LIE_SS_NSUM,LIE_SS_NSHARD,LIE_SS_NPACKET,LIE_SS_ROLES
};
enum {LIE_SS_HSTATUS,LIE_SS_HIDS,LIE_SS_HVALUES,LIE_SS_HSHARD,LIE_SS_HPACKET,LIE_SS_HOST_ROLES};
typedef struct {lie_cuda_topk_scan_plan scan[2];lie_cuda_sort_sdk_plan sort[2];} lie_ss_nucleus_sdk;
typedef struct {
    uint32_t candidates,max_rows;
    lie_cuda_topk_scan_plan *scan;
} lie_ss_group_storage;
typedef struct {
    uint32_t storage;
    lie_cuda_cat_input inputs[LIE_DRAFT_MAX_SLOTS];
    lie_cuda_cat_args cat;
    lie_cuda_pointwise_args cast,fill;
    lie_cuda_reduce_args reduce;
    lie_cuda_topk_args topk;
    lie_cuda_span ids,values;
} lie_ss_group_frame;
struct lie_cuda_sampling_streams {
    pthread_t owner;int device;
    lie_cuda_memory *memory;void *stream;
    lie_cuda_completion *completion;
    lie_cuda_completion_ticket completion_ticket;
    uint32_t pinned;
    lie_cuda_sampling_streams_options options;
    lie_cuda_sampling_streams_sizes sizes;
    lie_cuda_sampling_streams_status status;
    lie_draft_sampling sampling[LIE_DRAFT_MAX_SLOTS],selected[LIE_DRAFT_MAX_SLOTS];
    lie_cuda_topk_device topk_device;
    lie_cuda_row_reduce_device reduce_device;
    lie_ss_group_storage storage[LIE_DRAFT_MAX_SLOTS];
    lie_ss_nucleus_sdk *nucleus_sdk;
    lie_cuda_nucleus_flow *nucleus;
    lie_cuda_nucleus_flow_ticket nucleus_ticket;
    size_t nucleus_metadata;
    lie_choose_rows *choose;
    lie_cuda_span arena,host,logits,guard;
    uint64_t bytes[LIE_SS_ROLES],offsets[LIE_SS_ROLES];
    uint64_t host_bytes[LIE_SS_HOST_ROLES],host_offsets[LIE_SS_HOST_ROLES];
    double *host_values;
    uint64_t host_value_bytes;
    uint64_t *positions;
    int32_t *picks;
    lie_nucleus_pick *nucleus_picks;
    lie_sampling_groups groups;
    lie_ss_group_frame frames[LIE_DRAFT_MAX_SLOTS];
    uint32_t single,ids_retired,values_retired;
    uint64_t nucleus_frontiers;
};
lie_status lie_ss_check(lie_cuda_sampling_streams *,uint32_t,lie_error *);
lie_cuda_span lie_ss_device(lie_cuda_sampling_streams *,uint32_t,uint64_t);
lie_cuda_span lie_ss_host(lie_cuda_sampling_streams *,uint32_t,uint64_t);
lie_status lie_ss_nucleus_options(lie_cuda_sampling_streams *,uint32_t,lie_cuda_span,lie_cuda_span,lie_cuda_nucleus_flow_options *,lie_error *);
lie_status lie_ss_resources(lie_cuda_sampling_streams *,lie_error *);
#endif
