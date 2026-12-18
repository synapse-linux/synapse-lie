/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_CYCLE_INTERNAL_H
#define LIE_CUDA_GDN_CYCLE_INTERNAL_H
#include "lie/cuda_gdn_cycle.h"
#include "lie/cuda_window_shift.h"
typedef struct {
    lie_cuda_gdn_cycle_sizes sizes;
    uint64_t q,k,v,g,beta,projection,y,out,xs,integers,pointers;
    uint64_t key_bytes,value_bytes,gate_bytes,projection_bytes,i32_bytes,i64_bytes,commit_counts;
} lie_cuda_gdn_cycle_layout;
typedef enum { LIE_GDN_CYCLE_IDLE,LIE_GDN_CYCLE_ACTIVE,LIE_GDN_CYCLE_SEALED,LIE_GDN_CYCLE_READY,
               LIE_GDN_CYCLE_ACCEPTING,LIE_GDN_CYCLE_ACCEPT_SEALED,LIE_GDN_CYCLE_FAILED } lie_gdn_cycle_phase;
/* All mutable submissions and completion loans belong to one round. The
 * fixed geometry, CUDA queue and allocation factories belong to the owner. */
typedef struct {
    lie_gdn_cycle_phase phase;
    lie_pending_rows_ticket ticket;
    lie_cuda_gdn_pending *binding;
    lie_cuda_gdn_pending_view tables;
    lie_cuda_gdn_cycle_fields fields;
    lie_cuda_span common_guard,temporary_y,table_host[3];
    lie_cuda_span destination_convolution,destination_recurrent;
    uint32_t outcome,same_guard,convolution_attempted,paired;
    void *event,*host;
} lie_cuda_gdn_round;
struct lie_cuda_gdn_cycle {
    lie_pending_rows *core;
    lie_pending_rows_options options;lie_cuda_gdn_cycle_layout layout;
    uint32_t nk,nv;int device;
    lie_cuda_span arena;
    lie_cuda_gdn_round round;
    lie_cuda_gdn_y_factory factory;uint32_t factory_active;
    lie_cuda_gdn_table_factory table_factory;
    lie_cuda_gdn_tree_launch io_launch,tree_launch;
    lie_cuda_window_shift_launch window_launch;
    void *stream;
};
lie_status lie_cuda_gdn_cycle_layout_plan(const lie_pending_rows_options *,uint32_t,uint32_t,
                                         lie_cuda_gdn_cycle_layout *,lie_error *);
void lie_cuda_gdn_cycle_layout_fields(const lie_cuda_gdn_cycle_layout *,const lie_pending_rows_options *,
                                       uint64_t *,uint64_t *);
#endif
