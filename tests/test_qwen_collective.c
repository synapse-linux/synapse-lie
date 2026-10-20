/* SPDX-License-Identifier: MIT */
/* Actual collective/State/allocator owners, inert DEVICE endpoints. Tests
 * composition, ownership and launch geometry; never numerical CPU inference. */
#define LIE_QWEN_GDN_FIXTURE_MAIN prior_gdn_main
#define __wrap_calloc prior_collective_calloc
#define cudaMemcpyAsync prior_copy
#define cudaFree prior_free
#define cudaEventQuery prior_event_query
#define cudaEventRecord prior_event_record
#define lie_cuda_gdn_io_enqueue prior_io_enqueue
#define lie_cuda_gdn_io_guard_enqueue prior_io_guard
#define lie_cuda_gdn_tree_enqueue prior_tree_enqueue
#define lie_cuda_gdn_tree_guard_enqueue prior_tree_guard
#define LIE_COLLECTIVE_FIXTURE 1
#include "test_qwen_gdn.c"
#undef __wrap_calloc
#undef cudaMemcpyAsync
#undef cudaFree
#undef cudaEventQuery
#undef cudaEventRecord
#undef lie_cuda_gdn_io_enqueue
#undef lie_cuda_gdn_io_guard_enqueue
#undef lie_cuda_gdn_tree_enqueue
#undef lie_cuda_gdn_tree_guard_enqueue
#include "cuda_qwen_collective_internal.h"
#include "cuda_output_projection.h"
#include "lie/cuda_copy.h"
#include "lie/cuda_qwen_cache_prefix.h"
#include "lie/cuda_ple.h"
#include "lie/cuda_mtp_input.h"
#include "lie/qwen_mtp_weights.h"
#include "cuda_draft_packet_internal.h"
#include "cuda_index_internal.h"
#include "cuda_sampling_streams_internal.h"
#include <math.h>
#include <sys/eventfd.h>
#include <unistd.h>
static unsigned main_heap_calls;
void *__wrap_calloc(size_t n,size_t m) {++main_heap_calls;return prior_collective_calloc(n,m);}
static lie_qwen_mlx_config cfg;
static lie_qwen_layer_weights host_layers[4];
static lie_cuda_qwen_layer_weights device_layers[4];
static lie_cuda_qwen_global_weights globals;
static lie_cuda_qwen_mtp_weights mtp_weights;
static lie_cuda_qwen_draft_weights draft_weights;
static lie_qwen_mtp_weight_view mtp_view;
static lie_qcol_batch *mtp_active;
static lie_cuda_qwen_collective *absorb_owner;
static lie_cuda_qwen_collective *draft_owner;
static lie_cuda_qwen_collective *verify_owner;
static lie_cuda_sampling_streams *main_sampling;
static lie_cuda_qwen_collective *ple_stage_owner;
static uint32_t ple_stage_ids,ple_stage_gathers,ple_stage_copies;
static uint32_t ple_table_bits=4;
static void ple_stage_copy(void *dst,const void *src,size_t bytes,int kind) {
    if(!ple_stage_owner || kind!=cudaMemcpyHostToDevice)return;
    lie_qcol_batch *b=ple_stage_owner->batch+1;
    if(dst==b->b.tensors[LIE_QWB_IDS].data) {assert(!ple_stage_ids && bytes==(size_t)b->rows*4);++ple_stage_ids;return;}
    unsigned host[]={LIE_QWB_PLE_HW,LIE_QWB_PLE_HS,LIE_QWB_PLE_HB},device[]={LIE_QWB_PLE_W,LIE_QWB_PLE_S,LIE_QWB_PLE_B};
    uint32_t planes=ple_table_bits==16?1:3;
    uint64_t widths[]={ple_table_bits==16?cfg.ple_dim*2:cfg.ple_dim/2,cfg.ple_dim/16,cfg.ple_dim/16};
    if(ple_table_bits==16) {host[0]=LIE_QWB_PLE_HV;device[0]=LIE_QWB_PLE_V;}
    for(unsigned k=0;k<planes;++k) {
        uintptr_t at=(uintptr_t)dst,base=(uintptr_t)b->b.tensors[device[k]].data;
        if(at<base || at-base>=b->b.tensors[device[k]].bytes)continue;
        unsigned segment=ple_stage_copies/planes;assert(segment<b->count && ple_stage_ids==1 && ple_stage_gathers==segment+1 && k==ple_stage_copies%planes);
        lie_qcol_segment s=b->segments[segment];assert(at-base==(uint64_t)s.at*widths[k] && bytes==(size_t)s.rows*widths[k]);
        assert(src==(const char *)b->b.tensors[host[k]].data+(size_t)s.at*widths[k]);
        /* Every HOST component is ready before the first DEVICE copy. */
        for(unsigned j=0;j<planes;++j) {
            const unsigned char *data=(const unsigned char *)b->b.tensors[host[j]].data+(size_t)s.at*widths[j];
            for(size_t i=0;i<(size_t)s.rows*widths[j];++i)assert(data[i]==(unsigned char)(17+segment*3+j));
        }
        ++ple_stage_copies;return;
    }
}
static int main_sample_read(void *,const void *,size_t);
lie_status lie_cuda_index_i64_launch(const lie_cuda_index_args *a,const lie_cuda_index_sizes *z,lie_error *e) {
    (void)e;assert(z->block_threads==128 && z->thread_work==4 && a->elements==z->elements);++queued;return LIE_OK;
}
static uint32_t verify_positions[16],verify_shifts[16];
static unsigned draft_source_kind[16],draft_source_row[16],draft_source_count;
static unsigned fail_completion_arm,fail_completion_observe,draft_status_fault;
static unsigned packet_ops[16],packet_op_count,packet_fail,packet_reads,packet_queries,packet_sdk_fail,packet_bad_column;
static lie_cuda_draft_packet_launch_args packet_args;
static lie_draft_pick packet_choices[16];
lie_status __real_lie_draft_sampler_pick(lie_draft_sampler *,const uint32_t *,const uint64_t *,const lie_draft_candidates *,uint32_t,lie_draft_pick *,lie_error *);
lie_status __wrap_lie_draft_sampler_pick(lie_draft_sampler *s,const uint32_t *slots,const uint64_t *positions,const lie_draft_candidates *rows,uint32_t n,lie_draft_pick *out,lie_error *e) {
    lie_status r=__real_lie_draft_sampler_pick(s,slots,positions,rows,n,out,e);
    if(r==LIE_OK) {assert(n<=16);memcpy(packet_choices,out,(size_t)n*sizeof(*out));}return r;
}
static void packet_event(unsigned op) {assert(packet_op_count<16);packet_ops[packet_op_count++]=op;}
static cudaEvent_t watched_stage;
static unsigned stage_wait,stage_queries,stage_records,fail_stage_query,fail_stage_record,fail_stage_copy,stage_copies,completion_arms;
static unsigned trace_on,trace_count;
static const char *trace[128];
static uint32_t trace_clones[16],trace_sources[16],trace_positions[16],clone_count,source_count,position_count;
static void trace_event(const char *name) {if(trace_on) {assert(trace_count<128);trace[trace_count++]=name;}}
static int mtp_instrumented(void) {return mtp_active && (!absorb_owner || absorb_owner->absorb_staged);}
static unsigned mtp_norms,mtp_adds,mtp_readouts,mtp_f32,mtp_selections;
static lie_cuda_qmm_args mtp_mm[32];static unsigned mtp_mm_count;
static lie_cuda_qwen_ple_weights ple_weights;
static lie_qwen_ple_weight_layout ple_layout;
static lie_qwen_ngram *ngram;
static uint64_t live_room=UINT64_C(64)<<30;
/* The pool's segments use legacy cudaMalloc/cudaFree. A real cudaFree
 * synchronizes their device use; emulate that API effect, without inserting
 * a production stream drain or weakening HOST-pointer retirement checks. */
cudaError_t cudaFree(void *v) {queued=0;return prior_free(v);}
/* Only the backend observation is inert. Actual policy/gate, cache storage,
 * shared allocator and collective owner run unchanged in this HOST test. */
lie_status lie_cuda_memory_live_snapshot(lie_cuda_memory *m,const lie_memory_live_options *o,lie_memory_live_result *out,lie_error *e) {
    assert(m && o && o->abi_version==1 && o->struct_bytes==sizeof(*o));
    lie_cuda_memory_status s;lie_status r=lie_cuda_memory_snapshot(m,&s,e);if(r!=LIE_OK)return r;assert(s.pins);
    *out=(lie_memory_live_result){.available_bytes=live_room,.live_bytes=live_room};return LIE_OK;
}
static unsigned weight_pins,pipeline_pins,embeds,moes,chains,trees,attentions,heads,convs,wait_io,wait_gpu,fail_model,fail_fill;
static unsigned moe_rows[128],moe_order[128],mm_count;
static unsigned read_order,prefetch_order,gather_order,fail_prefetch;
static void require(lie_status r,const lie_error *e) {
    if(r!=LIE_OK)fprintf(stderr,"Collective fixture: %u: %s\n",r,e?e->message:"");
    assert(r==LIE_OK);
}
static lie_cuda_span fake_span(uint64_t n) {return (lie_cuda_span){fake(n),n};}
lie_status lie_cuda_qwen_cache_prefix_enqueue(const lie_cuda_qwen_cache_prefix_args *a,lie_error *e) {
    (void)e;
    assert(a && a->abi_version==LIE_CUDA_QWEN_CACHE_PREFIX_ABI && a->struct_bytes==sizeof(*a));
    assert(a->source_layout && a->destination_layout && a->source && a->destination);
    assert(a->stream==compute_stream && a->position<=a->source_position && a->position<=a->destination_capacity);
    ++queued;return LIE_OK;
}
cudaError_t cudaDeviceGetAttribute(int *out,int kind,int d) {(void)d;if(fault())return cudaErrorUnknown;*out=kind==cudaDevAttrComputeCapabilityMajor?12:kind==cudaDevAttrComputeCapabilityMinor?1:kind==cudaDevAttrMultiProcessorCount?48:kind==cudaDevAttrMaxRegistersPerMultiprocessor?65536:kind==cudaDevAttrMaxBlocksPerMultiprocessor?32:1536;return cudaSuccess;}
/* Explicit completed packet fixture. Never executes gather, casts, selection,
 * reductions or neural arithmetic on the HOST. DEVICE spans stay inert. */
static cudaError_t packet_fixture_copy(void *dst,const void *src,size_t n) {
    const lie_cuda_draft_packet_layout *z=&packet_args.layout;
    assert((const char *)src==(const char *)packet_args.arena.data+z->packet_offset && n==z->readback_bytes);
    packet_event(8);if(packet_fail==packet_op_count)return cudaErrorUnknown;
    if(z->packet_bytes<(uint64_t)z->rows*(2*(uint64_t)z->k+3)*4) {
        float *row=dst;uint32_t greedy=packet_args.serial_greedy;
        if(greedy){row[0]=2;row[1]=2.03125f;row[2]=(float)(z->columns-1);if(packet_bad_column)row[2]=NAN;}
        else {for(uint32_t j=0;j<z->k;++j){row[j]=2.0f-(float)j*.125f;row[z->k+1+j]=(float)(z->columns-1-j);}row[z->k]=2.03125f;if(packet_bad_column)row[z->k+1]=NAN;}
        memcpy((char *)dst+z->packet_bytes,&draft_status_fault,4);++packet_reads;++queued;return cudaSuccess;
    }
    float *out=dst;uint64_t stride=(uint64_t)z->k*2+3;
    for(uint32_t i=0;i<z->rows;++i) {float *row=out+(uint64_t)i*stride;
        for(uint32_t j=0;j<z->k;++j) {row[j]=2.0f-(float)j*.125f;row[z->k+j]=(float)(z->columns-1-j);}
        row[2*z->k]=2;row[2*z->k+1]=(float)(z->columns-1);row[2*z->k+2]=2.03125f;
        if(packet_bad_column)row[z->k]=NAN;
    }
    memcpy((char *)dst+z->packet_bytes,&draft_status_fault,4);++packet_reads;++queued;return cudaSuccess;
}
/* Symbolic loan/queue endpoint only: DEVICE payload is never dereferenced.
 * Real preservation bits/tree arithmetic remain original-weight GPU gates. */
cudaError_t cudaMemcpy2DAsync(void *dst,size_t dp,const void *src,size_t sp,size_t width,size_t height,int kind,cudaStream_t stream) {
    assert(width && height && width<=dp && width<=sp && stream==compute_stream && kind==cudaMemcpyDeviceToDevice);
    if(fault())return cudaErrorUnknown;
    assert(inside(dst,(height-1)*dp+width) && inside(src,(height-1)*sp+width));++queued;return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t n,int kind,cudaStream_t stream) {
    assert(n && stream==compute_stream);if(fault())return cudaErrorUnknown;
    ple_stage_copy(dst,src,n,kind);
    if(kind==cudaMemcpyDeviceToHost && main_sampling && main_sample_read(dst,src,n))return cudaSuccess;
    if(kind==cudaMemcpyDeviceToHost && n!=4)return packet_fixture_copy(dst,src,n);
    if(draft_owner && kind==cudaMemcpyDeviceToDevice) {
        uintptr_t destination=(uintptr_t)dst,input=(uintptr_t)draft_owner->mtp.b.tensors[LIE_QWB_MTP_IN].data;
        if(destination>=input && destination-input<draft_owner->mtp.b.tensors[LIE_QWB_MTP_IN].bytes) {
            uint64_t wide=(uint64_t)cfg.hidden*cfg.hc_streams*2;uintptr_t source=(uintptr_t)src;
            unsigned found=0;
            for(unsigned role=0;role<2;++role) {
                lie_cuda_span rows=role?draft_owner->mtp.b.tensors[LIE_QWB_STREAMS]:draft_owner->batch[0].b.tensors[LIE_QWB_STREAMS];
                if(source>=(uintptr_t)rows.data && source-(uintptr_t)rows.data<rows.bytes) {
                    assert(draft_source_count<16 && !((source-(uintptr_t)rows.data)%wide));
                    draft_source_kind[draft_source_count]=role;draft_source_row[draft_source_count++]=(unsigned)((source-(uintptr_t)rows.data)/wide);found=1;break;
                }
            }
            assert(found);
        }
    }
    int staging_copy=!absorb_owner;
    if(absorb_owner) {
        lie_qcol_batch *b=&absorb_owner->absorb;
        if(dst==b->b.tensors[LIE_QWB_IDS].data && kind==cudaMemcpyHostToDevice) {staging_copy=1;trace_event("ids");assert(n==(uint64_t)b->rows*4);}
        else if(dst==b->b.tensors[LIE_QWB_LAST].data && kind==cudaMemcpyHostToDevice) {staging_copy=1;trace_event("last");}
        else if(kind==cudaMemcpyDeviceToDevice) {
            uint64_t wide=(uint64_t)cfg.hidden*cfg.hc_streams*2;uintptr_t base=(uintptr_t)absorb_owner->batch[1].b.tensors[LIE_QWB_STREAMS].data;
            unsigned found=0;for(unsigned i=0;i<absorb_owner->options.slots;++i)if(dst==absorb_owner->prompt_lasts[i].data) {staging_copy=1;trace_event("clone");if(trace_on) {assert(clone_count<16 && (uintptr_t)src>=base);trace_clones[clone_count++]=(uint32_t)(((uintptr_t)src-base)/wide);}found=1;break;}
            if(!found && (uintptr_t)dst>=(uintptr_t)b->b.tensors[LIE_QWB_MTP_IN].data && (uintptr_t)dst-(uintptr_t)b->b.tensors[LIE_QWB_MTP_IN].data<b->b.tensors[LIE_QWB_MTP_IN].bytes) {staging_copy=1;trace_event("streams");if(trace_on) {assert(source_count<16 && (uintptr_t)src>=base);trace_sources[source_count++]=(uint32_t)(((uintptr_t)src-base)/wide);}}
        }
    }
    if(watched_stage && staging_copy && (kind==cudaMemcpyHostToDevice || kind==cudaMemcpyDeviceToDevice)) {++stage_copies;if(fail_stage_copy && stage_copies==fail_stage_copy)return cudaErrorUnknown;}
    if(kind==cudaMemcpyDeviceToHost) {assert(inside(src,n) && n==4);*(uint32_t *)dst=draft_owner && src==draft_owner->mtp.flags[0].data?draft_status_fault:0;}
    else if(kind==cudaMemcpyDeviceToDevice)assert(inside(src,n) && inside(dst,n));
    else assert(kind==cudaMemcpyHostToDevice && inside(dst,n));
    ++queued;return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t ev) {
    if(ev!=watched_stage)return prior_event_query(ev);
    assert(ev);++stage_queries;if(fault() || fail_stage_query)return cudaErrorUnknown;
    if(stage_wait) {--stage_wait;return cudaErrorNotReady;}
    return cudaSuccess; /* A staging frontier does not retire later compute. */
}
cudaError_t cudaEventRecord(cudaEvent_t ev,cudaStream_t stream) {
    if(ev==watched_stage) {++stage_records;trace_event("staged");if(fail_stage_record)return cudaErrorUnknown;}
    return prior_event_record(ev,stream);
}
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    assert(mode && *mode==cudaStreamCaptureModeRelaxed);return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
    cudaError_t status=cudaEventQuery(ev);return status==cudaErrorNotReady?cudaErrorUnknown:status;
}
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *w) {(void)w;return (const lie_qwen_model_weights *)&cfg;}
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *w) {(void)w;return &cfg;}
const lie_qwen_layer_weights *lie_qwen_model_weights_layer(const lie_qwen_model_weights *w,uint32_t i) {(void)w;return i<cfg.layers?host_layers+i:NULL;}
const lie_qwen_mtp_weights *lie_qwen_model_weights_mtp(const lie_qwen_model_weights *w) {(void)w;return (const lie_qwen_mtp_weights *)&mtp_view;}
lie_status lie_qwen_mtp_weights_view(const lie_qwen_mtp_weights *w,lie_qwen_mtp_weight_view *out,lie_error *e) {(void)w;(void)e;*out=mtp_view;return LIE_OK;}
const lie_qwen_ple_weights *lie_qwen_model_weights_ple(const lie_qwen_model_weights *w,uint32_t i) {(void)w;assert(!i);return (const lie_qwen_ple_weights *)&ple_layout;}
const lie_qwen_ngram *lie_qwen_ple_weights_ngram(const lie_qwen_ple_weights *w) {(void)w;return ngram;}
uint32_t lie_qwen_ple_weights_table_bits(const lie_qwen_ple_weights *w) {(void)w;return ple_table_bits;}
lie_status lie_qwen_ple_weights_layout(const lie_qwen_ple_weights *w,lie_qwen_ple_weight_layout *out,lie_error *e) {(void)w;(void)e;*out=ple_layout;return LIE_OK;}
lie_status lie_qwen_ple_weights_gather_layout(const lie_qwen_ple_weights *w,uint32_t count,lie_affine4_layout *out,size_t *scratch,lie_error *e) {
    (void)w;(void)e;uint64_t words=(uint64_t)count*cfg.ple_dim/(2*cfg.ngram_heads)/2,params=words/8;
    if(ple_table_bits==16) {words*=4;params=0;}
    *out=(lie_affine4_layout){.words_bytes=words,.scales_offset=words,.biases_offset=words+params,.bytes=words+2*params};*scratch=0;return LIE_OK;
}
const lie_cuda_qwen_global_weights *lie_cuda_qwen_weights_global(const lie_cuda_qwen_weights *w) {(void)w;return &globals;}
const lie_cuda_qwen_mtp_weights *lie_cuda_qwen_weights_mtp(const lie_cuda_qwen_weights *w) {(void)w;return &mtp_weights;}
const lie_cuda_qwen_draft_weights *lie_cuda_qwen_weights_draft(const lie_cuda_qwen_weights *w) {(void)w;return &draft_weights;}
/* Metadata fixture ONLY: original default HOST IDs, not DEVICE map readback. */
lie_status lie_cuda_qwen_weights_draft_map_host(const lie_cuda_qwen_weights *w,const uint32_t **out,uint32_t *count,lie_error *e) {
    (void)w;static uint32_t map[1048576];
    if(!draft_weights.ids.data){*out=NULL;*count=cfg.vocab;return LIE_OK;}
    uint32_t n=draft_weights.head.layout.rows;assert(n<=1048576);
    for(uint32_t i=0;i<n;++i)assert(lie_qwen_draft_default_id(cfg.vocab,i,map+i,e)==LIE_OK);
    *out=map;*count=n;return LIE_OK;
}
lie_status lie_cuda_topk_scan_prepare(const lie_cuda_topk_sizes *z,void *stream,lie_cuda_topk_scan_plan *out,lie_error *e) {
    (void)e;assert(stream==compute_stream);++packet_queries;if(fault())return LIE_BACKEND_FAILED;
    *out=z->multiblock?(lie_cuda_topk_scan_plan){1,sizeof(*out),300400,z->num_blocks,z->blocks_per_slice,4096}:(lie_cuda_topk_scan_plan){0};return LIE_OK;
}
lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *plan,lie_error *e) {(void)e;assert(plan->cub_version==300400);return packet_sdk_fail?LIE_INVALID:LIE_OK;}
lie_status lie_cuda_topk_enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    if(main_sampling && a->input.data==lie_ss_device(main_sampling,LIE_SS_F32,(uint64_t)a->rows*a->columns*4).data) {
        lie_cuda_topk_sizes z;require(lie_cuda_topk_validate(a,&z,e),e);++queued;return LIE_OK;
    }
    lie_cuda_topk_sizes z;require(lie_cuda_topk_validate(a,&z,e),e);assert(a->input.data==(char *)packet_args.arena.data+packet_args.layout.f32_offset);
    packet_event(6);++queued;return packet_fail==packet_op_count?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_topk_i64_enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    lie_cuda_topk_sizes z;require(lie_cuda_topk_i64_validate(a,&z,e),e);++queued;return LIE_OK;
}
lie_status lie_cuda_row_reduce_enqueue(const lie_cuda_row_reduce_args *a,lie_error *e) {
    lie_cuda_row_reduce_sizes z;require(lie_cuda_row_reduce_validate(a,&z,e),e);assert(a->rows==packet_args.layout.rows && a->columns==packet_args.layout.columns);
    packet_event(7);++queued;return packet_fail==packet_op_count?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_row_reduce_enqueue_lse(const lie_cuda_row_reduce_args *a,lie_error *e) {
    lie_cuda_row_reduce_sizes z;require(lie_cuda_row_reduce_validate(a,&z,e),e);assert(a->rows==1 && a->columns==packet_args.layout.columns);
    packet_event(9);++queued;return packet_fail==packet_op_count?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_row_reduce_enqueue_max_index(const lie_cuda_row_reduce_args *a,lie_error *e) {
    lie_cuda_row_reduce_sizes z;require(lie_cuda_row_reduce_validate(a,&z,e),e);assert(a->rows==1 && packet_args.serial_greedy);
    packet_event(10);++queued;return packet_fail==packet_op_count?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_draft_initial_packet_launch(const lie_cuda_draft_packet_launch_args *a,lie_error *e) {
    (void)e;assert(a->layout.rows==1 && a->stream==compute_stream && inside(a->arena.data,a->layout.arena_bytes));
    packet_args=*a;packet_event(11);++queued;return packet_fail==packet_op_count?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_draft_packet_launch(uint32_t op,const lie_cuda_draft_packet_launch_args *a,lie_error *e) {
    (void)e;assert(op<=LIE_PACKET_STATUS && a->stream==compute_stream && inside(a->source.data,a->source.bytes) && inside(a->arena.data,a->layout.arena_bytes));
    assert(inside(a->guard.data,4));packet_args=*a;packet_event(op);++queued;
    return packet_fail==packet_op_count?LIE_BACKEND_FAILED:LIE_OK;
}
const lie_cuda_qwen_layer_weights *lie_cuda_qwen_weights_layer(const lie_cuda_qwen_weights *w,uint32_t i) {(void)w;return device_layers+i;}
const lie_cuda_qwen_ple_weights *lie_cuda_qwen_weights_ple(const lie_cuda_qwen_weights *w,uint32_t i) {(void)w;(void)i;return &ple_weights;}
lie_status lie_cuda_qwen_weights_pin(lie_cuda_qwen_weights *w,lie_error *e) {(void)w;(void)e;++weight_pins;return LIE_OK;}
lie_status lie_cuda_qwen_weights_unpin(lie_cuda_qwen_weights *w,lie_error *e) {(void)w;(void)e;assert(weight_pins);--weight_pins;return LIE_OK;}
lie_status lie_cuda_qwen_weights_snapshot(lie_cuda_qwen_weights *w,lie_cuda_qwen_weight_state *out,lie_error *e) {(void)w;(void)e;*out=(lie_cuda_qwen_weight_state){.ready=1};return LIE_OK;}
static struct {void *raw;size_t bytes;unsigned active,cancelled;} reads[2];
lie_qwen_ple_storage lie_qwen_ple_pipeline_storage(const lie_qwen_ple_pipeline *p) {(void)p;return ple_table_bits==16?LIE_QWEN_PLE_MAPPED:LIE_QWEN_PLE_SSD;}
lie_qwen_ple_storage lie_qwen_ple_pipeline_table_storage(const lie_qwen_ple_pipeline *p,uint32_t ordinal) {assert(!ordinal);return lie_qwen_ple_pipeline_storage(p);}
lie_status lie_qwen_ple_pipeline_pin(lie_qwen_ple_pipeline *p,const lie_qwen_model_weights *w,lie_io *io,uint32_t rows,lie_error *e) {(void)p;(void)w;(void)io;(void)rows;(void)e;++pipeline_pins;return LIE_OK;}
lie_status lie_qwen_ple_pipeline_unpin(lie_qwen_ple_pipeline *p,lie_error *e) {(void)p;(void)e;assert(pipeline_pins);--pipeline_pins;return LIE_OK;}
lie_status lie_qwen_ple_pipeline_gather(lie_qwen_ple_pipeline *p,uint32_t ordinal,const uint64_t *ids,uint32_t n,lie_qwen_ple_pipeline_ticket *out,uint32_t *yes,lie_error *e) {
    gather_order=++read_order;
    (void)ordinal;(void)ids;unsigned i=reads[0].active?1:0;assert(!reads[i].active);lie_affine4_layout l;size_t scratch;require(lie_qwen_ple_weights_gather_layout(NULL,n,&l,&scratch,e),e);
    reads[i].raw=calloc(1,l.bytes);assert(reads[i].raw);reads[i].bytes=l.bytes;reads[i].active=1;reads[i].cancelled=0;
    if(ple_stage_owner) {
        lie_qcol_batch *b=ple_stage_owner->batch+1;assert(ple_stage_gathers<b->count && ple_stage_ids==1);
        uint32_t planes=ple_table_bits==16?1:3;
        unsigned segment=ple_stage_gathers++;assert(n==b->segments[segment].rows*cfg.ngram_heads*2 && ple_stage_copies==segment*planes);
        size_t offsets[]={0,l.scales_offset,l.biases_offset,l.bytes};
        for(unsigned k=0;k<planes;++k)memset((char *)reads[i].raw+offsets[k],17+segment*3+k,offsets[k+1]-offsets[k]);
        if(segment==1)wait_io=1;
    }
    *out=(lie_qwen_ple_pipeline_ticket){.owner=p,.ordinal=i};*yes=1;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_prefetch(lie_qwen_ple_pipeline *p,uint32_t ordinal,const uint64_t *ids,uint32_t n,uint32_t *yes,lie_error *e) {(void)p;(void)ordinal;(void)e;assert(ids && n);prefetch_order=++read_order;if(fail_prefetch)return LIE_BACKEND_FAILED;*yes=1;return LIE_OK;}
lie_status lie_qwen_ple_pipeline_observe(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_qwen_ple_pipeline_result *out,lie_error *e) {
    (void)p;(void)e;assert(reads[t.ordinal].active);*out=(lie_qwen_ple_pipeline_result){0};if(wait_io) {--wait_io;return LIE_OK;}
    *out=(lie_qwen_ple_pipeline_result){.ready=1,.cancelled=reads[t.ordinal].cancelled,.data=reads[t.ordinal].raw,.bytes=reads[t.ordinal].bytes};return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_release(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_error *e) {(void)p;(void)e;assert(reads[t.ordinal].active);free(reads[t.ordinal].raw);reads[t.ordinal].raw=NULL;reads[t.ordinal].active=0;return LIE_OK;}
lie_status lie_qwen_ple_pipeline_cancel(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_error *e) {(void)p;(void)e;reads[t.ordinal].cancelled=1;return LIE_OK;}
struct lie_cuda_completion {uint64_t generation;unsigned armed;int notice,timer;};
size_t lie_cuda_completion_storage(void) {return sizeof(lie_cuda_completion);}
lie_status lie_cuda_completion_create(void *s,const lie_wake_options *o,lie_cuda_completion **out,lie_error *e) {
    (void)o;(void)e;assert(s==compute_stream);*out=calloc(1,sizeof(**out));if(!*out)return LIE_RESOURCE_LIMIT;
    (*out)->notice=eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);(*out)->timer=eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);
    assert((*out)->notice>=0 && (*out)->timer>=0);return LIE_OK;
}
lie_status lie_cuda_completion_arm(lie_cuda_completion *p,lie_cuda_completion_ticket *t,lie_error *e) {(void)e;assert(!p->armed);if(fail_completion_arm)return LIE_BACKEND_FAILED;++completion_arms;trace_event("complete");p->armed=1;*t=(lie_cuda_completion_ticket){p,++p->generation};return LIE_OK;}
int lie_cuda_completion_fd(const lie_cuda_completion *p,unsigned kind) {return !p || kind>1?-1:kind?p->timer:p->notice;}
lie_status lie_cuda_completion_observe(lie_cuda_completion *p,lie_cuda_completion_ticket t,uint32_t *done,lie_error *e) {(void)e;assert(t.owner==p && p->armed);*done=0;if(fail_completion_observe)return LIE_BACKEND_FAILED;if(wait_gpu) {--wait_gpu;return LIE_OK;}queued=0;*done=1;return LIE_OK;}
lie_status lie_cuda_completion_retire(lie_cuda_completion *p,lie_cuda_completion_ticket t,lie_error *e) {(void)e;assert(t.owner==p && p->armed);p->armed=0;return LIE_OK;}
lie_status lie_cuda_completion_snapshot(lie_cuda_completion *p,lie_cuda_completion_state *s,lie_error *e) {(void)e;*s=(lie_cuda_completion_state){.phase=p->armed?LIE_CUDA_COMPLETION_ARMED:LIE_CUDA_COMPLETION_IDLE};return LIE_OK;}
lie_status lie_cuda_completion_stream(lie_cuda_completion *p,void **s,lie_error *e) {(void)e;assert(p && s);*s=compute_stream;return LIE_OK;}
lie_status lie_cuda_completion_close(lie_cuda_completion **p,lie_error *e) {(void)e;if(*p) {assert(!(*p)->armed);assert(!close((*p)->notice) && !close((*p)->timer));}free(*p);*p=NULL;return LIE_OK;}
lie_status lie_cuda_hc_upmix_prepare(int d,int major,int minor,uint32_t sms,uint32_t th,void *s,lie_cuda_span b,lie_cuda_hc_upmix_qualification *out,lie_error *e) {
    (void)d;(void)major;(void)minor;(void)sms;(void)th;(void)s;(void)b;(void)e;*out=(lie_cuda_hc_upmix_qualification){.passed=1};return LIE_OK;}
lie_status lie_cuda_hc_write_norm_prepare(int d,int major,int minor,uint32_t sms,uint32_t th,void *s,lie_cuda_span b,lie_cuda_hc_write_norm_qualification *out,lie_error *e) {
    (void)d;(void)major;(void)minor;(void)sms;(void)th;(void)s;(void)b;(void)e;*out=(lie_cuda_hc_write_norm_qualification){.passed=1};return LIE_OK;}
lie_status lie_cuda_gdn_prepare(lie_cuda_gdn_launch *out,lie_error *e) {(void)e;*out=(lie_cuda_gdn_launch){1,sizeof(*out),48,0};return LIE_OK;}
lie_status lie_cuda_experts_prepare(lie_cuda_expert_launch *out,lie_error *e) {(void)e;*out=(lie_cuda_expert_launch){1,sizeof(*out),48,1536,0};return LIE_OK;}
lie_status lie_cuda_experts_prepare_shared(lie_kernel_setup *setup,lie_cuda_expert_launch *out,lie_error *e) {(void)setup;return lie_cuda_experts_prepare(out,e);}
lie_status lie_qcol_fill(lie_cuda_span s,uint64_t v,uint32_t width,void *stream,lie_error *e) {
    (void)e;assert(inside(s.data,width) && stream==compute_stream);
    if(trace_on && absorb_owner)for(unsigned i=0;i<absorb_owner->options.slots;++i) {if(s.data==absorb_owner->view.states[i].mtp_pos.data) {trace_event("mtp_pos");assert(position_count<16);trace_positions[position_count++]=(uint32_t)v;}if(s.data==absorb_owner->view.states[i].pos.data)trace_event("commit");}
    if(verify_owner) {
        for(unsigned i=0;i<verify_owner->options.slots;++i)if(s.data==verify_owner->view.states[i].pos.data)verify_positions[i]=(uint32_t)v;
    }
    ++queued;return fail_fill?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_qcol_finite(const lie_cuda_span *s,const uint32_t *types,uint32_t n,lie_cuda_span status,void *stream,lie_error *e) {(void)e;assert(n && n<=16 && inside(status.data,4) && stream==compute_stream);for(uint32_t i=0;i<n;++i)assert(types[i]<=1 && inside(s[i].data,s[i].bytes));++queued;return LIE_OK;}
lie_status lie_qcol_sticky(lie_cuda_span dst,lie_cuda_span src,uint32_t n,void *stream,lie_error *e) {(void)e;assert(inside(dst.data,4) && inside(src.data,(uint64_t)n*4) && stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_qcol_select(lie_cuda_span src,lie_cuda_span dst,lie_cuda_span ids,uint32_t rows,uint32_t width,void *stream,lie_error *e) {(void)e;assert(inside(src.data,src.bytes) && inside(dst.data,(uint64_t)rows*width*2) && inside(ids.data,(uint64_t)rows*4) && stream==compute_stream);if(mtp_instrumented()) {assert(rows==mtp_active->count && (width==cfg.hidden || width==cfg.hidden/16));++mtp_selections;}++queued;return LIE_OK;}
lie_status lie_cuda_copy_guard_enqueue(lie_cuda_span src,lie_cuda_span dst,uint64_t n,lie_cuda_span guard,void *stream,lie_error *e) {require(lie_cuda_copy_guard_validate(src,dst,n,guard,stream,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *a,lie_error *e) {lie_cuda_embedding_sizes z;require(lie_cuda_embedding_validate(a,&z,e),e);++embeds;++queued;return LIE_OK;}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_qmm_guard_validate(a,g,e),e);if(mtp_instrumented()) {assert(mtp_mm_count<32);mtp_mm[mtp_mm_count++]=*a;}++mm_count;++queued;return LIE_OK;}
lie_status lie_cuda_rmsnorm_enqueue(const lie_cuda_rmsnorm_args *a,lie_error *e) {
    lie_cuda_rmsnorm_sizes z;require(lie_cuda_rmsnorm_validate(a,&z,e),e);assert(mtp_active && !a->group && a->rows==mtp_active->rows);
    assert(a->dims==cfg.hidden*(mtp_norms?cfg.hc_streams:1));if(!mtp_norms)trace_event("compute");++mtp_norms;++queued;return LIE_OK;
}
lie_status lie_cuda_stream_add_enqueue(const lie_cuda_stream_add_args *a,lie_error *e) {
    lie_cuda_stream_add_sizes z;require(lie_cuda_stream_add_validate(a,&z,e),e);assert(mtp_active && a->rows==mtp_active->rows && a->streams==cfg.hc_streams);++mtp_adds;++queued;return LIE_OK;
}
lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t split,lie_cuda_span g,lie_error *e) {require(lie_cuda_qmm_partials_guard_validate(a,split,g,e),e);++mm_count;++queued;return LIE_OK;}
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_hc_writeback_guard_validate(a,g,e),e);if(mtp_instrumented() && a->mode==2) {assert(a->y_f32==!mtp_active->b.layout->options.moe_prefill);mtp_f32=a->y_f32;}++queued;return LIE_OK;}
lie_status lie_cuda_hc_prompt_guard_enqueue(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span g,lie_error *e) {require(lie_cuda_hc_prompt_validate(a,p,g,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span g,lie_error *e) {require(lie_cuda_hc_prompt_block_validate(w,a,p,qualified,g,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *a,lie_error *e) {lie_cuda_gdn_io_sizes z;require(lie_cuda_gdn_io_validate(a,&z,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_gdn_io_guard_validate(a,g,e),e);return lie_cuda_gdn_io_enqueue(a,e);}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *a,lie_error *e) {lie_cuda_gdn_tree_sizes z;require(lie_cuda_gdn_tree_validate(a,&z,e),e);++trees;++queued;return LIE_OK;}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_gdn_tree_guard_validate(a,g,e),e);return lie_cuda_gdn_tree_enqueue(a,e);}
lie_status lie_cuda_window_shift_guard_enqueue(const lie_cuda_window_shift_args *a,lie_cuda_span g,lie_error *e) {
    require(lie_cuda_window_shift_guard_validate(a,g,e),e);
    ++queued;return LIE_OK;
}
lie_status lie_cuda_window_shift_serial_guard_enqueue(const lie_cuda_window_shift_serial_args *a,lie_cuda_span g,lie_error *e) {
    require(lie_cuda_window_shift_serial_guard_validate(a,g,e),e);
    if(verify_owner) {
        unsigned plane=verify_owner->view.layout->state.linear_layers;
        for(unsigned slot=0;slot<verify_owner->options.slots;++slot) {
            if(a->old.data!=verify_owner->windows[slot][plane].data)continue;
            assert(a->channels==cfg.hidden*cfg.hc_streams && a->keep==(uint32_t)verify_owner->kept[slot]);
            verify_shifts[slot]=a->rows;
            break;
        }
    }
    ++queued;return LIE_OK;
}
lie_status lie_cuda_gdn_prefill(const lie_cuda_gdn_args *a,lie_cuda_span g,lie_error *e) {(void)e;assert(a->mode==LIE_GDN_PREFILL && inside(g.data,4));for(unsigned j=LIE_GDN_Q;j<LIE_GDN_BUFFER_COUNT;++j)assert(inside(a->buffers[j].data,a->buffers[j].bytes));++chains;++queued;return LIE_OK;}
lie_status lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_attn_prep_guard_validate(a,g,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t cap,lie_cuda_span g,lie_error *e) {require(lie_cuda_qsa_pool_storage_guard_validate(a,cap,g,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t cap,lie_cuda_span g,lie_error *e) {require(lie_cuda_qsa_score_storage_guard_validate(a,cap,g,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span ps,lie_cuda_span rs,lie_error *e) {require(lie_cuda_qsa_select_guard_validate(a,ps,rs,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t cap,lie_error *e) {lie_cuda_attention_sizes z;require(lie_cuda_attention_storage_validate(a,cap,&z,e),e);++attentions;++queued;return LIE_OK;}
lie_status lie_cuda_attn_multi_storage_guard_enqueue(const lie_cuda_attn_multi_storage *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_attn_multi_storage_guard_validate(a,g,e),e);if(mtp_active) {assert(a->args->layer==0 && a->args->tables.layers==1);assert(a->args->prep.position.data!=NULL);}++attentions;++queued;return LIE_OK;}
lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) {lie_cuda_attn_gate_sizes z;require(lie_cuda_attn_gate_validate(a,&z,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_attn_gate_serial_attention_enqueue(const lie_cuda_attn_gate_args *a,lie_cuda_span attention_status,lie_error *e) {lie_cuda_attn_gate_sizes z;require(lie_cuda_attn_gate_serial_attention_validate(a,attention_status,&z,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_attn_tile_control(const lie_cuda_attn_block_args *a,uint32_t at,uint32_t previous,uint32_t finish,lie_error *e) {(void)e;(void)previous;(void)finish;assert(at<=a->prep.rows && inside(a->tile_control.data,8));++queued;return LIE_OK;}
lie_status lie_cuda_attn_prefill_dense_reset_enqueue(const lie_cuda_attn_block_args *a,lie_error *e) {(void)a;(void)e;++queued;return LIE_OK;}
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) {require(lie_cuda_moe_pairs_guard_validate(a,g,e),e);assert(moes<128);moe_rows[moes]=a->plan.rows;moe_order[moes++]=mm_count;++queued;return fail_model?LIE_BACKEND_FAILED:LIE_OK;}
lie_status lie_cuda_head_prompt_enqueue(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) {require(lie_cuda_head_prompt_validate(a,p,e),e);++heads;++queued;return LIE_OK;}
lie_status lie_cuda_head_readout_enqueue(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) {require(lie_cuda_head_prompt_validate(a,p,e),e);if(mtp_active) {assert(!a->mixer.has_inject && a->mixer.rows==(mtp_active->b.layout->options.prefill?1:mtp_active->rows));++mtp_readouts;}++queued;return LIE_OK;}
lie_status lie_cuda_ple_embed(const lie_cuda_ple_args *a,lie_error *e) {require(lie_cuda_ple_inplace_validate(a,e),e);++queued;return LIE_OK;}
lie_status lie_cuda_ple_gate(const lie_cuda_ple_args *a,lie_error *e) {(void)a;(void)e;++queued;return LIE_OK;}
lie_status lie_cuda_ple_conv(const lie_cuda_ple_args *a,lie_error *e) {(void)e;assert(inside(a->buffers[LIE_PLE_TAIL].data,a->buffers[LIE_PLE_TAIL].bytes));++convs;++queued;return LIE_OK;}
static lie_cuda_qwen_matrix matrix(uint32_t n,uint32_t k) {
    lie_cuda_qmm_args a={.abi_version=1,.struct_bytes=sizeof(a),.m=1,.n=n,.k=k,.input_stride=k};lie_cuda_qmm_sizes z;require(lie_cuda_qmm_plan(&a,&z,NULL),NULL);
    lie_affine4_layout layout;require(lie_affine4_plan(n,k,1,&layout,NULL),NULL);
    return (lie_cuda_qwen_matrix){.layout=layout,.words=fake_span(z.words_bytes),.scales=fake_span(z.parameter_bytes),.biases=fake_span(z.parameter_bytes)};
}
static lie_cuda_qwen_matrix tiled_matrix(uint32_t n,uint32_t k) {
    lie_affine4_layout layout;require(lie_affine4_tiled_plan(n,k,&layout,NULL),NULL);
    uint64_t parameters=layout.biases_offset-layout.scales_offset;
    return (lie_cuda_qwen_matrix){.layout=layout,.words=fake_span(layout.words_bytes),.scales=fake_span(parameters),.biases=fake_span(parameters)};
}
static lie_cuda_qwen_hc_weights hc_weights(unsigned inject) {
    uint32_t down=cfg.hc_lowrank+(inject?cfg.hc_streams:0),up=cfg.hidden*cfg.hc_streams;
    lie_cuda_qwen_hc_weights w={.down=matrix(down,up),.up=matrix(up,cfg.hc_lowrank),.scale=fake_span((uint64_t)up*4),
        .down_tiled=tiled_matrix(down,up),.up_tiled=tiled_matrix(up,cfg.hc_lowrank)};return w;
}
static void model(void) {
    cfg=configuration();cfg.layers=4;cfg.ple_count=1;cfg.ple_layers[0]=2;cfg.mtp_layers=1;
    for(unsigned i=0;i<4;++i) {
        lie_qwen_layer_weights *h=host_layers+i;lie_cuda_qwen_layer_weights *w=device_layers+i;*h=(lie_qwen_layer_weights){0};
        w->hc[0]=hc_weights(1);w->hc[1]=hc_weights(1);
        if(cfg.layer_types[i]==LIE_QWEN_LINEAR) {
            h->gdn=(lie_qwen_gdn_weights *)(uintptr_t)1;lie_qwen_gdn_weight_layout *l=&h->gdn_layout;
            l->a_log_offset=(2ull*cfg.key_heads+cfg.value_heads)*128*8;l->dt_bias_offset=l->a_log_offset+cfg.value_heads*4;l->norm_offset=l->dt_bias_offset+cfg.value_heads*4;l->parameter_bytes=l->norm_offset+256;
            w->branch.input=matrix((2*cfg.key_heads+2*cfg.value_heads)*128+2*cfg.value_heads,cfg.hidden);w->branch.output=matrix(cfg.hidden,cfg.value_heads*128);w->branch.parameters=fake_span(l->parameter_bytes);
        } else {
            h->attention=(lie_qwen_attn_weights *)(uintptr_t)1;lie_qwen_attn_weight_layout *l=&h->attention_layout;
            l->k_offset=1024;l->iq_offset=2048;l->ik_offset=2560;l->inv_offset=3072;l->parameter_bytes=3200;
            w->branch.input=matrix(13952,cfg.hidden);w->branch.output=matrix(cfg.hidden,6144);w->branch.parameters=fake_span(l->parameter_bytes);
        }
        lie_cuda_moe_args a={.abi_version=1,.struct_bytes=sizeof(a),.dims=cfg.hidden,.width=cfg.moe_width,.input_stride=cfg.hidden,.plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=1,.slots=cfg.top_k+1,.experts=cfg.experts+1,.prefill=1}};
        lie_cuda_moe_sizes z;require(lie_cuda_moe_pairs_layout(&a,&z,NULL),NULL);w->router=fake_span(z.router);w->gate_up=fake_span(z.gate_up);w->down=fake_span(z.down);
    }
    globals=(lie_cuda_qwen_global_weights){.embedding=matrix(cfg.vocab,cfg.hidden),.head=matrix(cfg.vocab,cfg.hidden),.mixer=hc_weights(0),.inv_freq={0}};
    unsigned ai=0;while(cfg.layer_types[ai]!=LIE_QWEN_ATTENTION)++ai;mtp_view.layer=host_layers+ai;
    mtp_weights=(lie_cuda_qwen_mtp_weights){.fc={matrix(cfg.hidden,cfg.hidden),matrix(cfg.hidden,cfg.hidden)},
        .norms={fake_span((uint64_t)cfg.hidden*4),fake_span((uint64_t)cfg.hidden*cfg.hc_streams*4)},.layer=device_layers[ai],.mixer=hc_weights(0)};
    draft_weights=(lie_cuda_qwen_draft_weights){.head=matrix(79591,cfg.hidden),.ids=fake_span(79591u*8u)};
    uint64_t wide=(uint64_t)cfg.hidden*cfg.hc_streams;ple_layout=(lie_qwen_ple_weight_layout){.query_norm_offset=wide*4,.conv_norm_offset=wide*8,.conv_offset=wide*12,.parameter_bytes=wide*(12+cfg.ple_kernel*2)};
    ple_weights=(lie_cuda_qwen_ple_weights){.key=matrix(wide,cfg.ple_dim),.value=matrix(cfg.hidden,cfg.ple_dim),.parameters=fake_span(ple_layout.parameter_bytes),.embedding_scale=1.f};
    require(lie_qwen_ngram_create(&cfg,0,&ngram,NULL),NULL);
}
static void advance(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_phase phase) {
    lie_error e={0};unsigned n=0;while(p->phase!=phase) {assert(++n<128);require(lie_cuda_qwen_collective_step(p,&e),&e);}
}
static void round_trip(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *w,uint32_t n) {
    lie_error e={0};require(lie_cuda_qwen_collective_make_room(p,&e),&e);
    uint32_t decode=0,before_positions[LIE_QCOL_SLOTS]={0};
    for(uint32_t i=0;i<n;++i) {decode+=!w[i].prefill;before_positions[w[i].slot]=p->positions[w[i].slot];}
    if(n==1 && w[0].prefill && w[0].rows==1 && p->prompt_rows[w[0].slot]==64) {
        unsigned before=read_order;
        assert(lie_cuda_qwen_collective_begin_prefetched(p,w,n,NULL,0,&e)==LIE_INVALID && p->phase==LIE_QCOL_IDLE && read_order==before);
        lie_cuda_qwen_collective_window future={w[0].slot,1,1,0,w[0].tokens};
        require(lie_cuda_qwen_collective_begin_prefetched(p,w,n,&future,1,&e),&e);assert(prefetch_order+1==gather_order);
    } else require(lie_cuda_qwen_collective_begin(p,w,n,&e),&e);
    assert(!p->cycle_active); /* Tables follow both staged windows. */
    wait_io=1;
    lie_prompt_policy_piece forecast[16];uint32_t forecast_n=99;
    require(lie_cuda_qwen_collective_prompt_forecast(p,forecast,16,&forecast_n,&e),&e);
    if(n==2 && w[0].prefill && w[0].rows==3 && w[1].rows==257)assert(!forecast_n);
    if(n==1 && w[0].prefill && w[0].rows==1 && p->prompt_rows[w[0].slot]==64)assert(forecast_n==1 && forecast[0].slot==w[0].slot && forecast[0].start==p->positions[w[0].slot]+1 && forecast[0].rows==1);
    if(w[0].prefill) {lie_cuda_qwen_collective_window future=w[0];future.rows=1;uint32_t accepted=0;require(lie_cuda_qwen_collective_prefetch(p,&future,1,&accepted,&e),&e);assert(accepted);}
    require(lie_cuda_qwen_collective_step(p,&e),&e);assert(p->phase==LIE_QCOL_IO);
    wait_gpu=1;advance(p,LIE_QCOL_READY);assert(!!p->cycle_active==!!decode);
    for(uint32_t i=0;i<n;++i)assert(p->positions[w[i].slot]==before_positions[w[i].slot]+(w[i].prefill?w[i].rows:0));
    if(!decode)assert(p->prompt_committed && p->prompt_published);
    uint64_t position=99;
    assert(lie_cuda_qwen_collective_logit_position(p,2,0,&position,&e)==LIE_INVALID && position==99);
    assert(lie_cuda_qwen_collective_logit_position(p,0,p->head_rows[0],&position,&e)==LIE_INVALID && position==99);
    assert(lie_cuda_qwen_collective_logit_position(p,1,p->head_rows[1],&position,&e)==LIE_INVALID && position==99);
    assert(lie_cuda_qwen_collective_logit_position(p,1,0,NULL,&e)==LIE_INVALID);
    if(n==2 && w[0].prefill && w[0].rows==3 && w[1].rows==257) {
        require(lie_cuda_qwen_collective_logit_position(p,1,0,&position,&e),&e);assert(position==3);
        require(lie_cuda_qwen_collective_logit_position(p,1,1,&position,&e),&e);assert(position==257);
    }
    if(n==3 && !w[0].prefill && w[2].prefill && w[2].rows==33) {
        require(lie_cuda_qwen_collective_logit_position(p,0,0,&position,&e),&e);assert(position==258);
        require(lie_cuda_qwen_collective_logit_position(p,0,1,&position,&e),&e);assert(position==4);
        require(lie_cuda_qwen_collective_logit_position(p,1,0,&position,&e),&e);assert(position==33);
    }
    unsigned arms=completion_arms;
    require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);
    if(!decode)assert(completion_arms==arms);
    position=99;assert(lie_cuda_qwen_collective_logit_position(p,0,0,&position,&e)==LIE_INVALID && position==99);
    forecast_n=99;require(lie_cuda_qwen_collective_prompt_forecast(p,forecast,16,&forecast_n,&e),&e);
}
static uint32_t admit(lie_cuda_qwen_collective *p,uint32_t rows,uint32_t count) {
    lie_error e={0};uint32_t slot=UINT32_MAX,limit=0,accepted=0;
    require(lie_cuda_qwen_collective_admit(p,rows,count,&slot,&limit,&accepted,&e),&e);
    assert(accepted && limit==count);return slot;
}
static void mtp_forward_controls(void) {
    const unsigned cases[][5]={{0,1,3,1,1},{0,2,5,1,1},{0,2,5,0,1},{1,1,33,1,0},{1,2,5,1,1},{1,1,3,0,1}};
    lie_error e={0};
    lie_cuda_memory_options mem={1,sizeof(mem),{1,sizeof(lie_cache_pool_options),4096,256,UINT64_C(64)<<30},UINT64_MAX};
    for(unsigned bits=0;bits<2;++bits)for(unsigned index=0;index<6;++index) {
        lie_cuda_memory *memory=NULL;lie_cuda_qwen_collective *p=NULL;require(lie_cuda_memory_create(&mem,&memory,&e),&e);
        lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),5,6,512,16391,bits?8:0,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,memory,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        unsigned prefill=cases[index][0],count=cases[index][1],rows=cases[index][2],last=cases[index][3],logits=cases[index][4];
        lie_qcol_batch batch=prefill?p->batch[1]:p->mtp;batch.mtp=1;batch.rows=rows;batch.count=count;
        batch.segments[0]=(lie_qcol_segment){0,0,count==1?rows:3,0};
        if(count==2)batch.segments[1]=(lie_qcol_segment){1,3,rows-3,0};
        p->positions[0]=100;p->positions[1]=200;p->mtp_positions[0]=37;p->mtp_positions[1]=53;
        if(!prefill) {
            require(lie_qcol_mtp_tables(p,&batch,&e),&e);assert(p->mtp_info.layers==1 && p->mtp_info.streams==count && p->mtp_info.rows==rows);
            const lie_row_tables_segment *s=p->mtp_tables.segments.data;assert(s[0].first==37);
            assert(p->mtp_position_loans[0].data==p->view.states[0].mtp_pos.data && p->mtp_position_loans[0].data!=p->view.states[0].pos.data);
            const lie_row_pointer_loan *cache=s[0].pointers.data;assert(cache[0].address==(uint64_t)(uintptr_t)p->view.states[0].head_cache[0].data);
            unsigned before=queued;assert(lie_qcol_mtp_tables(p,&batch,&e)==LIE_INVALID && queued==before);
        }
        mtp_active=&batch;mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_selections=mtp_mm_count=0;
        unsigned before=queued,saved_rows=batch.rows;batch.rows=0;
        assert(lie_qcol_mtp_compute(p,&batch,last,logits,&e)==LIE_INVALID && queued==before && p->phase==LIE_QCOL_IDLE);batch.rows=saved_rows;
        require(lie_qcol_mtp_compute(p,&batch,last,logits,&e),&e);
        assert(mtp_norms==2 && mtp_adds==1 && mtp_readouts==1 && mtp_f32==!prefill);
        assert(mtp_mm[0].m==rows && mtp_mm[0].n==cfg.hidden && mtp_mm[1].m==rows*cfg.hc_streams && mtp_mm[1].n==cfg.hidden);
        assert(mtp_selections==(last && !prefill && count>1?2:0));
        if(logits) {
            const lie_cuda_qmm_args *projection=mtp_mm+mtp_mm_count-1;
            unsigned head_rows=last?(prefill?1:count):rows,head_vocab=last?79591:cfg.vocab;
            assert(projection->m==head_rows && projection->n==head_vocab && projection->output.bytes==(uint64_t)head_rows*head_vocab*2);
            if(last && !prefill && count==1)assert(projection->x.data==(char*)batch.b.tensors[LIE_QWB_MIXED].data+(uint64_t)(rows-1)*cfg.hidden*2);
            if(last && !prefill && count>1)assert(projection->x.data==batch.b.tensors[LIE_QWB_H].data && projection->sums.data==batch.b.tensors[LIE_QWB_NORMED].data);
        } else assert(mtp_mm_count==4); /* two FCs and both attention projections */
        assert(!batch.pending_active && batch.rows==rows && p->positions[0]==100 && p->mtp_positions[0]==37 && !p->cycle_active);
        mtp_active=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    /* Failure after input/attention submission poisons the owner and retains
     * its cache/table/staging loans through checked close, without acceptance. */
    lie_cuda_memory *memory=NULL;lie_cuda_qwen_collective *p=NULL;require(lie_cuda_memory_create(&mem,&memory,&e),&e);
    lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),5,6,512,16391,8,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,memory,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    lie_qcol_batch batch=p->mtp;batch.rows=1;batch.count=1;batch.segments[0]=(lie_qcol_segment){0,0,1,0};require(lie_qcol_mtp_tables(p,&batch,&e),&e);
    mtp_active=&batch;mtp_norms=mtp_mm_count=0;fail_model=1;
    assert(lie_qcol_mtp_compute(p,&batch,1,1,&e)==LIE_BACKEND_FAILED && p->phase==LIE_QCOL_FAILED && !p->mtp_positions[0] && !p->positions[0]);
    assert(lie_qcol_mtp_compute(p,&batch,1,1,&e)==LIE_BACKEND_FAILED);fail_model=0;mtp_active=NULL;
    require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    puts("Complete MTP compute wiring: twelve BF16/KV8 draft/prefill/all/last/skip-head cases, F32 expert slots and failure retirement PASS (HOST ONLY)");
}
static void mtp_absorb_controls(void) {
    lie_error e={0};lie_cuda_memory_options mem={1,sizeof(mem),{1,sizeof(lie_cache_pool_options),4096,256,UINT64_C(64)<<30},UINT64_MAX};
    lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),5,6,512,16391,0,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    for(unsigned bits=0;bits<2;++bits)for(unsigned mixed=0;mixed<2;++mixed) {
        lie_cuda_memory *memory=NULL;lie_cuda_qwen_collective *p=NULL;o.kv_bits=bits?8:0;moes=0;
        require(lie_cuda_memory_create(&mem,&memory,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,memory,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        int32_t ai[]={10,11,12,13,14},bi[]={20,21,22},ci[]={30},di[]={40,41},an[]={11,12},bn[]={21,22};
        uint32_t live=0;if(mixed) {live=admit(p,2,8);lie_cuda_qwen_collective_window initial={live,1,2,1,di};round_trip(p,&initial,1);}
        uint32_t a=admit(p,5,8),b=admit(p,3,8),c=admit(p,1,8);
        lie_cuda_qwen_collective_window w[4];unsigned n=0;if(mixed)w[n++]=(lie_cuda_qwen_collective_window){live,0,1,1,di};
        w[n++]=(lie_cuda_qwen_collective_window){a,1,2,0,ai};w[n++]=(lie_cuda_qwen_collective_window){b,1,3,1,bi};w[n++]=(lie_cuda_qwen_collective_window){c,1,1,1,ci};
        lie_cuda_qwen_collective_absorb abs[]={{a,2,an},{b,2,bn}},bad[2];memcpy(bad,abs,sizeof(abs));bad[0].rows=1;
        unsigned before=queued;
        assert(lie_cuda_qwen_collective_begin_absorbing(p,w,n,NULL,0,bad,2,&e)==LIE_INVALID && p->phase==LIE_QCOL_IDLE && queued==before);
        bad[0]=abs[1];bad[1]=abs[0];assert(lie_cuda_qwen_collective_begin_absorbing(p,w,n,NULL,0,bad,2,&e)==LIE_INVALID && queued==before);
        an[0]=98;assert(lie_cuda_qwen_collective_begin_absorbing(p,w,n,NULL,0,abs,2,&e)==LIE_INVALID && queued==before);an[0]=11;
        lie_cuda_span last={(void*)(uintptr_t)9,99};assert(lie_cuda_qwen_collective_prompt_last(p,a,&last,&e)==LIE_INVALID && last.bytes==99);
        require(lie_cuda_qwen_collective_begin_absorbing(p,w,n,NULL,0,abs,2,&e),&e);
        an[0]=999;bn[0]=999;ai[0]=999;assert(p->absorb_tokens[0]==11 && p->absorb_tokens[2]==21 && p->prompt_tokens[0]==10);
        advance(p,LIE_QCOL_RUNNABLE);while(p->layer<cfg.layers)require(lie_cuda_qwen_collective_step(p,&e),&e);
        absorb_owner=p;mtp_active=&p->absorb;mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_selections=mtp_mm_count=0;
        watched_stage=p->absorb.b.staged_event;stage_wait=1;stage_queries=stage_records=stage_copies=trace_count=clone_count=source_count=position_count=0;trace_on=1;
        unsigned arms=completion_arms,drains=syncs,head_before=heads;
        require(lie_cuda_qwen_collective_step(p,&e),&e);
        assert(p->phase==LIE_QCOL_RUNNABLE && p->finished && p->absorb_saved && !p->absorb_staged && !p->prompt_committed && !mtp_norms);
        assert(stage_queries==1 && !stage_records && !p->completion_ticket.owner && completion_arms==arms && syncs==drains && trace_count==3 && heads==head_before+1+mixed);
        unsigned pending=queued;
        require(lie_cuda_qwen_collective_step(p,&e),&e);
        assert(p->phase==LIE_QCOL_DEVICE && p->absorb_complete && p->prompt_committed && p->prompt_published && heads==head_before+1+mixed && queued>pending && syncs==drains);
        assert(stage_queries==2 && stage_records==1 && mtp_norms==2 && mtp_adds==1 && mtp_readouts==1 && mtp_mm_count==4 && !mtp_f32 && !mtp_selections);
        assert(p->absorb.rows==4 && p->absorb.segments[0].rows==2 && p->absorb.segments[1].at==2);
        assert(((int32_t*)p->absorb.b.tensors[LIE_QWB_IDS_HOST].data)[0]==11 && ((int32_t*)p->absorb.b.tensors[LIE_QWB_IDS_HOST].data)[3]==22);
        assert(((int32_t*)p->absorb.b.tensors[LIE_QWB_LAST_HOST].data)[0]==1 && ((int32_t*)p->absorb.b.tensors[LIE_QWB_LAST_HOST].data)[1]==3);
        assert(p->positions[a]==2 && p->mtp_positions[a]==2 && p->positions[b]==3 && p->mtp_positions[b]==2 && p->positions[c]==1);
        int32_t *staged_ids=p->absorb.b.tensors[LIE_QWB_IDS_HOST].data,*staged_last=p->absorb.b.tensors[LIE_QWB_LAST_HOST].data;
        assert(clone_count==3 && source_count==2 && position_count==2);
        printf("{\"kind\":\"mtp-absorb-host\",\"kv_bits\":%u,\"mixed\":%u,\"tokens\":[%d,%d,%d,%d],\"last\":[%d,%d],\"sources\":[%u,%u],\"clones\":[%u,%u,%u],\"mtp_positions\":[%u,%u],\"events\":[",o.kv_bits,mixed,staged_ids[0],staged_ids[1],staged_ids[2],staged_ids[3],staged_last[0],staged_last[1],trace_sources[0],trace_sources[1],trace_clones[0],trace_clones[1],trace_clones[2],trace_positions[0],trace_positions[1]);
        for(unsigned i=0;i<trace_count;++i) {printf("%s\"%s\"",i?",":"",trace[i]);}puts("]}");trace_on=0;
        wait_gpu=1;advance(p,LIE_QCOL_READY);require(lie_cuda_qwen_collective_prompt_last(p,a,&last,&e),&e);
        assert(last.bytes==(uint64_t)cfg.hidden*cfg.hc_streams*2 && last.data!=p->batch[1].b.tensors[LIE_QWB_STREAMS].data);
        require(lie_cuda_qwen_collective_prompt_last(p,c,&last,&e),&e);uint32_t pos=99;require(lie_cuda_qwen_collective_mtp_position(p,a,&pos,&e),&e);assert(pos==2);
        assert(p->prompt_published && p->positions[a]==2 && p->positions[b]==3 && p->positions[c]==1 && p->mtp_positions[b]==2);
        require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);
        assert(p->positions[a]==2 && p->positions[b]==3 && p->positions[c]==1 && p->mtp_positions[a]==2 && p->mtp_positions[b]==2 && !p->mtp_positions[c]);
        assert(p->slots->states[a].history[0]==10 && p->slots->states[a].history[1]==11 && p->slots->states[b].history[0]==21 && p->slots->states[b].history[1]==22 && p->slots->states[c].history[1]==30);
        /* Continue the unfinished prompt: its last input has no next prompt
         * token, so only two of this three-row piece enter the MTP cache. */
        n=0;if(mixed)w[n++]=(lie_cuda_qwen_collective_window){live,0,1,1,di};w[n++]=(lie_cuda_qwen_collective_window){a,1,3,1,ai+2};
        int32_t tail[]={13,14};lie_cuda_qwen_collective_absorb end={a,2,tail};watched_stage=NULL;mtp_active=NULL;absorb_owner=NULL;
        require(lie_cuda_qwen_collective_begin_absorbing(p,w,n,NULL,0,&end,1,&e),&e);assert(!p->prompt_lasts[b].data && !p->prompt_lasts[c].data);
        advance(p,LIE_QCOL_RUNNABLE);while(p->layer<cfg.layers)require(lie_cuda_qwen_collective_step(p,&e),&e);
        absorb_owner=p;mtp_active=&p->absorb;mtp_norms=mtp_mm_count=0;watched_stage=p->absorb.b.staged_event;
        advance(p,LIE_QCOL_READY);assert(p->prompt_published && p->positions[a]==5 && p->mtp_positions[a]==4 && p->absorb_next[a]==4);
        require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);assert(p->positions[a]==5 && p->mtp_positions[a]==4);
        assert(p->slots->states[a].history[0]==13 && p->slots->states[a].history[1]==14);
        require(lie_cuda_qwen_collective_reset(p,a,&e),&e);assert(!p->mtp_positions[a] && !p->prompt_lasts[a].data);
        watched_stage=NULL;mtp_active=NULL;absorb_owner=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    /* Actual private staging protects its HOST loans without draining compute;
     * exact in-place input slices skip copies, as original data_ptr equality. */
    lie_cuda_memory *memory=NULL;lie_cuda_qwen_collective *p=NULL;
    require(lie_cuda_memory_create(&mem,&memory,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,memory,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    uint64_t wide=(uint64_t)cfg.hidden*cfg.hc_streams*2;int32_t tokens[]={77,88};lie_qcol_batch *draft=&p->mtp;
    lie_qcol_mtp_window windows[]={{0,1,tokens,lie_qcol_slice(draft->b.tensors[LIE_QWB_MTP_IN],0,wide)},{1,1,tokens+1,lie_qcol_slice(draft->b.tensors[LIE_QWB_MTP_IN],wide,wide)}};
    watched_stage=draft->b.staged_event;stage_wait=1;stage_queries=stage_records=stage_copies=0;((int32_t*)draft->b.tensors[LIE_QWB_IDS_HOST].data)[0]=-99;uint32_t ready=9;unsigned pending=queued;
    require(lie_qcol_mtp_stage(p,draft,windows,2,&ready,&e),&e);assert(!ready && !draft->rows && queued==pending && ((int32_t*)draft->b.tensors[LIE_QWB_IDS_HOST].data)[0]==-99);
    require(lie_qcol_mtp_stage(p,draft,windows,2,&ready,&e),&e);assert(ready && draft->rows==2 && stage_copies==2 && stage_records==1 && queued>pending);
    windows[0].streams.data=(char*)windows[0].streams.data+2;ready=9;unsigned queries=stage_queries;
    assert(lie_qcol_mtp_stage(p,draft,windows,2,&ready,&e)==LIE_INVALID && ready==9 && stage_queries==queries);
    watched_stage=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    for(unsigned boundary=0;boundary<8;++boundary) {
        moes=0;require(lie_cuda_memory_create(&mem,&memory,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,memory,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        uint32_t a=admit(p,3,8),b=admit(p,3,8);int32_t ids[]={10,11,12};lie_cuda_qwen_collective_window w[]={{a,1,3,1,ids},{b,1,3,1,ids}};lie_cuda_qwen_collective_absorb abs[]={{a,2,ids+1},{b,2,ids+1}};
        require(lie_cuda_qwen_collective_begin_absorbing(p,w,2,NULL,0,abs,2,&e),&e);advance(p,LIE_QCOL_RUNNABLE);while(p->layer<cfg.layers)require(lie_cuda_qwen_collective_step(p,&e),&e);
        absorb_owner=p;mtp_active=&p->absorb;mtp_norms=mtp_mm_count=0;watched_stage=p->absorb.b.staged_event;stage_copies=0;
        fail_stage_query=boundary==0;fail_stage_copy=boundary==1?3:boundary==2?4:boundary==3?5:boundary==7?1:0;fail_stage_record=boundary==4;fail_model=boundary==5;fail_fill=boundary==6;
        assert(lie_cuda_qwen_collective_step(p,&e)==LIE_BACKEND_FAILED && p->phase==LIE_QCOL_FAILED && !p->positions[a] && !p->mtp_positions[a] && !p->completion_ticket.owner);
        assert(p->prompt_lasts[a].data);assert(lie_cuda_qwen_collective_step(p,&e)==LIE_BACKEND_FAILED);
        fail_stage_query=fail_stage_copy=fail_stage_record=fail_model=fail_fill=0;watched_stage=NULL;absorb_owner=NULL;mtp_active=NULL;
        require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    puts("Original MTP absorb integration: four BF16/KV8 standalone/mixed two-piece controls, staged retry/alias and eight failure retirements PASS (HOST ONLY)");
}
static lie_cuda_qwen_collective *draft_fixture(lie_cuda_memory **memory,unsigned bits,unsigned depth,uint32_t *a,uint32_t *b) {
    moes=mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_mm_count=0;
    lie_error e={0};lie_cuda_memory_options mem={1,sizeof(mem),{1,sizeof(lie_cache_pool_options),4096,256,UINT64_C(64)<<30},UINT64_MAX};
    lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),2,depth,512,262151,bits,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_cuda_qwen_collective *p=NULL;require(lie_cuda_memory_create(&mem,memory,&e),&e);
    require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,*memory,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    *a=admit(p,3,8);*b=admit(p,3,8);assert(*a==1 && *b==0);
    int32_t ids[]={10,11,12};lie_cuda_qwen_collective_window w[]={{*a,1,3,1,ids},{*b,1,3,1,ids}};round_trip(p,w,2);
    w[0]=(lie_cuda_qwen_collective_window){*a,0,depth?2:1,1,ids};w[1]=(lie_cuda_qwen_collective_window){*b,0,depth?3:1,1,ids};round_trip(p,w,2);
    p->mtp_positions[*a]=10;p->mtp_positions[*b]=14;p->mtp_drafted[*a]=2;p->mtp_drafted[*b]=3;
    /* Explicit completed sampled-token fixture; row-index inputs are not
     * original _draft_all operands. GPU math remains inert. */
    p->verify_valid=1;p->verify_count=2;
    for(uint32_t i=0;i<2;++i){lie_qcol_segment s=p->batch[0].segments[i];int32_t *tokens=p->verify_tokens+(size_t)s.slot*(depth+1);
        for(uint32_t j=0;j<s.rows;++j)tokens[j]=701+(int32_t)s.slot*16+(int32_t)j;
        p->verified[i]=(lie_cuda_qwen_collective_verified){s.slot,s.rows,s.rows,s.rows-1,tokens};}
    return p;
}
static void mtp_draft_controls(unsigned quiet) {
    lie_error e={0};
    for(unsigned bits=0;bits<2;++bits)for(unsigned kind=0;kind<8;++kind) {
        lie_cuda_memory *memory=NULL;uint32_t a,b;lie_cuda_qwen_collective *p=draft_fixture(&memory,bits?8:0,kind==7?0:6,&a,&b);
        if(kind==6) {require(lie_qcol_cache_resize(p,a,131072,&e),&e);require(lie_qcol_cache_resize(p,b,131072,&e),&e);p->positions[a]=128000;p->positions[b]=128003;p->mtp_positions[a]=128002;p->mtp_positions[b]=128006;}
        int32_t copies[]={201,202,203},other[]={211,212};
        lie_cuda_qwen_collective_draft_request requests[]={{a,kind==5?p->pending_kept[a]:8,kind==3 || kind==4?3:0,copies},{b,kind==2?8:5,kind==4?2:0,other}};
        const lie_draft_chain_result *results=NULL;uint32_t count=99;
        assert(lie_cuda_qwen_collective_draft_results(p,&results,&count,&e)==LIE_INVALID && !results && count==99);
        lie_cuda_qwen_collective_draft_request bad[2]={requests[0],requests[0]};unsigned before=queued;
        assert(lie_cuda_qwen_collective_draft_begin(p,bad,2,.6,&e)==LIE_INVALID && p->phase==LIE_QCOL_IDLE && queued==before);
        bad[1]=requests[1];bad[0].remaining_outputs=0;
        assert(lie_cuda_qwen_collective_draft_begin(p,bad,2,.6,&e)==LIE_INVALID && p->phase==LIE_QCOL_IDLE && queued==before);
        printf("{\"case\":%u,\"kv_bits\":%u,\"depth\":%u,\"confidence\":0.6,\"streams\":[",kind,bits?8:0,p->options.depth);
        for(unsigned i=0;i<2;++i) {
            lie_qcol_segment s=p->batch[0].segments[i];lie_cuda_qwen_collective_draft_request r=requests[i];
            printf("%s{\"slot\":%u,\"position\":%u,\"mtp_len\":%u,\"mtp_drafted\":%u,\"source_row\":%u,\"remaining\":%u,\"tokens\":[",i?",":"",s.slot,p->positions[s.slot],p->mtp_positions[s.slot],p->mtp_drafted[s.slot],s.at,r.remaining_outputs);
            for(unsigned j=0;j<s.rows;++j)printf("%s%d",j?",":"",p->verified[i].tokens[j]);
            printf("],\"copy\":[");for(unsigned j=0;j<r.copy_count;++j)printf("%s%d",j?",":"",r.copy_tokens[j]);printf("]}");
        }
        printf("],\"steps\":[");require(lie_cuda_qwen_collective_draft_begin(p,requests,2,.6,&e),&e);copies[0]=999;other[0]=999;
        unsigned drains=syncs,workers=streams,generation=0;
        if(p->phase==LIE_QCOL_DRAFT_STAGE) {
            draft_owner=p;mtp_active=&p->mtp;watched_stage=p->mtp.b.staged_event;stage_wait=1;
            before=queued;require(lie_cuda_qwen_collective_step(p,&e),&e);assert(p->phase==LIE_QCOL_DRAFT_STAGE && queued==before && !p->mtp.staged);
        }
        while(p->phase!=LIE_QCOL_IDLE) {
            assert(p->phase==LIE_QCOL_DRAFT_STAGE && generation<6);
            const lie_draft_chain_window *windows;uint32_t n;require(lie_draft_chain_next(p->draft_chain,&windows,&n,&e),&e);
            uint32_t firsts[16];for(unsigned i=0;i<n;++i)firsts[i]=p->draft_positions[windows[i].slot];
            mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_selections=mtp_mm_count=draft_source_count=0;
            /* Multi attention owns its input projection internally: the
             * direct qmm endpoints are both FCs, attention output and head. */
            advance(p,LIE_QCOL_DRAFT_DEVICE);assert(mtp_norms==2 && mtp_adds==1 && mtp_readouts==1 && mtp_f32==1 && mtp_mm_count==4 && draft_source_count==n);
            assert(p->mtp_tables.streams==n && p->mtp_info.rows==p->mtp.rows && p->mtp_tables.layers==1);
            printf("%s{\"windows\":[",generation?",":"");
            for(unsigned i=0;i<n;++i) {
                lie_qcol_segment s=p->mtp.segments[i];assert(s.slot==windows[i].slot && s.rows==windows[i].rows && p->mtp_segments[i].first==firsts[i]);
                assert(draft_source_kind[i]==(unsigned)windows[i].source && draft_source_row[i]==windows[i].source_row);
                assert(((int32_t*)p->mtp.b.tensors[LIE_QWB_LAST_HOST].data)[i]==(int32_t)(s.at+s.rows-1));
                printf("%s{\"slot\":%u,\"mtp_len\":%u,\"source\":%u,\"source_row\":%u,\"tokens\":[",i?",":"",s.slot,firsts[i],draft_source_kind[i],draft_source_row[i]);
                for(unsigned j=0;j<s.rows;++j) {int32_t token=((int32_t*)p->mtp.b.tensors[LIE_QWB_IDS_HOST].data)[s.at+j];assert(token==windows[i].tokens[j]);printf("%s%d",j?",":"",token);}
                printf("]}");
            }
            assert(!p->draft_valid && syncs==drains && streams==workers);
            uint32_t accepted=p->mtp_positions[a];wait_gpu=1;require(lie_cuda_qwen_collective_step(p,&e),&e);
            assert(p->phase==LIE_QCOL_DRAFT_DEVICE && p->mtp_positions[a]==accepted && p->mtp_ints.data);
            require(lie_cuda_qwen_collective_step(p,&e),&e);assert(!p->mtp_ints.data && !p->mtp_ptrs.data && !p->mtp_caps.data);
            printf("],\"picks\":[");
            if(p->phase==LIE_QCOL_DRAFT_PICKS) {
                lie_cuda_qwen_collective_draft_view view;require(lie_cuda_qwen_collective_draft_get(p,&view,&e),&e);
                assert(view.count && view.vocabulary==79591 && view.logits.data==p->mtp.b.tensors[LIE_QWB_LOGITS].data && view.logits.bytes==(uint64_t)p->mtp.count*79591*2);
                lie_draft_pick picks[16];
                for(unsigned i=0;i<view.count;++i) {
                    lie_draft_chain_pick_row row=view.rows[i];double probability=.95;
                    if(kind==1 && ((row.slot==0 && generation==0) || (row.slot==1 && generation==1)))probability=.1;
                    if(kind==2 && row.slot==0 && generation==2)probability=.1;
                    picks[i]=(lie_draft_pick){100+(int32_t)generation*16+(int32_t)row.slot,probability};
                    printf("%s{\"slot\":%u,\"logit_row\":%u,\"residual_row\":%u,\"position\":%llu,\"token\":%d,\"probability\":%.17g}",i?",":"",row.slot,row.logit_row,row.residual_row,(unsigned long long)row.position,picks[i].token,picks[i].probability);
                }
                int32_t token=picks[0].token;picks[0].token=-1;before=queued;
                assert(lie_cuda_qwen_collective_draft_picked(p,picks,view.count,&e)==LIE_INVALID && p->phase==LIE_QCOL_DRAFT_PICKS && queued==before);picks[0].token=token;
                require(lie_cuda_qwen_collective_draft_picked(p,picks,view.count,&e),&e);
            } else assert(p->phase==LIE_QCOL_IDLE);
            printf("]}");++generation;
        }
        require(lie_cuda_qwen_collective_draft_results(p,&results,&count,&e),&e);assert(count==2);
        printf("],\"results\":[");for(unsigned i=0;i<count;++i) {
            lie_draft_chain_result r=results[i];assert(p->mtp_positions[r.slot]==r.mtp_len && p->mtp_drafted[r.slot]==r.mtp_drafted);
            printf("%s{\"slot\":%u,\"mtp_len\":%u,\"mtp_drafted\":%u,\"tokens\":[",i?",":"",r.slot,r.mtp_len,r.mtp_drafted);
            for(unsigned j=0;j<r.count;++j)printf("%s%d",j?",":"",r.tokens[j]);
            printf("]}");
        }puts("]}");
        before=queued;assert(lie_cuda_qwen_collective_draft_begin(p,requests,2,.6,&e)==LIE_INVALID && queued==before);
        if(kind!=6)assert(p->positions[a]==(kind==7?4:5) && p->positions[b]==(kind==7?4:6));
        assert(p->pending_kept[a]==(kind==7?1:2) && p->pending_kept[b]==(kind==7?1:3));
        require(lie_cuda_qwen_collective_reset(p,a,&e),&e);assert(!p->mtp_drafted[a] && !p->draft_valid);
        watched_stage=NULL;draft_owner=NULL;mtp_active=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    if(quiet)return;
    for(unsigned boundary=0;boundary<11;++boundary) {
        lie_cuda_memory *memory=NULL;uint32_t a,b;lie_cuda_qwen_collective *p=draft_fixture(&memory,8,6,&a,&b);
        lie_cuda_qwen_collective_draft_request request[]={{a,8,0,NULL},{b,5,0,NULL}};
        if(boundary==0) {fail_fill=1;assert(lie_cuda_qwen_collective_draft_begin(p,request,2,.6,&e)==LIE_BACKEND_FAILED);fail_fill=0;}
        else {
            require(lie_cuda_qwen_collective_draft_begin(p,request,2,.6,&e),&e);draft_owner=p;mtp_active=&p->mtp;watched_stage=p->mtp.b.staged_event;draft_source_count=mtp_mm_count=stage_copies=0;
            fail_stage_query=boundary==1;fail_stage_copy=boundary==2?1:boundary==3?2:boundary==4?3:boundary==5?5:0;
            fail_model=boundary==6;fail_fill=boundary==7;fail_completion_arm=boundary==8;draft_status_fault=boundary==9;fail_completion_observe=boundary==10;
            if(boundary>=9)advance(p,LIE_QCOL_DRAFT_DEVICE);
            assert(lie_cuda_qwen_collective_step(p,&e)==LIE_BACKEND_FAILED);
        }
        assert(p->phase==LIE_QCOL_FAILED && p->mtp_positions[a]==10 && p->mtp_positions[b]==14 && p->mtp_drafted[a]==2 && p->positions[a]==5 && !p->draft_valid);
        assert(lie_cuda_qwen_collective_step(p,&e)==LIE_BACKEND_FAILED);
        fail_stage_query=fail_stage_copy=fail_model=fail_fill=fail_completion_arm=fail_completion_observe=draft_status_fault=0;watched_stage=NULL;draft_owner=NULL;mtp_active=NULL;
        require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    puts("Original collective draft binding: sixteen BF16/KV8 traces, sampled physical tokens, independent frontiers, staged/completion retry and eleven failure retirements PASS (HOST ONLY)");
}
#include "initial_packet_collective_fixture.h"
static void packet_storage_controls(void) {
    lie_error e={0};unsigned failures=0;
    for(unsigned kind=0;kind<2;++kind) {
        uint32_t vocabulary=kind?79591:17;
        lie_draft_sampling sampling[2]={0};
        lie_cuda_draft_packet_options o={1,sizeof(o),{1,sizeof(lie_draft_sampler_options),vocabulary,vocabulary,2,sampling,NULL,SIZE_MAX},UINT64_MAX,UINT64_MAX,UINT64_MAX};
        lie_cuda_memory *m=memory();lie_cuda_draft_packet *p=NULL;calls=0;
        require(lie_cuda_draft_packet_create(m,&o,&p,&e),&e);unsigned attempts=calls;
        require(lie_cuda_draft_packet_close_retired(&p,&e),&e);clean(&m);
        for(unsigned i=1;i<=attempts;++i) {
            m=memory();p=NULL;calls=0;fail_at=i;assert(lie_cuda_draft_packet_create(m,&o,&p,&e)!=LIE_OK);fail_at=0;
            require(lie_cuda_draft_packet_close_retired(&p,&e),&e);clean(&m);++failures;
        }
        m=memory();p=NULL;lie_cuda_draft_packet_options small=o;small.metadata_budget_bytes=0;
        assert(lie_cuda_draft_packet_create(m,&small,&p,&e)==LIE_RESOURCE_LIMIT && !p);clean(&m);
        for(unsigned budget=0;budget<2;++budget) {
            m=memory();p=NULL;small=o;if(budget)small.pinned_budget_bytes=0;else small.device_budget_bytes=0;
            assert(lie_cuda_draft_packet_create(m,&small,&p,&e)==LIE_RESOURCE_LIMIT && p);
            require(lie_cuda_draft_packet_close_retired(&p,&e),&e);clean(&m);
        }
        m=memory();p=NULL;require(lie_cuda_draft_packet_create(m,&o,&p,&e),&e);
        void *source=NULL,*guard=NULL;uint64_t bytes=(uint64_t)vocabulary*4;
        require(lie_cuda_memory_allocate(m,bytes,&source,&e),&e);require(lie_cuda_memory_allocate(m,4,&guard,&e),&e);
        uint32_t selected[]={1,0},slots[]={1,0};uint64_t positions[]={1234,4321};lie_cuda_span input={source,bytes},flag={guard,4};
        unsigned before=queued;packet_op_count=packet_reads=0;
        assert(lie_cuda_draft_packet_submit(p,input,2,selected,slots,positions,2,flag,&e)==LIE_INVALID && queued==before && !p->busy);
        assert(lie_cuda_draft_packet_submit(p,input,2,selected,slots,positions,0,flag,&e)==LIE_INVALID && queued==before);
        lie_cuda_span invalid=input;invalid.bytes--;
        assert(lie_cuda_draft_packet_submit(p,invalid,2,selected,slots,positions,1,flag,&e)==LIE_INVALID && queued==before);
        invalid=input;invalid.data=(char *)invalid.data+1;
        assert(lie_cuda_draft_packet_submit(p,invalid,2,selected,slots,positions,1,flag,&e)==LIE_INVALID && queued==before);
        assert(lie_cuda_draft_packet_submit(p,input,2,selected,slots,positions,1,(lie_cuda_span){source,4},&e)==LIE_INVALID && queued==before);
        packet_ops[0]=99;require(lie_cuda_draft_packet_submit(p,input,2,selected,slots,positions,1,flag,&e),&e);
        assert(packet_op_count==9 && packet_ops[0]==LIE_PACKET_FILTER && packet_reads==1);
        assert(lie_cuda_draft_packet_submit(p,input,2,selected,slots,positions,1,flag,&e)==LIE_INVALID);
        queued=0; /* inert enclosing completion; no production wait added */
        lie_draft_pick pick={-99,-99};
        assert(lie_cuda_draft_packet_sample_retired(p,&pick,2,&e)==LIE_INVALID && pick.token==-99 && pick.probability==-99);
        assert(lie_cuda_draft_packet_sample_retired(p,p->host.data,1,&e)==LIE_INVALID);
        require(lie_cuda_draft_packet_sample_retired(p,&pick,1,&e),&e);
        assert(pick.token==(int32_t)vocabulary-1 && pick.probability==exp(-.03125) && !p->busy);
        require(lie_cuda_draft_packet_close_retired(&p,&e),&e);
        require(lie_cuda_memory_retire(m,(lie_cache_buffer){source,bytes},&e),&e);require(lie_cuda_memory_retire(m,(lie_cache_buffer){guard,4},&e),&e);clean(&m);
    }
    printf("Packet storage: %u observed allocation/owner-call failure retirements and six budget refusals PASS (HOST ONLY)\n",failures);
}
static void packet_controls(unsigned quiet) {
    lie_error e={0};
    for(unsigned bits=0;bits<2;++bits)for(unsigned kind=0;kind<5;++kind) {
        lie_cuda_memory *memory=NULL;uint32_t a,b;lie_cuda_qwen_collective *p=draft_fixture(&memory,bits?8:0,6,&a,&b);
        lie_draft_sampling sampling[2]={0};
        if(kind==1 || kind==2)sampling[0]=(lie_draft_sampling){{.temperature=.8,.top_k=20,.top_p=.95,.seed=1234},.1,1};
        if(kind==2)sampling[1]=(lie_draft_sampling){{.temperature=.7,.top_k=0,.top_p=.85,.seed=93},.2,1};
        unsigned queries=packet_queries,before=queued;uint64_t base_device=p->sizes.device_bytes,base_pinned=p->sizes.pinned_bytes,base_meta=p->sizes.metadata_bytes;
        lie_draft_sampling invalid[2]={sampling[0],sampling[1]};invalid[0].min_p=NAN;
        assert(lie_cuda_qwen_collective_draft_prepare(p,invalid,2,&e)==LIE_INVALID && p->phase==LIE_QCOL_IDLE && !p->draft_packet && queued==before);
        require(lie_cuda_qwen_collective_draft_prepare(p,sampling,2,&e),&e);
        assert(packet_queries==queries+2 && queued==before && p->draft_map && p->draft_packet);
        lie_cuda_draft_packet_sizes sizes;require(lie_cuda_draft_packet_snapshot(p->draft_packet,&sizes,&e),&e);
        assert(p->sizes.device_bytes==base_device+sizes.device_bytes && p->sizes.pinned_bytes==base_pinned+sizes.pinned_bytes && p->sizes.metadata_bytes==base_meta+sizes.metadata_bytes+79591u*4);
        assert(lie_cuda_qwen_collective_draft_prepare(p,sampling,2,&e)==LIE_INVALID && p->phase==LIE_QCOL_IDLE);
        memset(sampling,0,sizeof(sampling)); /* configurations are copied */
        int32_t copies[]={201,202,203};
        lie_cuda_qwen_collective_draft_request requests[]={{a,8,kind>=3?3:0,copies},{b,5,kind==4?3:0,copies}};
        require(lie_cuda_qwen_collective_draft_begin(p,requests,2,.6,&e),&e);
        draft_owner=p;mtp_active=&p->mtp;watched_stage=p->mtp.b.staged_event;
        unsigned rounds=0,workers=streams,drains=syncs,events_before=events;
        while(p->phase!=LIE_QCOL_IDLE) {
            assert(p->phase==LIE_QCOL_DRAFT_STAGE && rounds<6);packet_ops[0]=99;packet_op_count=0;packet_reads=0;
            mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_selections=mtp_mm_count=draft_source_count=0;
            unsigned arms=completion_arms;advance(p,LIE_QCOL_DRAFT_DEVICE);
            uint32_t n=p->draft_packet_pending;
            assert(completion_arms==arms+1);
            if(n) {
                const unsigned normal[]={LIE_PACKET_F32,6,7,LIE_PACKET_INDEX_F32,LIE_PACKET_COLUMN_F32,LIE_PACKET_CAT,LIE_PACKET_STATUS,8};
                unsigned at=0;if(n!=p->mtp.count)assert(packet_ops[at++]==LIE_PACKET_FILTER);
                assert(packet_op_count==at+8 && packet_reads==1);
                for(unsigned j=0;j<8;++j)assert(packet_ops[at+j]==normal[j]);
                assert(packet_args.layout.rows==n && packet_args.source_rows==p->mtp.count);
                uint32_t expected_k=1;
                for(unsigned j=0;j<n;++j)if((kind==1 || kind==2) && !p->draft_packet->slots[j])expected_k=28;
                assert(packet_args.layout.k==expected_k);
            } else assert(!packet_reads && !packet_op_count && kind==4);
            uint32_t accepted=p->mtp_positions[a];wait_gpu=1;before=queued;
            require(lie_cuda_qwen_collective_step(p,&e),&e);assert(p->phase==LIE_QCOL_DRAFT_DEVICE && p->mtp_positions[a]==accepted && queued==before);
            require(lie_cuda_qwen_collective_step(p,&e),&e);
            assert(p->phase==LIE_QCOL_DRAFT_STAGE || p->phase==LIE_QCOL_IDLE);
            assert(streams==workers && syncs==drains && events==events_before && packet_queries==queries+2);
            if(n) {
                lie_cuda_draft_packet *packet=p->draft_packet;const float *got=packet->host.data;
                printf("{\"kind\":%u,\"kv_bits\":%u,\"depth\":%u,\"source_rows\":%u,\"vocabulary\":%u,\"k\":%u,\"rows\":[",kind,bits?8:0,rounds,packet_args.source_rows,sizes.vocabulary,packet_args.layout.k);
                const lie_draft_chain_result *result_rows;uint32_t result_count;require(lie_draft_chain_results(p->draft_chain,&result_rows,&result_count,&e),&e);
                for(unsigned i=0;i<n;++i) {
                    const lie_draft_chain_result *result_row=NULL;
                    for(unsigned j=0;j<result_count;++j)if(result_rows[j].slot==packet->slots[i])result_row=result_rows+j;
                    assert(result_row && result_row->count);uint32_t k=packet_args.layout.k;const float *row=got+(uint64_t)i*(2*k+3);
                    assert(packet_choices[i].token==result_row->tokens[result_row->count-1]);
                    printf("%s{\"slot\":%u,\"selected\":%u,\"position\":%llu,\"token\":%d,\"probability\":%.17g,\"values\":[",i?",":"",packet->slots[i],packet_args.selected[i],(unsigned long long)packet->positions[i],packet_choices[i].token,packet_choices[i].probability);
                    for(unsigned j=0;j<k;++j)printf("%s%.9g",j?",":"",row[j]);
                    printf("],\"columns\":[");
                    for(unsigned j=0;j<k;++j)printf("%s%.9g",j?",":"",row[k+j]);
                    printf("],\"top\":%.9g,\"top_column\":%.9g,\"logsumexp\":%.9g}",row[2*k],row[2*k+1],row[2*k+2]);
                }printf("],\"ops\":[");
                for(unsigned i=0;i<packet_op_count;++i)printf("%s%u",i?",":"",packet_ops[i]);
                puts("]}");
            }
            ++rounds;
        }
        const lie_draft_chain_result *results;uint32_t n;require(lie_cuda_qwen_collective_draft_results(p,&results,&n,&e),&e);assert(n==2);
        if(kind>=3)assert(results[0].count==3 && results[0].tokens[0]==201);
        if(kind==4)assert(results[1].count==2 && !packet_reads);
        watched_stage=NULL;draft_owner=NULL;mtp_active=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    if(quiet)return;
    packet_storage_controls();
    /* Every component enqueue and D2H frontier, SDK refusal, device guard,
     * malformed index and the existing completion-arm failure retain loans. */
    for(unsigned boundary=1;boundary<=12;++boundary) {
        lie_cuda_memory *memory=NULL;uint32_t a,b;lie_cuda_qwen_collective *p=draft_fixture(&memory,8,6,&a,&b);
        lie_draft_sampling sampling[2]={0};require(lie_cuda_qwen_collective_draft_prepare(p,sampling,2,&e),&e);
        lie_cuda_qwen_collective_draft_request requests[]={{a,8,0,NULL},{b,5,0,NULL}};
        require(lie_cuda_qwen_collective_draft_begin(p,requests,2,.6,&e),&e);draft_owner=p;mtp_active=&p->mtp;watched_stage=p->mtp.b.staged_event;
        packet_op_count=packet_reads=0;packet_fail=boundary<=8?boundary:0;packet_sdk_fail=boundary==9;
        mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_selections=mtp_mm_count=draft_source_count=0;
        draft_status_fault=boundary==10;packet_bad_column=boundary==11;fail_completion_arm=boundary==12;
        if(boundary==10 || boundary==11)advance(p,LIE_QCOL_DRAFT_DEVICE);
        assert(lie_cuda_qwen_collective_step(p,&e)!=LIE_OK && p->phase==LIE_QCOL_FAILED && p->mtp_positions[a]==10 && p->positions[a]==5);
        assert(p->draft_packet && p->draft_packet->arena.data && p->draft_packet->host.data);
        if(boundary<=8)assert(packet_op_count==boundary);
        if(boundary==9)assert(!packet_op_count);
        packet_fail=packet_sdk_fail=draft_status_fault=packet_bad_column=fail_completion_arm=0;
        watched_stage=NULL;draft_owner=NULL;mtp_active=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    puts("Original packet binding: ten BF16/KV8 greedy/stochastic/copy controls, one D2H/existing completion and twelve failure retirements PASS (HOST ONLY; NO GPU MATH)");
}
static void print_ids(const int32_t *ids,uint32_t n) {
    putchar('[');for(uint32_t i=0;i<n;++i)printf("%s%d",i?",":"",ids[i]);putchar(']');
}
static void verification_controls(unsigned quiet) {
    lie_error e={0};
    for(unsigned bits=0;bits<2;++bits)for(unsigned kind=0;kind<10;++kind) {
        lie_cuda_memory *memory=NULL;uint32_t a,b;lie_cuda_qwen_collective *p=draft_fixture(&memory,bits?8:0,6,&a,&b);
        int32_t ids_a[]={40,41,42,43},ids_b[]={50,51,52,53,54},sample_a[]={41,42,60,61},sample_b[]={51,52,70},eos[]={99};
        uint32_t rows_a=4,room_a=8,room_b=kind%3==0?1:kind%3==1?2:8,count=2;
        if(kind==1 || kind==7)sample_a[2]=43;
        if(kind==2)sample_a[0]=60;
        if(kind==3)eos[0]=41;
        if(kind==4)eos[0]=42;
        if(kind==5)room_a=1;
        if(kind==6)room_a=2;
        if(kind==8)rows_a=1;
        if(kind==9) {require(lie_cuda_qwen_collective_reset(p,b,&e),&e);assert(admit(p,5,8)==b);count=1;}
        moes=0;lie_cuda_qwen_collective_window windows[]={{a,0,rows_a,1,ids_a},{b,kind==9,kind==9?5:3,1,ids_b}};
        require(lie_cuda_qwen_collective_make_room(p,&e),&e);require(lie_cuda_qwen_collective_begin(p,windows,2,&e),&e);advance(p,LIE_QCOL_READY);
        lie_pending_rows_status before;require(lie_pending_rows_snapshot(p->view.gdn.core,&before,&e),&e);
        int64_t prior_history[16][2];for(unsigned slot=0;slot<2;++slot)memcpy(prior_history[slot],p->slots->states[slot].history,16);
        uint32_t old_a=p->positions[a],old_b=p->positions[b],pending_b=p->pending_kept[b];
        lie_cuda_qwen_collective_verification requests[]={{a,rows_a,room_a,1,sample_a,eos},{b,3,room_b,0,sample_b,NULL}};
        const lie_cuda_qwen_collective_verified *results=(void *)(uintptr_t)1;uint32_t n=99;
        assert(lie_cuda_qwen_collective_verified_get(p,&results,&n,&e)==LIE_INVALID && n==99 && results==(void *)(uintptr_t)1);
        /* A bad later stream cannot submit the earlier stream's commit. */
        if(count==2) {
            unsigned submissions=queued;int32_t kept_a=p->kept[a],kept_b=p->kept[b];
            for(unsigned invalid=0;invalid<7;++invalid) {
                lie_cuda_qwen_collective_verification bad[2]={requests[0],requests[1]};int32_t wrong[]={-1,52,70};
                switch(invalid) {case 0:bad[1].rows--;break;case 1:bad[1].slot=a;break;case 2:bad[1].remaining_outputs=0;break;
                case 3:bad[1].sampled=wrong;break;case 4:bad[1].sampled=(int32_t *)((char *)sample_b+1);break;
                case 5:bad[1].sampled=p->verify_tokens;break;default:bad[1].eos_count=1;break;}
                assert(lie_cuda_qwen_collective_verify(p,bad,2,&e)==LIE_INVALID && p->phase==LIE_QCOL_READY && queued==submissions);
                assert(p->kept[a]==kept_a && p->kept[b]==kept_b && p->positions[a]==old_a && p->positions[b]==old_b);
            }
        }
        verify_owner=p;memset(verify_positions,0,sizeof(verify_positions));memset(verify_shifts,0,sizeof(verify_shifts));
        unsigned arms=completion_arms,drains=syncs,allocations=calls;
        require(lie_cuda_qwen_collective_verify(p,requests,count,&e),&e);
        if(!(p->phase==LIE_QCOL_IDLE && completion_arms==arms+1 && syncs==drains && calls>allocations && p->queued_gdn_active))
            fprintf(stderr,"verify frontier kind=%u count=%u phase=%u completion=%u/%u sync=%u/%u calls=%u/%u cycle=%u queued_gdn=%u error=%s\n",kind,count,(unsigned)p->phase,completion_arms,arms,syncs,drains,calls,allocations,p->cycle_active,p->queued_gdn_active,e.message);
        assert(p->phase==LIE_QCOL_IDLE && completion_arms==arms+1 && syncs==drains && calls>allocations && p->queued_gdn_active);
        /* Original GDN count-table allocation remains part of acceptance;
         * this new metadata verifier itself adds no allocation or completion. */
        sample_a[0]=0;sample_b[0]=0;eos[0]=0;
        assert(p->decode_published && p->positions[a]==old_a+(uint32_t)p->kept[a] && p->pending_kept[a]==(uint32_t)p->kept[a]);
        if(kind==9)assert(p->positions[b]==old_b && p->pending_kept[b]==pending_b);
        else assert(p->positions[b]==old_b+(uint32_t)p->kept[b] && p->pending_kept[b]==(uint32_t)p->kept[b]);
        wait_gpu=1;require(lie_cuda_qwen_collective_step(p,&e),&e);assert(p->phase==LIE_QCOL_IDLE && p->queued_gdn_active && p->positions[a]==old_a+(uint32_t)p->kept[a]);
        require(lie_cuda_qwen_collective_verified_get(p,&results,&n,&e),&e);assert(n==count && !p->queued_gdn_active);
        lie_pending_rows_status after;require(lie_pending_rows_snapshot(p->view.gdn.core,&after,&e),&e);
        assert(after.current_parity==1-before.current_parity && after.accepted_rounds==before.accepted_rounds+1);
        for(uint32_t i=0;i<count;++i) {
            uint32_t slot=results[i].slot,kept=results[i].kept;const int32_t *ids=i?ids_b:ids_a;
            assert(results[i].accepted_drafts==kept-1 && p->pending_kept[slot]==kept && verify_shifts[slot]==kept);
            assert(p->positions[slot]==(i?old_b:old_a)+kept && verify_positions[slot]==p->positions[slot]);
            for(uint32_t j=0;j<2;++j) {int64_t at=(int64_t)kept-2+j;assert(p->slots->states[slot].history[j]==(at>=0?ids[at]:prior_history[slot][2+at]));}
            if(quiet) {
                printf("{\"bits\":%u,\"case\":%u,\"slot\":%u,\"at\":%u,\"rows\":%u,\"room\":%u,\"eos\":",bits?8:0,kind,slot,i?rows_a:0,requests[i].rows,requests[i].remaining_outputs);
                int32_t original_eos=kind==3?41:kind==4?42:99;print_ids(&original_eos,i?0:1);
                printf(",\"tokens\":");print_ids(ids,requests[i].rows);
                int32_t original_a[]={kind==2?60:41,42,(kind==1 || kind==7)?43:60,61},original_b[]={51,52,70};
                printf(",\"sampled\":");print_ids(i?original_b:original_a,requests[i].rows);
                printf(",\"new\":");print_ids(results[i].tokens,kept);
                printf(",\"kept\":%u,\"prior_position\":%u,\"position\":%u,\"prior_history\":[%lld,%lld],\"history\":[%lld,%lld]}\n",kept,i?old_b:old_a,p->positions[slot],(long long)prior_history[slot][0],(long long)prior_history[slot][1],(long long)p->slots->states[slot].history[0],(long long)p->slots->states[slot].history[1]);
            }
        }
        if(kind==9)assert(p->positions[b]==5 && !p->pending_kept[b] && p->slots->states[b].history[0]==53 && p->slots->states[b].history[1]==54);
        verify_owner=NULL;
        /* Actual next-round pending operands retain prefix counts and global
         * original row indices; they do not become verified token IDs. */
        uint32_t ka=p->pending_kept[a],kb=p->pending_kept[b];int32_t next[]={80,81};
        windows[0]=(lie_cuda_qwen_collective_window){a,0,1,1,next};windows[1]=(lie_cuda_qwen_collective_window){b,0,1,1,next+1};
        require(lie_cuda_qwen_collective_begin(p,windows,2,&e),&e);
        advance(p,LIE_QCOL_RUNNABLE); /* Staging now precedes the table loan. */
        lie_pending_rows_view operands;require(lie_pending_rows_borrow(p->view.gdn.core,p->ticket,&operands,&e),&e);
        assert(operands.segments[0].pending_count==ka && operands.segments[0].pending_base==0);
        assert(operands.segments[1].pending_count==kb && (!kb || operands.segments[1].pending_base==rows_a));
        assert(lie_cuda_qwen_collective_verified_get(p,&results,&n,&e)==LIE_INVALID);
        require(lie_cuda_qwen_collective_cancel(p,&e),&e);
        require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    for(unsigned failure=0;failure<5;++failure) {
        lie_cuda_memory *memory=NULL;uint32_t a,b;lie_cuda_qwen_collective *p=draft_fixture(&memory,8,6,&a,&b);
        moes=0;int32_t ids[]={40,41,42},samples[]={41,60,61};
        lie_cuda_qwen_collective_window windows[]={{a,0,3,1,ids},{b,0,3,1,ids}};
        require(lie_cuda_qwen_collective_begin(p,windows,2,&e),&e);advance(p,LIE_QCOL_READY);
        lie_cuda_qwen_collective_verification v[]={{a,3,8,0,samples,NULL},{b,3,8,0,samples,NULL}};
        fail_fill=failure==0;fail_completion_arm=failure==1;
        lie_status status=lie_cuda_qwen_collective_verify(p,v,2,&e);
        if(failure<2)assert(status==LIE_BACKEND_FAILED && p->phase==LIE_QCOL_FAILED);
        else {
            require(status,&e);fail_completion_observe=failure==2;
            if(failure==3) {
                lie_cuda_gdn_cycle *cycle=p->queued_gdn_cycle;assert(cycle && cycle->round.host);
                uint32_t *status=(uint32_t *)cycle->round.host+cycle->options.max_streams;
                *status=1;
            }
            if(failure==4) {observed=p->slots->gdn;query_cycle=p->queued_gdn_cycle;fail_query_frontier=2;}
            lie_status step_status=lie_cuda_qwen_collective_step(p,&e);
            if(step_status!=LIE_BACKEND_FAILED || p->phase!=LIE_QCOL_FAILED)
                fprintf(stderr,"verification step failure index=%u status=%u phase=%u queued=%u settled=%u verify_valid=%u error=%s\n",failure,(unsigned)step_status,(unsigned)p->phase,p->queued_gdn_active,p->queued_gdn_settled,p->verify_valid,e.message);
            assert(step_status==LIE_BACKEND_FAILED && p->phase==LIE_QCOL_FAILED);
        }
        const lie_cuda_qwen_collective_verified *out=(void *)(uintptr_t)1;uint32_t n=99;
        assert(lie_cuda_qwen_collective_verified_get(p,&out,&n,&e)==LIE_BACKEND_FAILED && out==(void *)(uintptr_t)1 && n==99);
        if(!(p->positions[a]==5+(p->decode_published?(uint32_t)p->kept[a]:0u) &&
             p->positions[b]==6+(p->decode_published?(uint32_t)p->kept[b]:0u) && !p->verify_valid))
            fprintf(stderr,"failure state index=%u positions=%u/%u expected=%u/%u published=%u kept=%d/%d verify_valid=%u pending=%u/%u phase=%u\n",failure,p->positions[a],p->positions[b],5+(p->decode_published?(uint32_t)p->kept[a]:0u),6+(p->decode_published?(uint32_t)p->kept[b]:0u),p->decode_published,p->kept[a],p->kept[b],p->verify_valid,p->pending_kept[a],p->pending_kept[b],(unsigned)p->phase);
        assert(p->positions[a]==5+(p->decode_published?(uint32_t)p->kept[a]:0u) &&
               p->positions[b]==6+(p->decode_published?(uint32_t)p->kept[b]:0u) && !p->verify_valid);
        fail_fill=fail_completion_arm=fail_completion_observe=fail_query_frontier=0;observed=NULL;query_cycle=NULL;
        require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&memory);
    }
    if(!quiet)puts("Collective verify: 20 prefix/mixed controls, next-round operands and five failed-commit retirements passed (HOST metadata only)");
}
#include "sampling_streams_collective_fixture.h"
#include "request_round_collective_fixture.h"
static void ple_stage_controls(void) {
    lie_error e={0};lie_cuda_memory_options mem={1,sizeof(mem),{1,sizeof(lie_cache_pool_options),4096,256,UINT64_C(64)<<30},UINT64_MAX};
    lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),5,6,512,16391,8,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    int32_t tokens[]={1,2,3,4,5,6,7,8};
    for(unsigned bf16=0;bf16<2;++bf16)for(unsigned cancel=0;cancel<2;++cancel) {
        ple_table_bits=bf16?16:4;uint32_t planes=bf16?1:3;
        lie_cuda_memory *m=NULL;lie_cuda_qwen_collective *p=NULL;
        require(lie_cuda_memory_create(&mem,&m,&e),&e);require(lie_cuda_qwen_collective_create((void *)1,m,(void *)1,(void *)1,&o,&p,&e),&e);
        uint32_t a=admit(p,3,8),b=admit(p,5,8);lie_cuda_qwen_collective_window windows[]={{a,1,3,1,tokens},{b,1,5,1,tokens+3}};
        require(lie_cuda_qwen_collective_make_room(p,&e),&e);ple_stage_ids=ple_stage_gathers=ple_stage_copies=0;ple_stage_owner=p;
        require(lie_cuda_qwen_collective_begin(p,windows,2,&e),&e);
        assert(ple_stage_ids==1 && ple_stage_gathers==1 && !ple_stage_copies);
        require(lie_cuda_qwen_collective_step(p,&e),&e);
        assert(p->phase==LIE_QCOL_IO && ple_stage_gathers==2 && ple_stage_copies==planes);
        if(cancel) {
            require(lie_cuda_qwen_collective_cancel(p,&e),&e);wait_io=1;
            assert(lie_cuda_qwen_collective_close(&p,&e)==LIE_INVALID && p);
        } else {
            require(lie_cuda_qwen_collective_step(p,&e),&e);
            assert(p->phase==LIE_QCOL_RUNNABLE && ple_stage_ids==1 && ple_stage_gathers==2 && ple_stage_copies==2*planes);
            require(lie_cuda_qwen_collective_cancel(p,&e),&e);
        }
        ple_stage_owner=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);
        assert(!reads[0].active && !reads[1].active);
    }
    ple_table_bits=4;
}
#ifndef LIE_QWEN_COLLECTIVE_FIXTURE_MAIN
#define LIE_QWEN_COLLECTIVE_FIXTURE_MAIN main
#endif
int LIE_QWEN_COLLECTIVE_FIXTURE_MAIN(int argc,char **argv) {
    if(argc==2 && (!strcmp(argv[1],"--requests") || !strcmp(argv[1],"--request-traces"))) {model();request_round_controls(!strcmp(argv[1],"--request-traces"));lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && !strcmp(argv[1],"--sampling")) {model();main_sampling_controls();lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && (!strcmp(argv[1],"--verify") || !strcmp(argv[1],"--verification-traces"))) {model();verification_controls(!strcmp(argv[1],"--verification-traces"));lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && (!strcmp(argv[1],"--packets") || !strcmp(argv[1],"--packet-traces"))) {model();packet_controls(!strcmp(argv[1],"--packet-traces"));lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && (!strcmp(argv[1],"--initial-packets") || !strcmp(argv[1],"--initial-packet-traces"))) {model();initial_packet_controls(!strcmp(argv[1],"--initial-packet-traces"));lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && (!strcmp(argv[1],"--draft") || !strcmp(argv[1],"--chains"))) {model();mtp_draft_controls(!strcmp(argv[1],"--chains"));lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && !strcmp(argv[1],"--absorb")) {model();mtp_absorb_controls();lie_qwen_ngram_destroy(&ngram);return 0;}
    if(argc==2 && !strcmp(argv[1],"--mtp")) {model();mtp_forward_controls();lie_qwen_ngram_destroy(&ngram);return 0;}
    assert(argc==1);
    model();ple_stage_controls();lie_error e={0};lie_cuda_memory_options mem={1,sizeof(mem),{1,sizeof(lie_cache_pool_options),4096,256,UINT64_C(64)<<30},UINT64_MAX};lie_cuda_memory *m=NULL;require(lie_cuda_memory_create(&mem,&m,&e),&e);
    lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),5,6,512,16391,8,UINT64_MAX,UINT64_MAX,UINT64_MAX};lie_cuda_qwen_collective *p=NULL;
    lie_cuda_qwen_collective_options old=o;old.abi_version=1;lie_cuda_qwen_collective_sizes untouched={0};assert(lie_cuda_qwen_collective_plan((lie_qwen_model_weights *)&cfg,&old,&untouched,&e)==LIE_INVALID);
    require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    /* Full prompt growth occurs at admission, before any numerical forward.
     * With no live request, the original alone bypass survives a failed fit. */
    uint32_t probe=UINT32_MAX,limit=0,accepted=0;live_room=0;
    require(lie_cuda_qwen_collective_admit(p,16383,256,&probe,&limit,&accepted,&e),&e);
    assert(accepted && probe==4 && limit==1 && p->capacities[probe]==16391 && !p->positions[probe]);
    lie_cuda_qwen_collective_admission_status policy;require(lie_cuda_qwen_collective_admission_snapshot(p,&policy,&e),&e);
    assert(policy.policy.gate.held_bytes && policy.policy.free_slots==4 && policy.slots[probe].stream_id==0);
    uint32_t refused=99,refused_limit=88;accepted=7;
    require(lie_cuda_qwen_collective_admit(p,512,8,&refused,&refused_limit,&accepted,&e),&e);
    assert(!accepted && refused==99 && refused_limit==88 && p->phase==LIE_QCOL_IDLE);
    require(lie_cuda_qwen_collective_reset(p,probe,&e),&e);require(lie_cuda_qwen_collective_admission_snapshot(p,&policy,&e),&e);
    assert(!policy.policy.gate.held_bytes && policy.policy.free_slots==5 && p->capacities[probe]==256);live_room=UINT64_C(64)<<30;
    int32_t ids[512];for(unsigned i=0;i<512;++i)ids[i]=(int32_t)(10+i);
    uint32_t a=admit(p,257,8),b=admit(p,3,8);assert(a==4 && b==3 && p->capacities[a]==8192 && p->capacities[b]==256);
    lie_prompt_policy_piece pieces[16];uint32_t pieces_n=0;
    require(lie_cuda_qwen_collective_prompt_select(p,pieces,16,&pieces_n,&e),&e);
    assert(pieces_n==2 && pieces[0].slot==b && pieces[0].rows==3 && pieces[1].slot==a && pieces[1].rows==257);
    require(lie_cuda_qwen_collective_prompt_background(p,b,1,&e),&e);
    require(lie_cuda_qwen_collective_prompt_select(p,pieces,16,&pieces_n,&e),&e);assert(pieces[0].slot==a);
    require(lie_cuda_qwen_collective_prompt_background(p,b,0,&e),&e);
    lie_cuda_qwen_collective_window first[]={{b,1,3,1,ids},{a,1,257,1,ids}};round_trip(p,first,2);
    uint32_t live_slots[16],live_n=0;
    require(lie_cuda_qwen_collective_decode_select(p,live_slots,16,&live_n,&e),&e);assert(live_n==2 && live_slots[0]==b && live_slots[1]==a);
    assert(p->positions[a]==257 && p->positions[b]==3 && chains==6 && moes==4 && heads==1 && convs==2);
    uint32_t c=admit(p,33,8);assert(c==2);
    lie_cuda_qwen_collective_window mixed[]={{a,0,1,1,ids},{b,0,1,1,ids+1},{c,1,33,1,ids}};unsigned before=moes;round_trip(p,mixed,3);
    assert(p->positions[a]==258 && p->positions[b]==4 && p->positions[c]==33 && p->mixed_layers==4 && moes==before+4);
    require(lie_cuda_qwen_collective_prompt_timed(p,UINT64_C(1000000000),&e),&e);
    assert(p->prompt_timing.has_row && p->prompt_timing.row_seconds==1.0/33);
    assert(lie_cuda_qwen_collective_prompt_timed(p,1,&e)==LIE_INVALID);
    for(unsigned i=before;i<moes;++i)assert(moe_rows[i]==35);
    assert(trees==3 && chains==9 && convs==5);
    /* Omitted accepted contexts now retain their exact operand loans while
     * the selected peer advances, then rejoin with rebound HELD indices. */
    lie_cuda_qwen_collective_window omitted={c,0,1,1,ids};round_trip(p,&omitted,1);
    lie_cuda_qwen_collective_replay_status replay;require(lie_cuda_qwen_collective_replay_snapshot(p,&replay,&e),&e);
    assert(replay.detached_mask==((1u<<a)|(1u<<b)) && replay.detached==2 && !replay.restored && replay.copy_submissions==8 && replay.device_bytes);
    assert(p->positions[a]==258 && p->positions[b]==4 && p->positions[c]==34 && p->pending_kept[a]==1 && p->pending_kept[b]==1);
    round_trip(p,&omitted,1);require(lie_cuda_qwen_collective_replay_snapshot(p,&replay,&e),&e);
    assert(replay.detached==2 && !replay.restored && replay.copy_submissions==8 && p->positions[c]==35);
    lie_cuda_qwen_collective_window dec[]={{a,0,1,1,ids},{b,0,1,1,ids},{c,0,1,1,ids}};round_trip(p,dec,3);assert(trees==12 && p->positions[c]==36);
    require(lie_cuda_qwen_collective_replay_snapshot(p,&replay,&e),&e);
    assert(!replay.detached_mask && !replay.device_bytes && replay.detached==3 && replay.restored==3 && replay.copy_submissions==24 && replay.peak_device_bytes);
    require(lie_cuda_qwen_collective_reset(p,a,&e),&e);assert(!p->positions[a] && !p->pending_kept[a]);
    assert(p->capacities[a]==256);
    require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);assert(!weight_pins && !pipeline_pins && !reads[0].active && !reads[1].active);
    /* Actual cache-pressure binding at a retired round: oldest survives,
     * newest loses its context, its pending rows retire, survivors can resume. */
    require(lie_cuda_memory_create(&mem,&m,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    a=admit(p,248,8);b=admit(p,248,8);lie_cuda_qwen_collective_window pp[]={{a,1,248,1,ids},{b,1,248,1,ids}};round_trip(p,pp,2);
    lie_cuda_qwen_collective_window both[]={{a,0,1,1,ids},{b,0,1,1,ids}};round_trip(p,both,2);
    assert(p->positions[a]==249 && p->positions[b]==249 && p->capacities[a]==256 && p->capacities[b]==256);
    live_room=0;require(lie_cuda_qwen_collective_make_room(p,&e),&e);require(lie_cuda_qwen_collective_admission_snapshot(p,&policy,&e),&e);
    assert(policy.ended_mask==(1u<<b) && policy.policy.gate.ends==1 && !policy.policy.gate.waits && p->capacities[a]==8192 && !p->pending_kept[b] && !p->positions[b]);
    live_room=UINT64_C(64)<<30;lie_cuda_qwen_collective_window survivor={a,0,1,1,ids};round_trip(p,&survivor,1);assert(p->positions[a]==250);
    require(lie_cuda_qwen_collective_reset(p,a,&e),&e);require(lie_cuda_qwen_collective_admission_snapshot(p,&policy,&e),&e);assert(!policy.policy.gate.held_bytes && policy.policy.free_slots==5);
    require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);
    /* Several verify-window rows retain absolute positions across two State
     * segments. A later segment starts from its own prompt, not a flattened
     * batch row or generated-output ordinal. DEVICE arithmetic is inert. */
    require(lie_cuda_memory_create(&mem,&m,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    a=admit(p,5,8);b=admit(p,9,8);
    lie_cuda_qwen_collective_window prompts[]={{a,1,5,1,ids},{b,1,9,1,ids}};round_trip(p,prompts,2);
    lie_cuda_qwen_collective_window verify[]={{a,0,3,1,ids},{b,0,2,1,ids}};
    require(lie_cuda_qwen_collective_make_room(p,&e),&e);require(lie_cuda_qwen_collective_begin(p,verify,2,&e),&e);advance(p,LIE_QCOL_READY);
    const uint64_t expected_positions[]={6,7,8,10,11};
    for(uint32_t row=0;row<5;++row) {uint64_t position=0;require(lie_cuda_qwen_collective_logit_position(p,0,row,&position,&e),&e);assert(position==expected_positions[row]);}
    require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);
    assert(p->positions[a]==8 && p->positions[b]==11);
    require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);
    /* A failure in original prefill_begin/reset after growth cannot publish
     * a request or release a possibly submitted state without checked drain. */
    require(lie_cuda_memory_create(&mem,&m,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    refused=99;refused_limit=88;accepted=7;fail_at=calls+2;
    assert(lie_cuda_qwen_collective_admit(p,1,8,&refused,&refused_limit,&accepted,&e)==LIE_BACKEND_FAILED);
    assert(refused==99 && refused_limit==88 && accepted==7 && p->phase==LIE_QCOL_FAILED && !p->next_stream_id);
    fail_at=0;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);assert(!weight_pins && !pipeline_pins);
    /* Actual submitted passes advance the original starvation guard; repeated
     * read-only planning must not consume it. No model arithmetic runs. */
    require(lie_cuda_memory_create(&mem,&m,&e),&e);o.prefill_rows=1;
    require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
    a=admit(p,64,8);b=admit(p,2,8);require(lie_cuda_qwen_collective_prompt_background(p,b,1,&e),&e);
    moes=mm_count=0;
    for(unsigned i=0;i<8;++i) {
        require(lie_cuda_qwen_collective_prompt_select(p,pieces,16,&pieces_n,&e),&e);assert(pieces_n==1 && pieces[0].slot==a && p->passed[b]==i);
        require(lie_cuda_qwen_collective_prompt_select(p,pieces,16,&pieces_n,&e),&e);assert(p->passed[b]==i);
        lie_cuda_qwen_collective_window w={a,1,1,0,ids};round_trip(p,&w,1);
    }
    require(lie_cuda_qwen_collective_prompt_select(p,pieces,16,&pieces_n,&e),&e);assert(pieces_n==1 && pieces[0].slot==b && p->passed[b]==8);
    require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);o.prefill_rows=512;
    /* Mixed I/O preserves original decode gather -> prompt read-ahead ->
     * prompt gather. Failure after decode submission retains checked close. */
    for(unsigned failure=0;failure<2;++failure) {
        require(lie_cuda_memory_create(&mem,&m,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        a=admit(p,1,8);lie_cuda_qwen_collective_window warm={a,1,1,1,ids};round_trip(p,&warm,1);b=admit(p,512,8);
        lie_cuda_qwen_collective_window windows[]={{a,0,1,1,ids},{b,1,256,0,ids}},future={b,1,256,1,ids+256};
        unsigned before=read_order;fail_prefetch=failure;
        lie_status status=lie_cuda_qwen_collective_begin_prefetched(p,windows,2,&future,1,&e);
        if(failure && !(status==LIE_OK && p->phase==LIE_QCOL_PROMPT_CANCEL && gather_order==before+1))
            fprintf(stderr,"mixed prompt prefetch failure status=%u phase=%u read=%u gather=%u prefetch=%u error=%s\n",(unsigned)status,(unsigned)p->phase,read_order,gather_order,prefetch_order,e.message);
        assert(prefetch_order==before+2);
        if(failure) {
            assert(status==LIE_OK && p->phase==LIE_QCOL_PROMPT_CANCEL && gather_order==before+1 && (p->failed_prompt_mask&(1u<<b)));
            wait_gpu=1;advance(p,LIE_QCOL_READY);require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);
            assert(p->positions[a]==2 && p->positions[b]==0);
        }
        else {require(status,&e);assert(gather_order==before+3);advance(p,LIE_QCOL_READY);require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);}
        fail_prefetch=0;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);assert(!weight_pins && !pipeline_pins && !reads[0].active && !reads[1].active);
    }
    for(unsigned boundary=0;boundary<4;++boundary) {
        require(lie_cuda_memory_create(&mem,&m,&e),&e);require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        a=admit(p,1,8);lie_cuda_qwen_collective_window warm={a,1,1,1,ids};round_trip(p,&warm,1);b=admit(p,512,8);
        lie_cuda_qwen_collective_window windows[]={{a,0,1,1,ids},{b,1,512,1,ids}};
        require(lie_cuda_qwen_collective_make_room(p,&e),&e);
        require(lie_cuda_qwen_collective_begin(p,windows,2,&e),&e);
        if(boundary==0) {require(lie_cuda_qwen_collective_cancel(p,&e),&e);wait_io=1;assert(lie_cuda_qwen_collective_close(&p,&e)==LIE_INVALID && p);}
        else if(boundary==1) {fail_model=1;while(p->phase!=LIE_QCOL_FAILED) {lie_status r=lie_cuda_qwen_collective_step(p,&e);assert(r==LIE_OK || r==LIE_BACKEND_FAILED);}fail_model=0;}
        else {advance(p,LIE_QCOL_READY);if(boundary==2)require(lie_cuda_qwen_collective_cancel(p,&e),&e);
            else {fail_fill=1;assert(lie_cuda_qwen_collective_accept(p,&e)==LIE_BACKEND_FAILED);fail_fill=0;}}
        assert(p->positions[a]==1 && p->positions[b]==(boundary>=2?512u:0u));require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);
        assert(!weight_pins && !pipeline_pins && !reads[0].active && !reads[1].active);
    }
    assert(embeds && attentions);
    lie_qwen_ngram_destroy(&ngram);puts("Collective: request admission, original gate, prompt, mixed MoE, pending replay and retirement passed (HOST metadata only)");return 0;
}
