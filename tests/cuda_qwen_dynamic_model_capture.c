/* SPDX-License-Identifier: MIT */
/* Current reserved-cache observer derived from tests/cuda_qwen_multi_model_capture.c
 * source SHA256 43e05f2d7bcacc3baa3098806211ed7e196c3623e07edb044372c56a6e493965.
 * Frozen predecessor diagnostics remain unchanged. */
/* Dynamic storage observer derived from frozen path diagnostics.
 * Actual selected model, unchanged numerical calls. Diagnostic waits and
 * actual driver launch traces are excluded from performance measurements. */
#define __wrap_lie_cuda_qsa_rows_guarded_enqueue lie_previous_prompt_rows_observer
#define __wrap_lie_cuda_qsa_select_guarded_enqueue lie_previous_select_observer
#include "cuda_qwen_path_qsa_capture.c"
#undef __wrap_lie_cuda_qsa_rows_guarded_enqueue
#undef __wrap_lie_cuda_qsa_select_guarded_enqueue
#include "lie/cuda_attn_multi.h"
#include "cuda_attn_multi_diag.h"

int lie_test_qwen_multi_trace_begin(void *);
int lie_test_qwen_multi_trace_end(void *,lie_test_multi_trace *,char *);
static unsigned multi_model_calls,multi_preps,multi_pools,multi_attention;
static const lie_cuda_attn_multi_args *active_multi;
static const lie_cuda_attn_multi_storage *active_storage;
static FILE *multi_trace_file;
static void multi_field(unsigned ordinal,const char *field,lie_cuda_span span,size_t bytes,void *stream) {
    unsigned round=ordinal/12u,layer=3u+4u*(ordinal%12u);check(bytes<=span.bytes);
    if(round!=0 && round!=254)return;
    char name[128];int n=snprintf(name,sizeof(name),"multi-%03u-layer-%02u-%s",round,layer,field);
    check(n>0 && (size_t)n<sizeof(name));snapshot(name,span.data,bytes,stream);
}
static void trace_model(unsigned ordinal,const lie_test_multi_trace *t) {
    check(t->count<=64);
    if(!multi_trace_file) {
        const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");char path[1024];
        int n=snprintf(path,sizeof(path),"%s/multi-dispatch.json",root);check(n>0 && (size_t)n<sizeof(path));
        multi_trace_file=fopen(path,"wx");check(multi_trace_file && fputc('[',multi_trace_file)!=EOF);
    }
    check(fprintf(multi_trace_file,"%s{\"round\":%u,\"layer\":%u,\"nodes\":[",ordinal?",":"",ordinal/12u,3u+4u*(ordinal%12u))>0);
    for(unsigned i=0;i<t->count;++i) {
        const lie_test_multi_node *n=&t->nodes[i];check(!strpbrk(n->name,"\"\\\n"));
        check(fprintf(multi_trace_file,"%s{\"kind\":%u,\"name\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_shared_bytes\":%u}",
            i?",":"",n->kind,n->name,n->grid_x,n->grid_y,n->grid_z,n->block_x,n->block_y,n->block_z,n->dynamic_shared_bytes)>0);
    }
    check(fputs("]}",multi_trace_file)!=EOF);
}
lie_status __wrap_lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span guard,lie_error *e) {
    if(a->rows>1)return lie_previous_prompt_rows_observer(a,guard,e);
    check(active_multi && a->capacity==262151 && a->context==131073u+multi_model_calls/12u);
    return __real_lie_cuda_qsa_rows_guarded_enqueue(a,guard,e);
}
lie_status __wrap_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span global,lie_cuda_span rows,lie_error *e) {
    if(a->rows>1)return lie_previous_select_observer(a,global,rows,e);
    check(active_multi && qsa_decode_calls==multi_model_calls && a->capacity==262151 && a->context==131073u+multi_model_calls/12u);
    lie_status r=__real_lie_cuda_qsa_select_guarded_enqueue(a,global,rows,e);if(r==LIE_OK)++qsa_decode_calls;return r;
}
lie_status __real_lie_cuda_attn_prep_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_attn_prep_multi_storage_enqueue(const lie_cuda_attn_multi_storage *storage,lie_cuda_span guard,lie_error *e) {
    const lie_cuda_attn_multi_args *a=storage->args;

    check(a==active_multi && storage==active_storage && multi_preps==multi_model_calls && multi_pools==multi_model_calls);
    lie_status r=__real_lie_cuda_attn_prep_multi_storage_enqueue(storage,guard,e);if(r==LIE_OK)++multi_preps;return r;
}
lie_status __real_lie_cuda_qsa_pool_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_error *);
lie_status __wrap_lie_cuda_qsa_pool_multi_storage_enqueue(const lie_cuda_attn_multi_storage *storage,lie_error *e) {
    const lie_cuda_attn_multi_args *a=storage->args;

    check(a==active_multi && storage==active_storage && multi_preps==multi_model_calls+1 && multi_pools==multi_model_calls);
    lie_status r=__real_lie_cuda_qsa_pool_multi_storage_enqueue(storage,e);if(r==LIE_OK)++multi_pools;return r;
}
lie_status __real_lie_cuda_attention_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_error *);
lie_status __wrap_lie_cuda_attention_multi_storage_enqueue(const lie_cuda_attn_multi_storage *storage,lie_error *e) {
    const lie_cuda_attn_multi_args *a=storage->args;

    check(a==active_multi && storage==active_storage && multi_pools==multi_model_calls+1 && qsa_decode_calls==multi_model_calls+1 && multi_attention==multi_model_calls);
    lie_status r=__real_lie_cuda_attention_multi_storage_enqueue(storage,e);
    if(r==LIE_OK) { ++multi_attention;++decode_attention_calls; }return r;
}
lie_status __real_lie_cuda_attn_multi_storage_guard_enqueue(const lie_cuda_attn_multi_storage *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_attn_multi_storage_guard_enqueue(const lie_cuda_attn_multi_storage *storage,lie_cuda_span guard,lie_error *e) {
    const lie_cuda_attn_multi_args *a=storage->args;

    unsigned ordinal=multi_model_calls,round=ordinal/12u;
    check(!active_multi && ordinal<3060 && a->layer==ordinal%12u && a->tables.streams==1 && a->tables.layers==12 &&
          a->prep.rows==1 && a->prep.capacity==262151 && a->prep.bits==8 && a->device_ints.bytes==16 && a->device_pointers.bytes==576);
    const lie_row_tables_segment *s=a->tables.segments.data;
    check(s->first==131072u+round && s->rows==1 && s->pointers.bytes==72*sizeof(lie_row_pointer_loan));
    int32_t ints[4],position=0;uint64_t pointers[72];
    check(cudaMemcpyAsync(ints,a->device_ints.data,sizeof(ints),cudaMemcpyDeviceToHost,a->prep.stream)==cudaSuccess);
    check(cudaMemcpyAsync(pointers,a->device_pointers.data,sizeof(pointers),cudaMemcpyDeviceToHost,a->prep.stream)==cudaSuccess);
    check(cudaMemcpyAsync(&position,a->prep.position.data,sizeof(position),cudaMemcpyDeviceToHost,a->prep.stream)==cudaSuccess);
    check(cudaStreamSynchronize(a->prep.stream)==cudaSuccess);
    check(ints[0]==(int32_t)s->first && !ints[1] && ints[2]==ints[0] && ints[3]==1 && position==ints[0]);
    const lie_row_pointer_loan *loans=s->pointers.data;
    for(unsigned i=0;i<72;++i)check(pointers[i]==loans[i].address && pointers[i]);
    if((round==0 || round==254) && !a->layer) {
        char name[128];int n=snprintf(name,sizeof(name),"multi-%03u-row-tables",round);check(n>0 && (size_t)n<sizeof(name));
        snapshot(name,a->device_ints.data,sizeof(ints),a->prep.stream);
    }
    uint32_t capacity=0;check(storage->capacities.bytes==4 && *(const uint32_t *)storage->capacities.data==139264 && storage->device_capacities.bytes==4);
    check(cudaMemcpyAsync(&capacity,storage->device_capacities.data,4,cudaMemcpyDeviceToHost,a->prep.stream)==cudaSuccess);
    check(cudaStreamSynchronize(a->prep.stream)==cudaSuccess && capacity==139264);
    int trace=round==0 || round==254;active_multi=a;active_storage=storage;
    if(trace)check(lie_test_qwen_multi_trace_begin(a->prep.stream)==0);
    lie_status r=__real_lie_cuda_attn_multi_storage_guard_enqueue(storage,guard,e);
    if(trace) {
        lie_test_multi_trace t;char error[256]={0};int code=lie_test_qwen_multi_trace_end(a->prep.stream,&t,error);
        if(code)fprintf(stderr,"Actual model launch witness: %s\n",error);
        check(!code);trace_model(ordinal,&t);
    }
    active_multi=NULL;active_storage=NULL;if(r!=LIE_OK)return r;
    check(multi_preps==ordinal+1 && multi_pools==ordinal+1 && multi_attention==ordinal+1 && qsa_decode_calls==ordinal+1);
    multi_field(ordinal,"q",a->prep.q,6144u*2u,a->prep.stream);
    multi_field(ordinal,"iq",a->prep.iq,512u*2u,a->prep.stream);
    multi_field(ordinal,"out",a->attention.out,6144u*2u,a->prep.stream);
    multi_field(ordinal,"po",a->attention.partial_o,5u*6144u*4u,a->prep.stream);
    multi_field(ordinal,"pm",a->attention.partial_m,5u*24u*4u,a->prep.stream);
    multi_field(ordinal,"pl",a->attention.partial_l,5u*24u*4u,a->prep.stream);
    if(trace) {
        const char *fields[]={"scores","ids","count","sparse"};
        lie_cuda_span spans[]={a->selection.scores,a->selection.ids,a->selection.counts,a->selection.sparse};
        unsigned end=s->first+1;size_t bytes[]={(end/4u)*4u,(2048u+end%4u)*4u,4,4};
        for(unsigned i=0;i<4;++i) {
            char name[128];int n=snprintf(name,sizeof(name),"qsa-%03u-layer-%02u-%s",round,3u+4u*a->layer,fields[i]);
            check(n>0 && (size_t)n<sizeof(name) && bytes[i]<=spans[i].bytes);snapshot(name,spans[i].data,bytes[i],a->prep.stream);
        }
    }
    ++multi_model_calls;return r;
}
__attribute__((destructor)) static void finish_multi_model(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(multi_model_calls==3060 && multi_preps==3060 && multi_pools==3060 && multi_attention==3060 && !active_multi);
    check(multi_trace_file && fputs("]\n",multi_trace_file)!=EOF && !fclose(multi_trace_file));multi_trace_file=NULL;
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");char path[1024];int n=snprintf(path,sizeof(path),"%s/multi-coverage.json",root);
    check(n>0 && (size_t)n<sizeof(path));FILE *f=fopen(path,"wx");check(f!=NULL);
    check(fprintf(f,"{\"decode_calls\":3060,\"sealed_device_tables_checked\":3060,\"captured_rounds\":[0,254],\"captured_layers\":12,\"numerical_fields\":144,\"row_table_fields\":2,\"actual_launch_traces\":24,\"executions_per_trace\":1,\"cuda_graph_replay\":false,\"stream_reassigned\":false,\"timings_usable\":false}\n")>0);
    check(!fclose(f));
}
