/* SPDX-License-Identifier: MIT */
/* Actual collective/shared sampler binding, inert numerical endpoints and
 * explicit synthetic packet readbacks. Never a CPU neural model forward. */
#include "cuda_pointwise_internal.h"
#include "cuda_reduce_internal.h"
#include "cuda_sort_internal.h"
#include "cuda_gather_internal.h"
#include "cuda_cat_internal.h"
static int main_sample_read(void *dst,const void *src,size_t n) {
    lie_cuda_sampling_streams *p=main_sampling;uintptr_t at=(uintptr_t)dst,base=(uintptr_t)p->host.data;
    if(at<base || at-base>p->host.bytes || n>p->host.bytes-(at-base))return 0;
    assert(inside(src,n));++queued;
    if(dst==lie_ss_host(p,LIE_SS_HSTATUS,4).data){assert(n==4);*(uint32_t *)dst=0;return 1;}
    if(dst==lie_ss_host(p,LIE_SS_HPACKET,n).data) {
        uint32_t stream=p->groups.nucleus[p->status.nucleus_index],rows=p->groups.starts[stream+1]-p->groups.starts[stream];
        uint32_t columns=(uint32_t)(n/((uint64_t)rows*8)),count=(columns-2)/3,width=p->options.vocabulary;
        uint64_t *words=dst;
        for(uint32_t row=0;row<rows;++row) {
            for(uint32_t col=0;col<count;++col) {
                uint64_t at_word=(uint64_t)row*columns+col;double value=col<width?-(double)col/1024.0:-INFINITY;
                int64_t id=col<width?(int64_t)col:-1,mass=col<width?1:0;
                memcpy(words+at_word,&value,8);memcpy(words+at_word+count,&id,8);memcpy(words+at_word+(uint64_t)count*2,&mass,8);
            }
            int64_t total=width;memcpy(words+(uint64_t)row*columns+(uint64_t)count*3,&total,8);memcpy(words+(uint64_t)row*columns+(uint64_t)count*3+1,&total,8);
        }
        return 1;
    }
    const lie_sampling_group *g=p->groups.group+p->status.group_index;uint32_t columns=g->candidates?g->candidates:1;
    if(dst==lie_ss_host(p,LIE_SS_HIDS,n).data) {
        assert(n==(uint64_t)g->rows*columns*8);
        for(uint32_t row=0;row<g->rows;++row)for(uint32_t col=0;col<columns;++col)((int64_t *)dst)[(uint64_t)row*columns+col]=(int64_t)p->options.vocabulary-1-col;
    } else {
        assert(dst==lie_ss_host(p,LIE_SS_HVALUES,n).data && n==(uint64_t)g->rows*columns*4);
        for(uint32_t row=0;row<g->rows;++row)for(uint32_t col=0;col<columns;++col)((float *)dst)[(uint64_t)row*columns+col]=2.0f-(float)(col/3)*.125f;
    }
    return 1;
}
lie_status lie_cuda_topk_f64_enqueue(const lie_cuda_topk_args *a,lie_error *e) {lie_cuda_topk_sizes z;require(lie_cuda_topk_f64_validate(a,&z,e),e);assert(a->stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_cuda_pointwise_launch(const lie_cuda_pointwise_args *a,const lie_cuda_pointwise_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_cuda_reduce_launch(const lie_cuda_reduce_args *a,const lie_cuda_reduce_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,const lie_cuda_sort_step *s,lie_error *e) {(void)z;(void)s;(void)e;assert(a->stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_cuda_cat_launch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b,lie_error *e) {(void)z;(void)b;(void)e;assert(a->stream==compute_stream);++queued;return LIE_OK;}
lie_status lie_cuda_sort_prepare(uint32_t rows,uint32_t cols,uint32_t scalar,uint32_t descending,uint32_t mode,void *stream,lie_cuda_sort_sdk_plan *out,lie_error *e) {(void)e;assert(stream==compute_stream);++packet_queries;
    *out=(lie_cuda_sort_sdk_plan){1,sizeof(*out),300400,rows,cols,scalar,descending,mode,!mode && cols>1 && cols<=128?64:0,mode?4096:0,mode && rows>1 && rows<128 && cols<1000000?4096:0};return LIE_OK;}
lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *p,lie_error *e) {(void)e;assert(p->cub_version==300400);return LIE_OK;}
static void main_sampling_controls(void) {
    for(uint32_t kind=0;kind<3;++kind) {
        lie_error e={0};lie_cuda_memory *m=memory();
        lie_cuda_qwen_collective_options o={LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(o),5,6,512,16391,8,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        lie_cuda_qwen_collective *p=NULL;require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        lie_draft_sampling policies[5];for(uint32_t i=0;i<5;++i)policies[i]=(lie_draft_sampling){{13,.7,.8,20},.01,1};
        if(kind==1){policies[4]=(lie_draft_sampling){{3,.7,.95,0},0,1};policies[3]=(lie_draft_sampling){{5,0,1,0},0,1};}
        if(kind==2)policies[2].options.top_k=UINT32_MAX;
        require(lie_cuda_qwen_collective_sample_prepare(p,policies,5,&e),&e);main_sampling=p->sampler;
        lie_cuda_sampling_streams_sizes resources;require(lie_cuda_qwen_collective_sample_resources(p,&resources,&e),&e);assert(resources.device_bytes && resources.pinned_bytes && resources.metadata_bytes);
        uint32_t a=admit(p,3,8),b=admit(p,2,8),c=admit(p,1,8);int32_t ai[]={10,11,12},bi[]={20,21},ci[]={30};
        lie_cuda_qwen_collective_window prompt[]={{a,1,3,1,ai},{b,1,2,1,bi},{c,1,1,1,ci}};
        require(lie_cuda_qwen_collective_begin(p,prompt,3,&e),&e);advance(p,LIE_QCOL_READY);
        require(lie_cuda_qwen_collective_sample_begin(p,&e),&e);assert(p->phase==LIE_QCOL_SAMPLED);
        assert(lie_cuda_qwen_collective_sample_join_begin(p,&e)==LIE_INVALID);
        require(lie_cuda_qwen_collective_accept(p,&e),&e);advance(p,LIE_QCOL_IDLE);
        unsigned query_before=packet_queries,allocations=main_heap_calls,arms=completion_arms,drains_before=syncs;
        require(lie_cuda_qwen_collective_sample_join_begin(p,&e),&e);advance(p,LIE_QCOL_IDLE);
        assert(packet_queries==query_before && main_heap_calls==allocations && syncs==drains_before && completion_arms>arms);
        const lie_cuda_qwen_collective_sample *samples;uint32_t count;
        require(lie_cuda_qwen_collective_sample_get(p,&samples,&count,&e),&e);assert(count==3);
        int32_t next[3];for(uint32_t i=0;i<3;++i){assert(samples[i].slot==prompt[i].slot && samples[i].role==1 && samples[i].position==prompt[i].rows);next[i]=samples[i].token;}
        int32_t ad[]={next[0],31,32},bd[]={next[1],41},cd[]={next[2]};
        lie_cuda_qwen_collective_window decode[]={{a,0,3,1,ad},{b,0,2,1,bd},{c,0,1,1,cd}};
        require(lie_cuda_qwen_collective_begin(p,decode,3,&e),&e);advance(p,LIE_QCOL_READY);
        query_before=packet_queries;allocations=main_heap_calls;drains_before=syncs;wait_gpu=1;
        require(lie_cuda_qwen_collective_sample_begin(p,&e),&e);assert(p->phase==LIE_QCOL_SAMPLING);
        const lie_cuda_qwen_collective_sample *unchanged=(void *)(uintptr_t)1;uint32_t untouched=99;
        assert(lie_cuda_qwen_collective_sample_get(p,&unchanged,&untouched,&e)==LIE_INVALID && untouched==99 && unchanged==(void *)(uintptr_t)1);
        advance(p,LIE_QCOL_SAMPLED);assert(packet_queries==query_before && main_heap_calls==allocations && syncs==drains_before);
        require(lie_cuda_qwen_collective_sample_get(p,&samples,&count,&e),&e);assert(count==6);
        const uint32_t expected_slots[]={a,a,a,b,b,c};const uint64_t expected_positions[]={4,5,6,3,4,2};
        for(uint32_t i=0;i<6;++i)assert(samples[i].slot==expected_slots[i] && !samples[i].role && samples[i].position==expected_positions[i] && samples[i].token>=0);
        lie_cuda_qwen_collective_verification verify[]={{a,3,5,0,NULL,NULL},{b,2,5,0,NULL,NULL},{c,1,5,0,NULL,NULL}};
        require(lie_cuda_qwen_collective_verify_sampled(p,verify,3,&e),&e);
        /* Queued GDN acceptance can publish HOST State and return IDLE
         * immediately; the older synchronous completion remains valid. */
        assert((p->phase==LIE_QCOL_IDLE || p->phase==LIE_QCOL_COMMIT) && p->decode_published && p->positions[a]==3+(uint32_t)p->kept[a]);
        advance(p,LIE_QCOL_IDLE);const lie_cuda_qwen_collective_verified *verified;require(lie_cuda_qwen_collective_verified_get(p,&verified,&count,&e),&e);assert(count==3);
        for(uint32_t i=0;i<3;++i)assert(verified[i].kept>=1 && verified[i].kept<=decode[i].rows);
        require(lie_cuda_qwen_collective_sample_get(p,&samples,&count,&e),&e);assert(count==6);
        require(lie_cuda_qwen_collective_prompt_timed(p,UINT64_C(1000000),&e),&e);
        require(lie_cuda_qwen_collective_sample_join_begin(p,&e),&e);assert(p->phase==LIE_QCOL_IDLE);
        require(lie_cuda_qwen_collective_sample_get(p,&samples,&count,&e),&e);assert(count==6);
        main_sampling=NULL;require(lie_cuda_qwen_collective_close(&p,&e),&e);clean(&m);
    }
    puts("Original collective sampling: startup admission, three serial prompt joins, grouped/nucleus/full decode, exact absolute positions and producer-owned partial verification PASS (HOST ONLY; NO GPU MATH)");
}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *s,lie_error *e) {return lie_cuda_sort_launch(a,z,s,e);}
