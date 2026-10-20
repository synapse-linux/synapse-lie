/* SPDX-License-Identifier: MIT */
/* Conditional-history/FP64 verification flow derived from official Gufo
 * a38917ab GreedyMtpPredictions (MIT). Resource/state ownership is LIE C17. */
#include "lie/gpu_penalty_batch.h"
#include <stdio.h>
#include <string.h>
#define PACKET_MAX_BYTES ((size_t)64 * 1024 * 1024)
static lie_status fail(lie_error *e, lie_status s, const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return s;
}
static bool overlaps(const void *a, size_t na, const void *b, size_t nb) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return na&&nb&&(x>UINTPTR_MAX-na||y>UINTPTR_MAX-nb||
                    (x<y+nb&&y<x+na));
}
static lie_status reserve(lie_gpu_resources *root,lie_gpu_penalty_workspace *w,
    size_t count,lie_error *e) {
    if(count<=w->capacity)return LIE_OK;
    size_t capacity=count;
    if(w->capacity<=PACKET_MAX_BYTES/sizeof(lie_sampling_penalty)/2 &&
       capacity<w->capacity*2)capacity=w->capacity*2;
    size_t bytes=capacity*sizeof(lie_sampling_penalty);
    void *host=NULL,*device=NULL;
    const lie_gpu_resource_request d={LIE_GPU_DEVICE,bytes,0,301,false};
    const lie_gpu_resource_request h={LIE_GPU_PINNED,bytes,0,302,false};
    lie_status s=lie_gpu_resources_take(root,&d,&device,e);
    if(s!=LIE_OK)return s;
    s=lie_gpu_resources_take(root,&h,&host,e);
    if(s!=LIE_OK)return s; /* Device registration stays in root for close. */
    if(w->host||w->device) {
        s=lie_gpu_resources_synchronize(root,e);if(s!=LIE_OK)return s;
        s=lie_gpu_resources_release(root,w->host,false,e);if(s!=LIE_OK)return s;
        w->host=NULL;
        s=lie_gpu_resources_release(root,w->device,false,e);if(s!=LIE_OK)return s;
        w->device=NULL;
    }
    w->root=root;w->host=host;w->device=device;w->capacity=capacity;
    return LIE_OK;
}
lie_status lie_gpu_penalty_batch_run(lie_gpu_resources *root,
    lie_gpu_penalty_workspace *w,uint32_t rows,uint32_t vocabulary,
    size_t initial_unique,const uint32_t *drafts,
    const lie_gpu_penalty_batch_operations *ops,void *context,lie_error *e) {
    if(!root||!w||!ops||!ops->history||!ops->advance||!ops->submit||!drafts||
       !rows||rows>7||!vocabulary||w->busy||(w->root&&w->root!=root))
        return fail(e,LIE_INVALID,"Invalid GPU penalty batch owner/shape");
    lie_gpu_resource_info info;
    lie_status s=lie_gpu_resources_inspect(root,&info,e);if(s!=LIE_OK)return s;
    if(info.failed||info.closing)
        return fail(e,LIE_BACKEND_FAILED,"GPU penalty resource root is not active");
    if(initial_unique>SIZE_MAX-(rows-1) ||
       initial_unique+rows-1>UINT32_MAX/rows ||
       initial_unique+rows-1>PACKET_MAX_BYTES/sizeof(lie_sampling_penalty)/rows)
        return fail(e,LIE_RESOURCE_LIMIT,"GPU penalty packet exceeds bounded capacity");
    for(uint32_t i=0;i<rows;++i)if(drafts[i]>=vocabulary)
        return fail(e,LIE_INVALID,"GPU penalty draft ID exceeds vocabulary");
    const size_t capacity=(initial_unique+rows-1)*rows;
    if(overlaps(drafts,rows*sizeof(*drafts),w,sizeof(*w)) ||
       overlaps(drafts,rows*sizeof(*drafts),w->host,w->capacity*sizeof(*w->host)))
        return fail(e,LIE_INVALID,"GPU penalty drafts overlap owner");
    s=reserve(root,w,capacity,e);if(s!=LIE_OK)return s;
    w->root=root;w->busy=true;w->submit_status=LIE_OK;w->drain_status=LIE_OK;
    lie_gpu_greedy_penalty_rows batch={.penalties=w->device};
    size_t used=0;
    for(uint32_t row=0;row<rows;++row) {
        const lie_sampling_penalty *history=NULL;size_t count=0;
        s=ops->history(context,&history,&count,e);
        if(s!=LIE_OK)break;
        if((count&&!history)||count>capacity-used||
           count>SIZE_MAX/sizeof(*history)||
           overlaps(history,count*sizeof(*history),w->host,w->capacity*sizeof(*w->host))) {
            s=fail(e,LIE_INVALID,"Invalid GPU conditional penalty span");break;
        }
        for(size_t i=0;i<count;++i)if(history[i].token>=vocabulary ||
            (i&&history[i-1].token>=history[i].token)) {
            s=fail(e,LIE_INVALID,"GPU penalty history is not sorted/unique");break;
        }
        if(s!=LIE_OK)break;
        if(count)memcpy(w->host+used,history,count*sizeof(*history));
        used+=count;batch.offsets[row+1]=(uint32_t)used;
        if(row+1<rows){s=ops->advance(context,drafts[row],e);if(s!=LIE_OK)break;}
    }
    if(s!=LIE_OK){w->busy=false;return s;}
    w->submit_status=ops->submit(context,w->host,used,batch,rows,e);
    lie_error prior={{0}},drain={{0}};if(e)prior=*e;
    w->drain_status=lie_gpu_resources_synchronize(root,&drain);
    if(w->drain_status!=LIE_OK) {
        if(e)snprintf(e->message,sizeof(e->message),
            "GPU penalty submit=%d %.96s; drain=%d %.96s",
            (int)w->submit_status,prior.message,(int)w->drain_status,drain.message);
        return w->drain_status; /* Upload stays borrowed until checked close. */
    }
    w->busy=false;
    return w->submit_status;
}
