/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_input.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_qwen_vision_input {
    lie_gpu_resources *memory;
    lie_qwen_vision_input_operations ops;
    lie_host_allocator allocator;
    pthread_t creator;
    void *stream;
    lie_qwen_device_rope *descriptor;
    int32_t *positions,*staging;
    lie_qwen_image_grid *grids;
    size_t grid_count;
    lie_qwen_device_rope host;
    lie_qwen_vision_input_info info;
    bool busy;
};
static lie_status fail(lie_error *e,lie_status rc,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return rc;
}
lie_status lie_qwen_vision_input_reuse(bool previous_prompt,bool next_prompt,
    size_t next_images,const uint8_t *previous_identity,size_t previous_bytes,
    const uint8_t *next_identity,size_t next_bytes,
    const void *previous_encoder,const void *next_encoder,bool *reuse,lie_error *e) {
    if(!reuse||(previous_bytes&&!previous_identity)||(next_bytes&&!next_identity))
        return fail(e,LIE_INVALID,"Invalid vision input identity");
    if(next_prompt&&next_images&&!next_encoder)
        return fail(e,LIE_INVALID,"image input has no vision encoder");
    *reuse=previous_prompt&&next_prompt&&next_bytes!=0&&
        previous_encoder==next_encoder&&previous_bytes==next_bytes&&
        memcmp(previous_identity,next_identity,next_bytes)==0;
    return LIE_OK;
}
lie_status lie_qwen_vision_input_slices(const lie_qwen_image_grid *grids,size_t n,
    uint32_t position,uint32_t count,lie_qwen_vision_inject_slice *out,size_t capacity,
    size_t *written,lie_error *e) {
    if(!written||(n&&!grids)||(capacity&&!out)||n>LIE_QWEN_VISION_MAX_GRIDS||
       (uint64_t)position+count>UINT32_MAX)
        return fail(e,LIE_INVALID,"Invalid vision injection request");
    size_t used=0;
    const uint32_t request_end=position+count;
    for(size_t i=0;i<n;++i) {
        const lie_qwen_image_grid grid=grids[i];
        const uint64_t image_rows=(uint64_t)grid.height*grid.width;
        const uint64_t image_end=(uint64_t)grid.offset+image_rows;
        if(!grid.height||!grid.width||image_end>INT32_MAX)
            return fail(e,LIE_INVALID,"Invalid vision injection layout");
        const uint32_t begin=position>grid.offset?position:grid.offset;
        const uint32_t end=request_end<image_end?request_end:(uint32_t)image_end;
        if(begin>=end)continue;
        if(used>=capacity)return fail(e,LIE_BUFFER_SMALL,"Vision injection slice capacity exceeded");
        out[used++]=(lie_qwen_vision_inject_slice){
            .image_index=i,.hidden_row=begin-position,.embedding_row=begin-grid.offset,
            .rows=end-begin,.image_rows=(uint32_t)image_rows};
    }
    *written=used;
    return LIE_OK;
}
static void *allocate(const lie_host_allocator *a,size_t n) {
    return a->allocate?a->allocate(a->context,n):malloc(n);
}
static void drop(const lie_host_allocator *a,void *p) {
    if(!p)return;
    if(a->release)a->release(a->context,p);else free(p);
}
static lie_status enter(lie_qwen_vision_input *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing vision input owner");
    if(!pthread_equal(r->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Vision input belongs to another owner");
    if(r->busy)return fail(e,LIE_BACKEND_FAILED,"Vision input callback reentry");
    r->busy=true;return LIE_OK;
}
static lie_status active(lie_qwen_vision_input *r,lie_error *e) {
    return r->info.failed||r->info.closing?fail(e,LIE_BACKEND_FAILED,"Vision input owner cannot accept work"):LIE_OK;
}
lie_status lie_qwen_vision_input_open(lie_gpu_resources **memory,void *stream,
    const lie_qwen_vision_input_operations *ops,const lie_qwen_vision_input_options *options,
    lie_qwen_vision_input **out,lie_error *e) {
    if(!memory||!*memory||!out||*out||!ops||!ops->copy||!ops->drain||!options||
       options->abi_version!=LIE_QWEN_VISION_INPUT_ABI||options->struct_bytes!=sizeof(*options)||
       !!options->allocator.allocate!=!!options->allocator.release)
        return fail(e,LIE_INVALID,"Invalid vision input ownership/options");
    lie_gpu_resource_info info;
    lie_status rc=lie_gpu_resources_inspect(*memory,&info,e);if(rc)return rc;
    if(info.failed||info.closing||info.stream!=stream)
        return fail(e,LIE_INVALID,"Vision input resource binding differs");
    lie_qwen_vision_input *r=allocate(&options->allocator,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Vision input metadata allocation failed");
    memset(r,0,sizeof(*r));r->memory=*memory;r->ops=*ops;r->allocator=options->allocator;
    r->creator=pthread_self();r->stream=stream;r->host=lie_qwen_device_rope_default();
    *memory=NULL;*out=r;return LIE_OK;
}
lie_status lie_qwen_vision_input_bind(lie_qwen_vision_input *r,void *stream,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;rc=active(r,e);
    if(!rc&&r->stream!=stream)rc=fail(e,LIE_INVALID,"Vision input queue binding differs");
    r->busy=false;return rc;
}
static lie_status device(lie_qwen_vision_input *r,size_t bytes,uint32_t order,void **out,lie_error *e) {
    const lie_gpu_resource_request q={.kind=LIE_GPU_DEVICE,.bytes=bytes,.release_order=order};
    lie_status rc=lie_gpu_resources_take(r->memory,&q,out,e);
    if(rc)r->info.failed=true;
    return rc;
}
static lie_status descriptor(lie_qwen_vision_input *r,lie_error *e) {
    if(r->descriptor)return LIE_OK;
    void *p=NULL;lie_status rc=device(r,sizeof(*r->descriptor),0,&p,e);
    if(!rc)r->descriptor=p;
    return rc;
}
static lie_status copy(lie_qwen_vision_input *r,void *dst,const void *src,size_t n,lie_error *e) {
    r->info.pending=true;
    lie_status rc=r->ops.copy(r->ops.context,dst,src,n,e);
    if(rc)r->info.failed=true;
    return rc;
}
static lie_status drain(lie_qwen_vision_input *r,lie_error *e) {
    lie_status rc=r->ops.drain(r->ops.context,e);
    if(rc)r->info.failed=true;
    else r->info.pending=false;
    return rc;
}
static void drop_staging(lie_qwen_vision_input *r) {
    drop(&r->allocator,r->staging);r->staging=NULL;r->info.staging_bytes=0;
}
lie_status lie_qwen_vision_input_scale(lie_qwen_vision_input *r,const float *frequencies,
    uint32_t rotary_dim,float attention,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;rc=active(r,e);if(rc)goto done;
    if(!frequencies||!rotary_dim||(rotary_dim&1)||!(attention>0)) {
        rc=fail(e,LIE_INVALID,"invalid LIE RoPE descriptor");goto done;
    }
    r->host.lie_frequencies=frequencies;r->host.lie_attention=attention;r->host.lie_rotary_dim=rotary_dim;
    rc=descriptor(r,e);if(rc)goto done;
    rc=copy(r,r->descriptor,&r->host,sizeof(r->host),e);if(rc)goto done;
    rc=drain(r,e);
done:
    r->busy=false;return rc;
}
lie_status lie_qwen_vision_input_restore(lie_qwen_vision_input *r,
    const lie_qwen_image_grid *grids,size_t n,lie_error *e) {
    lie_qwen_image_grid *next_grids=NULL;
    lie_status rc=enter(r,e);if(rc)return rc;rc=active(r,e);if(rc)goto done;
    rc=lie_qwen_vision_layout_validate(grids,n,INT32_MAX,e);if(rc)goto done;
    if(n==r->grid_count&&(!n||memcmp(grids,r->grids,n*sizeof(*grids))==0)&&
       (r->descriptor||!n))goto done;
    if(n>SIZE_MAX/sizeof(*grids)){rc=fail(e,LIE_RESOURCE_LIMIT,"Vision grid byte count overflow");goto done;}
    if(n){
        next_grids=allocate(&r->allocator,n*sizeof(*next_grids));
        if(!next_grids){rc=fail(e,LIE_RESOURCE_LIMIT,"Vision grid allocation failed");goto done;}
        memcpy(next_grids,grids,n*sizeof(*next_grids));
    }
    uint32_t length=0;int32_t delta=0;
    rc=lie_qwen_vision_layout_prefix(grids,n,&length,e);if(rc)goto done;
    rc=lie_qwen_vision_layout_delta(grids,n,&delta,e);if(rc)goto done;
    const size_t bytes=(size_t)length*3*sizeof(int32_t);
    if(length&&bytes/sizeof(int32_t)/3!=length){rc=fail(e,LIE_RESOURCE_LIMIT,"Vision position byte count overflow");goto done;}
    rc=descriptor(r,e);if(rc)goto done;
    if(bytes) {
        r->staging=allocate(&r->allocator,bytes);
        if(!r->staging){rc=fail(e,LIE_RESOURCE_LIMIT,"Vision position staging allocation failed");goto done;}
        r->info.staging_bytes=bytes;
        for(uint32_t token=0;token<length;++token) {
            rc=lie_qwen_vision_layout_position(grids,n,token,r->staging+(size_t)token*3,e);
            if(rc){drop_staging(r);goto done;}
        }
    }
    if(length>r->info.capacity) {
        rc=drain(r,e);if(rc)goto done;
        if(r->positions){rc=lie_gpu_resources_release(r->memory,r->positions,false,e);if(rc){r->info.failed=true;goto done;}}
        r->positions=NULL;r->info.capacity=0;
        void *p=NULL;rc=device(r,bytes,1,&p,e);if(rc)goto done;
        r->positions=p;r->info.capacity=length;
    }
    if(bytes){rc=copy(r,r->positions,r->staging,bytes,e);if(rc)goto done;}
    r->host.positions=r->positions;r->host.prefix_length=length;r->host.delta=delta;
    rc=copy(r,r->descriptor,&r->host,sizeof(r->host),e);if(rc)goto done;
    rc=drain(r,e);if(rc)goto done;
    r->info.prefix_length=length;r->info.delta=delta;drop_staging(r);
    drop(&r->allocator,r->grids);r->grids=next_grids;r->grid_count=n;next_grids=NULL;
done:
    /* Even a failed/partial copy may borrow staging and the descriptor. They
     * remain C17 owned until an explicit successful retirement drain. */
    drop(&r->allocator,next_grids);r->busy=false;return rc;
}
lie_status lie_qwen_vision_input_layout(const lie_qwen_vision_input *r,
    const lie_qwen_image_grid **grids,size_t *count,lie_error *e) {
    if(!r||!grids||!count)return fail(e,LIE_INVALID,"Invalid vision layout view");
    if(!pthread_equal(r->creator,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Vision input belongs to another owner");
    *grids=r->grids;*count=r->grid_count;return LIE_OK;
}
const lie_qwen_device_rope *lie_qwen_vision_input_rope(const lie_qwen_vision_input *r) {
    return r&&!r->info.closing?r->descriptor:NULL;
}
lie_status lie_qwen_vision_input_inspect(lie_qwen_vision_input *r,lie_qwen_vision_input_info *out,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    if(!out){rc=fail(e,LIE_INVALID,"Missing vision input status output");goto done;}
    if(r->memory){lie_gpu_resource_info m;rc=lie_gpu_resources_inspect(r->memory,&m,e);if(rc)goto done;r->info.device_bytes=m.device_bytes;}
    *out=r->info;
done:
    r->busy=false;return rc;
}
static lie_status retire(lie_qwen_vision_input *r,lie_error *e) {
    r->info.closing=true;
    if(r->info.retired)return LIE_OK;
    if(r->info.pending){lie_status rc=drain(r,e);if(rc)return rc;}
    drop_staging(r);
    if(r->memory){lie_status rc=lie_gpu_resources_close(&r->memory,e);if(rc)return rc;}
    drop(&r->allocator,r->grids);r->grids=NULL;r->grid_count=0;
    r->descriptor=NULL;r->positions=NULL;r->info.capacity=0;r->info.device_bytes=0;
    r->info.retired=true;return LIE_OK;
}
lie_status lie_qwen_vision_input_retire(lie_qwen_vision_input *r,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;rc=retire(r,e);r->busy=false;return rc;
}
lie_status lie_qwen_vision_input_close(lie_qwen_vision_input **out,lie_error *e) {
    if(!out||!*out)return fail(e,LIE_INVALID,"Missing vision input close owner");
    lie_qwen_vision_input *r=*out;lie_status rc=enter(r,e);if(rc)return rc;
    rc=retire(r,e);if(rc){r->busy=false;return rc;}
    lie_host_allocator allocator=r->allocator;drop(&allocator,r);*out=NULL;return LIE_OK;
}
