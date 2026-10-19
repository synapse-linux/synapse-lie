/* SPDX-License-Identifier: MIT */
/* Integer placement from independently pinned MIT Gufo f783fedb. */
#include "lie/qwen_vision_layout.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status view(const lie_qwen_image_grid *grids,size_t n,lie_error *e) {
    if(n>LIE_QWEN_VISION_MAX_GRIDS)return fail(e,"too many image grids");
    if(n&&!grids)return fail(e,"missing image position layout");
    return LIE_OK;
}
lie_status lie_qwen_vision_layout_validate(const lie_qwen_image_grid *grids,size_t n,
    uint32_t max_context,lie_error *e) {
    lie_status rc=view(grids,n,e);if(rc)return rc;
    uint64_t previous_end=0;
    for(size_t i=0;i<n;++i) {
        const lie_qwen_image_grid image=grids[i];
        const uint64_t count=(uint64_t)image.height*image.width;
        if(!image.height||!image.width||image.offset<previous_end||
           (uint64_t)image.offset+count>max_context||max_context>INT32_MAX)
            return fail(e,"invalid image position layout");
        previous_end=image.offset+count;
    }
    return LIE_OK;
}
static lie_status position(const lie_qwen_image_grid *grids,size_t n,uint32_t physical,
    int32_t out[3],lie_error *e) {
    int64_t delta=0;
    for(size_t i=0;i<n;++i) {
        const lie_qwen_image_grid image=grids[i];
        if(physical<image.offset)break;
        const uint64_t count=(uint64_t)image.height*image.width;
        /* Admitted layouts are int32 bounded. Check this arithmetic precondition
         * without revalidating/traversing the entire layout per physical token. */
        if(!image.height||!image.width||(uint64_t)image.offset+count>INT32_MAX)
            return fail(e,"invalid image position layout");
        if(physical-image.offset<count) {
            const int64_t start_value=(int64_t)image.offset+delta;
            const uint32_t index=physical-image.offset;
            if(start_value<INT32_MIN||start_value+(int64_t)(index/image.width)>INT32_MAX||
               start_value+(int64_t)(index%image.width)>INT32_MAX)
                return fail(e,"invalid image position layout");
            const int32_t start=(int32_t)start_value;
            out[0]=start;out[1]=start+(int32_t)(index/image.width);
            out[2]=start+(int32_t)(index%image.width);return LIE_OK;
        }
        const uint32_t maximum=image.height>image.width?image.height:image.width;
        delta+=(int64_t)maximum-(int64_t)count;
    }
    const int64_t value=(int64_t)physical+delta;
    if(value<INT32_MIN||value>INT32_MAX)return fail(e,"invalid image position layout");
    out[0]=out[1]=out[2]=(int32_t)value;return LIE_OK;
}
lie_status lie_qwen_vision_layout_position(const lie_qwen_image_grid *grids,size_t n,
    uint32_t physical,int32_t out[3],lie_error *e) {
    lie_status rc=view(grids,n,e);if(rc)return rc;
    if(!out)return fail(e,"missing image position output");
    return position(grids,n,physical,out,e);
}
lie_status lie_qwen_vision_layout_prefix(const lie_qwen_image_grid *grids,size_t n,
    uint32_t *out,lie_error *e) {
    lie_status rc=view(grids,n,e);if(rc)return rc;
    if(!out)return fail(e,"missing image prefix output");
    if(!n){*out=0;return LIE_OK;}
    const lie_qwen_image_grid last=grids[n-1];
    const uint64_t end=(uint64_t)last.offset+(uint64_t)last.height*last.width;
    if(end>INT32_MAX)return fail(e,"invalid image position layout");
    *out=(uint32_t)end;return LIE_OK;
}
lie_status lie_qwen_vision_layout_delta(const lie_qwen_image_grid *grids,size_t n,
    int32_t *out,lie_error *e) {
    if(!out)return fail(e,"missing image delta output");
    uint32_t end=0;int32_t p[3];
    lie_status rc=lie_qwen_vision_layout_prefix(grids,n,&end,e);if(rc)return rc;
    rc=position(grids,n,end,p,e);if(rc)return rc;
    const int64_t delta=(int64_t)p[0]-end;
    if(delta<INT32_MIN||delta>INT32_MAX)return fail(e,"invalid image position layout");
    *out=(int32_t)delta;return LIE_OK;
}
lie_status lie_qwen_vision_layout_kept(const lie_qwen_image_grid *grids,size_t n,
    uint32_t token_count,size_t *out,lie_error *e) {
    lie_status rc=view(grids,n,e);if(rc)return rc;
    if(!out)return fail(e,"missing image retained-grid output");
    size_t kept=0;
    while(kept<n&&grids[kept].offset<token_count)++kept;
    *out=kept;return LIE_OK;
}
lie_status lie_qwen_vision_layout_decode_native(const uint8_t *bytes,
    size_t byte_count,size_t grid_count,uint32_t max_context,
    lie_qwen_image_grid *out,size_t capacity,lie_error *e) {
    if(grid_count>LIE_QWEN_VISION_MAX_GRIDS ||
       grid_count>SIZE_MAX/sizeof(lie_qwen_image_grid) ||
       byte_count!=grid_count*sizeof(lie_qwen_image_grid) ||
       grid_count>capacity || (grid_count&&(!bytes||!out)))
        return fail(e,"invalid image snapshot layout bytes");
    lie_qwen_image_grid staged[LIE_QWEN_VISION_MAX_GRIDS]={0};
    if(byte_count)memcpy(staged,bytes,byte_count);
    lie_status rc=lie_qwen_vision_layout_validate(staged,grid_count,max_context,e);
    if(rc!=LIE_OK)return rc;
    if(byte_count)memcpy(out,staged,byte_count);
    return LIE_OK;
}
lie_status lie_qwen_vision_snapshot_capture(const lie_qwen_image_grid *grids,
    size_t count,uint32_t token_count,lie_qwen_vision_snapshot_grids *out,
    lie_error *e) {
    if(!out)return fail(e,"missing image snapshot output");
    size_t kept=0;
    lie_status rc=lie_qwen_vision_layout_kept(grids,count,token_count,&kept,e);
    if(rc!=LIE_OK)return rc;
    lie_qwen_vision_snapshot_grids staged={0};
    if(kept)memcpy(staged.grids,grids,kept*sizeof(*grids));
    staged.count=kept;
    *out=staged;
    return LIE_OK;
}
static uint32_t get_le32(const uint8_t *p) {
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|
           ((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
static void put_le32(uint8_t *p,uint32_t value) {
    for(size_t i=0;i<4;++i)p[i]=(uint8_t)(value>>(i*8));
}
lie_status lie_qwen_vision_snapshot_decode_le(const uint8_t *bytes,
    size_t byte_count,size_t grid_count,uint32_t max_context,
    lie_qwen_vision_snapshot_grids *out,lie_error *e) {
    if(!out||grid_count>LIE_QWEN_VISION_MAX_GRIDS||
       byte_count!=grid_count*12u||(byte_count&&!bytes))
        return fail(e,"invalid compact image snapshot bytes");
    lie_qwen_vision_snapshot_grids staged={0};
    for(size_t i=0;i<grid_count;++i) {
        const uint8_t *p=bytes+i*12u;
        staged.grids[i]=(lie_qwen_image_grid){get_le32(p),get_le32(p+4),get_le32(p+8)};
    }
    lie_status rc=lie_qwen_vision_layout_validate(staged.grids,grid_count,max_context,e);
    if(rc!=LIE_OK)return rc;
    staged.count=grid_count;
    *out=staged;
    return LIE_OK;
}
lie_status lie_qwen_vision_snapshot_encode_le(
    const lie_qwen_vision_snapshot_grids *grids,uint32_t max_context,
    uint8_t *bytes,size_t byte_count,lie_error *e) {
    if(!grids||grids->count>LIE_QWEN_VISION_MAX_GRIDS||
       byte_count!=grids->count*12u||(byte_count&&!bytes))
        return fail(e,"invalid compact image snapshot output");
    lie_status rc=lie_qwen_vision_layout_validate(grids->grids,grids->count,max_context,e);
    if(rc!=LIE_OK)return rc;
    for(size_t i=0;i<grids->count;++i) {
        uint8_t *p=bytes+i*12u;
        put_le32(p,grids->grids[i].offset);
        put_le32(p+4,grids->grids[i].height);
        put_le32(p+8,grids->grids[i].width);
    }
    return LIE_OK;
}
