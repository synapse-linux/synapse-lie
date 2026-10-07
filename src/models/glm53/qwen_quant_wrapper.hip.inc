/* SPDX-License-Identifier: MIT */
extern "C" lie_status lie_glm53_gpu_qwen_matvec(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,
    uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,
    uint32_t row_group,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(type!=8 && type!=10 && type!=16)
        return fail(e,LIE_UNSUPPORTED,"Unsupported Qwen GLM projection format");
    if(!k || k>16384 || k%256 || !m || m>154880 || !banks || banks>288 ||
       bank>=banks || (row_group!=1 && row_group!=4))
        return fail(e,LIE_INVALID,"Invalid Qwen GLM projection geometry");
    size_t stride=row_bytes(type,k),packed_bytes=static_cast<size_t>(k/32)*36;
    if(!has(g,out,static_cast<size_t>(m)*4,true) ||
       !has(g,scratch,packed_bytes+4,true) || !has(g,x,static_cast<size_t>(k)*4) ||
       !has(g,w,stride*m*banks) || overlaps(out,scratch) || overlaps(out,x) ||
       overlaps(out,w) || overlaps(scratch,x) || overlaps(scratch,w) ||
       (reinterpret_cast<uintptr_t>(w->data)&3))
        return fail(e,LIE_INVALID,"Invalid Qwen GLM projection buffers");
    auto *ids=reinterpret_cast<int32_t *>(reinterpret_cast<char *>(scratch->data)+packed_bytes);
    s=checked(g,hipMemsetAsync(ids,0,4,g->stream),e);if(s!=LIE_OK)return s;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_pack_launch(g->stream,
        x->data,scratch->data,k)),e);if(s!=LIE_OK)return s;
    const unsigned char *weight=reinterpret_cast<const unsigned char *>(w->data)+stride*m*bank;
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_project_launch(g->stream,
        weight,scratch->data,ids,out->data,type,k,m,row_group)),e);
    return s==LIE_OK?complete(g,e):s;
}
