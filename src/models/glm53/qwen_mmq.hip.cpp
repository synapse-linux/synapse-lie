/* SPDX-License-Identifier: MIT */
/* Only the numerical templates selected in config/glm53-qwen-mmq-port.json.
 * Private launch policy and workspace ownership are LIE; no upstream context,
 * allocator, global scratch or model executor is compiled into this unit. */
#include "qwen_mmq_internal.h"
#include "lie/quantized_matrix.h"
#include "matrix_fragments.hpp"
#include "packed_dot.hpp"
#include "quantized_dot.hpp"
#include "quantized_formats.hpp"
#include "quantized_codebooks.hpp"
#include "mmq_quantizer.hpp"
#include "mmq_matrix.hpp"
#include "qfn_mmq_prelude.h"
namespace glm53_qwen_mmq {
#include "quantized-formats-compat.hpp"
#include "mmq_kernel.inc"
#include "quantize_mmq.inc"
#include "ids_map.inc"
}

namespace {
size_t shared_mmq(uint32_t storage,uint32_t columns) {
    size_t bytes=0;
    if(!lie_mmq_shared_bytes(storage,columns,64,32,4,true,&bytes))std::abort();
    return bytes;
}
template<glm53_qwen_mmq::ggml_type type,int tile,bool check,bool sanitize,
         bool raw_stride16=false,bool half_output=false>
void multiply(hipStream_t stream,const lie_glm53_mmq_plan &p,
    const void *w,const void *packed,const int32_t *dst_ids,
    const int32_t *bounds,float *output,uint32_t column_grid) {
    using namespace glm53_qwen_mmq;
    constexpr int cc=GGML_HIP_CC_OFFSET_AMD+0x1151;
    constexpr int mmq_y=64,warp_size=32,nwarps=4;
    static_assert(QFN_WMMA_MMQ_Y==mmq_y,"Selected Qwen gfx1151 tile differs");
    const size_t shared=shared_mmq(static_cast<uint32_t>(type),tile);
    const int row_blocks=p.columns/ggml_hip_type_traits<type>::qk;
    const int x_tiles=(p.assignments+tile-1)/tile;
    const uint3 one=init_fastdiv_values(1);
    /* C17 selects only the launch grid. Logical tile count, packed strides,
     * bank bounds, per-tile arithmetic and the original grid-stride body stay
     * unchanged. The standalone control passes the full assignment grid. */
    hipLaunchKernelGGL((mul_mat_q<type,tile,check,sanitize,raw_stride16,half_output>),
        dim3((p.rows+mmq_y-1)/mmq_y,column_grid,p.experts),
        dim3(warp_size,nwarps),shared,stream,
        static_cast<const char *>(w),static_cast<const int *>(packed),
        dst_ids,bounds,output,nullptr,init_fastdiv_values(row_blocks),
        p.rows,p.assignments,row_blocks,p.assignments,p.rows,
        one,init_fastdiv_values(p.experts),p.rows*row_blocks,0,0,
        one,one,0,0,0,init_fastdiv_values(x_tiles),nullptr,0,
        nullptr,nullptr,nullptr,nullptr,0.0f);
    (void)cc;
}
template<glm53_qwen_mmq::ggml_type type,int tile,bool half_output=false>
void choose(hipStream_t stream,const lie_glm53_mmq_plan &p,const void *w,
    const void *packed,const int32_t *ids,const int32_t *bounds,float *output,
    uint32_t column_grid) {
    if constexpr(type==glm53_qwen_mmq::GGML_TYPE_IQ2_XXS) {
        if(p.experts>1 && p.columns==4096 && p.rows%64==0) {
            multiply<type,tile,false,false,true,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);
            return;
        }
    }
    if constexpr(type==glm53_qwen_mmq::GGML_TYPE_Q8_0) {
        if(p.experts==1) {
            if(p.rows%64)multiply<type,tile,true,true,false,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);
            else multiply<type,tile,false,true,false,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);
            return;
        }
    }
    if(p.rows%64)multiply<type,tile,true,false,false,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);
    else multiply<type,tile,false,false,false,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);
}
template<glm53_qwen_mmq::ggml_type type,bool half_output=false>
void dispatch(hipStream_t stream,const lie_glm53_mmq_plan &p,const void *w,
    const void *packed,const int32_t *ids,const int32_t *bounds,float *output,
    uint32_t column_grid=0) {
    if(!column_grid)column_grid=(p.assignments+p.tile_columns-1)/p.tile_columns;
    switch(p.tile_columns) {
    case 16:choose<type,16,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);break;
    case 32:choose<type,32,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);break;
    case 64:choose<type,64,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);break;
    case 80:choose<type,80,half_output>(stream,p,w,packed,ids,bounds,output,column_grid);break;
    }
}
template<int tile,bool check>
void multiply_heads(hipStream_t stream,const lie_glm53_mmq_heads_plan &p,
    const void *weights,const void *packed,float *output) {
    using namespace glm53_qwen_mmq;
    constexpr int y=64,warp=32,nwarps=4;
    const size_t shared=shared_mmq(static_cast<uint32_t>(GGML_TYPE_Q8_0),tile);
    const uint3 one=init_fastdiv_values(1);
    const uint32_t x_tiles=(p.tokens+tile-1)/tile;
    /* These are the same selected Q8_0 specializations as dense MMQ. Only
     * channel/input/output strides differ: weights[H,M,K], packed[H,Kp,T],
     * output[T,H,M]. The original kernel bounds ragged columns at write-back. */
    hipLaunchKernelGGL((mul_mat_q<GGML_TYPE_Q8_0,tile,check,true>),
        dim3((p.rows+y-1)/y,x_tiles,p.heads),dim3(warp,nwarps),shared,stream,
        static_cast<const char *>(weights),static_cast<const int *>(packed),
        nullptr,nullptr,output,nullptr,init_fastdiv_values(p.weight_row_blocks),
        p.rows,p.tokens,p.weight_row_blocks,p.tokens,p.output_token_floats,
        one,init_fastdiv_values(p.heads),p.weight_head_blocks,p.packed_head_words,p.output_head_floats,
        one,one,0,0,0,init_fastdiv_values(x_tiles),nullptr,0,
        nullptr,nullptr,nullptr,nullptr,0.0f);
}
template<int tile>
void choose_heads(hipStream_t stream,const lie_glm53_mmq_heads_plan &p,
    const void *w,const void *packed,float *out) {
    if(p.rows%64)multiply_heads<tile,true>(stream,p,w,packed,out);
    else multiply_heads<tile,false>(stream,p,w,packed,out);
}
}

extern "C" int lie_glm53_qwen_mmq_heads_launch(void *opaque,
    const lie_glm53_mmq_heads_plan *plan,const void *weights,const float *input,
    void *scratch,float *output) {
    using namespace glm53_qwen_mmq;
    lie_glm53_mmq_heads_plan p;
    if(!opaque || !plan || !weights || !input || !scratch || !output ||
       lie_glm53_mmq_heads_make(plan->type,plan->columns,plan->rows,plan->heads,
        plan->tokens,plan->tile_columns,&p,nullptr)!=LIE_OK)
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t stream=static_cast<hipStream_t>(opaque);
    /* The original quantizer computes channel spacing from gridDim.y*512,
     * not ne00. K256 therefore needs Kp512, including actual zero writes.
     * Strided float4 reads already support [token,head,K]; no transpose. */
    hipError_t rc=hipMemsetAsync(static_cast<char *>(scratch)+
        p.packed_bytes-80*sizeof(block_q8_1_mmq),0,80*sizeof(block_q8_1_mmq),stream);
    if(rc!=hipSuccess)return static_cast<int>(rc);
    hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>),
        dim3(p.tokens,p.padded_columns/512,p.heads),dim3(128),0,stream,
        input,nullptr,scratch,p.columns,p.input_token_floats,p.input_head_floats,0,
        p.padded_columns,p.tokens,p.heads);
    rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
    switch(p.tile_columns) {
    case 16:choose_heads<16>(stream,p,weights,scratch,output);break;
    case 32:choose_heads<32>(stream,p,weights,scratch,output);break;
    case 64:choose_heads<64>(stream,p,weights,scratch,output);break;
    case 80:choose_heads<80>(stream,p,weights,scratch,output);break;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int lie_glm53_qwen_mmq_routes_launch(void *opaque,
    const lie_glm53_mmq_routes *plan,const int32_t *ids,void *maps) {
    using namespace glm53_qwen_mmq;
    lie_glm53_mmq_routes p;
    if(!opaque || !plan || !ids || !maps ||
       lie_glm53_mmq_routes_make(plan->tokens,plan->experts,plan->slots,&p,nullptr)!=LIE_OK)
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t stream=static_cast<hipStream_t>(opaque);
    auto at=[&](size_t offset){return reinterpret_cast<int32_t *>(static_cast<char *>(maps)+offset);};
    int32_t *src=at(p.ids_src_offset),*dst=at(p.ids_dst_offset),*bounds=at(p.bounds_offset);
    int32_t *ranks=at(p.ranks_offset),*counts=at(p.counts_offset);
    hipError_t rc=hipMemsetAsync(src,0,p.assignments*sizeof(int32_t),stream);
    if(rc==hipSuccess)rc=hipMemsetAsync(dst,0,p.assignments*sizeof(int32_t),stream);
    if(rc!=hipSuccess)return static_cast<int>(rc);
    hipLaunchKernelGGL(mm_ids_rank_kernel,dim3(p.id_blocks),dim3(256),
        (p.experts+1)*8*sizeof(int32_t),stream,ids,ranks,counts,
        p.assignments,p.experts,p.slots,p.slots);
    rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
    hipLaunchKernelGGL(mm_ids_bounds_kernel,dim3(1),dim3(1024),
        (p.experts+1)*sizeof(int32_t),stream,counts,bounds,p.id_blocks,p.experts);
    rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
    /* Shared source is token, destination is token*slots+slot. Down's unique
     * input uses destination directly, exactly as the original unique scatter. */
    hipLaunchKernelGGL(mm_ids_scatter_kernel,dim3(p.id_blocks),dim3(256),0,stream,
        ids,ranks,counts,bounds,src,dst,p.assignments,p.experts,p.slots,1,p.slots,1);
    return static_cast<int>(hipGetLastError());
}
extern "C" int lie_glm53_qwen_mmq_pack_launch(void *opaque,
    const lie_glm53_mmq_plan *plan,const float *input,
    const lie_glm53_mmq_routes *routes,const void *maps,void *scratch) {
    using namespace glm53_qwen_mmq;
    lie_glm53_mmq_plan p;lie_glm53_mmq_routes r;
    if(!opaque || !plan || !input || !scratch ||
       lie_glm53_mmq_plan_make(plan->type,plan->columns,plan->rows,plan->tokens,
        plan->experts,plan->slots,plan->unique_inputs,plan->tile_columns,&p,nullptr)!=LIE_OK)
        return static_cast<int>(hipErrorInvalidValue);
    const int32_t *src=nullptr;
    if(p.experts>1) {
        if(!routes || !maps || lie_glm53_mmq_routes_make(routes->tokens,routes->experts,
            routes->slots,&r,nullptr)!=LIE_OK || r.tokens!=p.tokens ||
            r.experts!=p.experts || r.slots!=p.slots)return static_cast<int>(hipErrorInvalidValue);
        src=reinterpret_cast<const int32_t *>(static_cast<const char *>(maps)+
            (p.unique_inputs?r.ids_dst_offset:r.ids_src_offset));
    }else if(routes || maps)return static_cast<int>(hipErrorInvalidValue);
    hipStream_t stream=static_cast<hipStream_t>(opaque);
    hipError_t rc=hipMemsetAsync(static_cast<char *>(scratch)+p.packed_bytes-80*sizeof(block_q8_1_mmq),
        0,80*sizeof(block_q8_1_mmq),stream);
    if(rc!=hipSuccess)return static_cast<int>(rc);
    const dim3 grid(p.assignments,(p.columns+511)/512,1),block(128);
    switch(p.type) {
    case 8:case 16:
        hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>),grid,block,0,stream,
            input,src,scratch,p.columns,p.columns,0,0,p.columns,p.assignments,1);break;
    case 12:
        hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>),grid,block,0,stream,
            input,src,scratch,p.columns,p.columns,0,0,p.columns,p.assignments,1);break;
    case 10:
        hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>),grid,block,0,stream,
            input,src,scratch,p.columns,p.columns,0,0,p.columns,p.assignments,1);break;
    }
    return static_cast<int>(hipGetLastError());
}
static int project_checked(void *opaque,
    const lie_glm53_mmq_plan *plan,const void *weights,const void *packed,
    const lie_glm53_mmq_routes *routes,const void *maps,float *output,
    bool half_output) {
    using namespace glm53_qwen_mmq;
    lie_glm53_mmq_plan p;lie_glm53_mmq_routes r;
    if(!opaque || !plan || !weights || !packed || !output ||
       lie_glm53_mmq_plan_make(plan->type,plan->columns,plan->rows,plan->tokens,
        plan->experts,plan->slots,plan->unique_inputs,plan->tile_columns,&p,nullptr)!=LIE_OK)
        return static_cast<int>(hipErrorInvalidValue);
    if(half_output && (p.type!=12 || p.columns!=4096 || p.rows!=8192 ||
       p.tokens<512 || p.experts!=1 || p.slots!=1 || p.unique_inputs))
        return static_cast<int>(hipErrorInvalidValue);
    const int32_t *dst=nullptr,*bounds=nullptr;
    hipStream_t stream=static_cast<hipStream_t>(opaque);
    if(p.experts>1) {
        if(!routes || !maps || lie_glm53_mmq_routes_make(routes->tokens,routes->experts,
            routes->slots,&r,nullptr)!=LIE_OK || r.tokens!=p.tokens ||
            r.experts!=p.experts || r.slots!=p.slots)return static_cast<int>(hipErrorInvalidValue);
        dst=reinterpret_cast<const int32_t *>(static_cast<const char *>(maps)+r.ids_dst_offset);
        bounds=reinterpret_cast<const int32_t *>(static_cast<const char *>(maps)+r.bounds_offset);
        hipError_t rc=hipMemsetAsync(output,0,p.output_bytes,stream);
        if(rc!=hipSuccess)return static_cast<int>(rc);
    }else if(routes || maps)return static_cast<int>(hipErrorInvalidValue);
    const uint32_t column_grid=lie_glm53_mmq_prepared_column_grid(&p);
    switch(p.type) {
    case 8:dispatch<GGML_TYPE_Q8_0>(stream,p,weights,packed,dst,bounds,output,column_grid);break;
    case 10:dispatch<GGML_TYPE_Q2_K>(stream,p,weights,packed,dst,bounds,output,column_grid);break;
    case 12:
        if(half_output)
            dispatch<GGML_TYPE_Q4_K,true>(stream,p,weights,packed,dst,bounds,output,column_grid);
        else dispatch<GGML_TYPE_Q4_K>(stream,p,weights,packed,dst,bounds,output,column_grid);
        break;
    case 16:dispatch<GGML_TYPE_IQ2_XXS>(stream,p,weights,packed,dst,bounds,output,column_grid);break;
    }
    return static_cast<int>(hipGetLastError());
}
extern "C" int lie_glm53_qwen_mmq_project_launch(void *opaque,
    const lie_glm53_mmq_plan *plan,const void *weights,const void *packed,
    const lie_glm53_mmq_routes *routes,const void *maps,float *output) {
    return project_checked(opaque,plan,weights,packed,routes,maps,output,false);
}
extern "C" int lie_glm53_qwen_mmq_kda_half_project_launch(void *opaque,
    const lie_glm53_mmq_plan *plan,const void *weights,const void *packed,
    void *output) {
    return project_checked(opaque,plan,weights,packed,nullptr,nullptr,
        static_cast<float *>(output),true);
}

extern "C" int lie_glm53_qwen_mmq_launch(void *opaque,
    const lie_glm53_mmq_plan *plan,const void *weights,const float *input,
    const int32_t *ids,void *scratch,float *output) {
    using namespace glm53_qwen_mmq;
    if(!opaque || !plan || !weights || !input || !scratch || !output)
        return static_cast<int>(hipErrorInvalidValue);
    lie_glm53_mmq_plan p;
    if(lie_glm53_mmq_plan_make(plan->type,plan->columns,plan->rows,plan->tokens,
        plan->experts,plan->slots,plan->unique_inputs,plan->tile_columns,&p,nullptr)!=LIE_OK ||
        ((p.experts>1)!=bool(ids)))return static_cast<int>(hipErrorInvalidValue);
    hipStream_t stream=static_cast<hipStream_t>(opaque);
    auto at=[&](size_t offset){return reinterpret_cast<int32_t *>(
        static_cast<char *>(scratch)+offset);};
    int32_t *src=nullptr,*dst=nullptr,*bounds=nullptr;
    hipError_t rc;
    if(p.experts>1) {
        src=at(p.ids_src_offset);dst=at(p.ids_dst_offset);bounds=at(p.bounds_offset);
        int32_t *rank=at(p.ranks_offset),*counts=at(p.counts_offset);
        rc=hipMemsetAsync(src,0,p.assignments*sizeof(int32_t),stream);
        if(rc!=hipSuccess)return static_cast<int>(rc);
        rc=hipMemsetAsync(dst,0,p.assignments*sizeof(int32_t),stream);
        if(rc!=hipSuccess)return static_cast<int>(rc);
        rc=hipMemsetAsync(output,0,p.output_bytes,stream);
        if(rc!=hipSuccess)return static_cast<int>(rc);
        hipLaunchKernelGGL(mm_ids_rank_kernel,dim3(p.id_blocks),dim3(256),
            (p.experts+1)*8*sizeof(int32_t),stream,
            ids,rank,counts,p.assignments,p.experts,p.slots,p.slots);
        rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
        hipLaunchKernelGGL(mm_ids_bounds_kernel,dim3(1),dim3(1024),
            (p.experts+1)*sizeof(int32_t),stream,counts,bounds,p.id_blocks,p.experts);
        rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
        hipLaunchKernelGGL(mm_ids_scatter_kernel,dim3(p.id_blocks),dim3(256),0,stream,
            ids,rank,counts,bounds,src,dst,p.assignments,p.experts,p.slots,
            p.unique_inputs?p.slots:1,p.slots,p.unique_inputs?p.slots:1);
        rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
    }
    /* Guard space is per the original MMQ allocation contract. Quantization
     * writes all real rows; only the bounded final-tile guard is zeroed. */
    rc=hipMemsetAsync(static_cast<char *>(scratch)+p.packed_bytes-80*sizeof(block_q8_1_mmq),
        0,80*sizeof(block_q8_1_mmq),stream);
    if(rc!=hipSuccess)return static_cast<int>(rc);
    const dim3 qgrid(p.assignments,(p.columns+511)/512,1),qblock(128);
    switch(p.type) {
    case 8:case 16:
        hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>),qgrid,qblock,0,stream,
            input,src,scratch,p.columns,p.columns,0,0,p.columns,p.assignments,1);break;
    case 12:
        hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>),qgrid,qblock,0,stream,
            input,src,scratch,p.columns,p.columns,0,0,p.columns,p.assignments,1);break;
    case 10:
        hipLaunchKernelGGL((quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>),qgrid,qblock,0,stream,
            input,src,scratch,p.columns,p.columns,0,0,p.columns,p.assignments,1);break;
    }
    rc=hipGetLastError();if(rc!=hipSuccess)return static_cast<int>(rc);
    switch(p.type) {
    case 8:dispatch<GGML_TYPE_Q8_0>(stream,p,weights,scratch,dst,bounds,output);break;
    case 10:dispatch<GGML_TYPE_Q2_K>(stream,p,weights,scratch,dst,bounds,output);break;
    case 12:dispatch<GGML_TYPE_Q4_K>(stream,p,weights,scratch,dst,bounds,output);break;
    case 16:dispatch<GGML_TYPE_IQ2_XXS>(stream,p,weights,scratch,dst,bounds,output);break;
    }
    return static_cast<int>(hipGetLastError());
}
