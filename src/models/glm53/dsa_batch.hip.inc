/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_DSA_VERIFY_SPLIT
#define LIE_GLM53_DSA_VERIFY_SPLIT 0
#endif
/* Completed pool groups are independent. The sole incomplete prefix group
 * reads the original tail; a separate ordered kernel publishes the final tail
 * after every group has consumed it. Queries restrict both pooled and latent
 * visibility to position+t+1, even though the suffix has already been stored. */
#include "dsa_attention_batch.hip.inc"
#include "index_plan.h"
#if LIE_GLM53_INDEX_WMMA
#include "index_scores_wmma.hip.inc"
static void dsa_launch_index_scores(hipStream_t stream,float *scores,
    const __half *pool,const __half *query,const float *weights,
    unsigned position,unsigned score_stride,unsigned tokens,unsigned key_rows) {
#if LIE_GLM53_INDEX_WMMA_M64N128
    hipLaunchKernelGGL(index_scores_wmma64x128,
        dim3((key_rows+127U)/128U,(tokens+63U)/64U),dim3(256),0,stream,
        scores,pool,query,weights,position,score_stride,tokens);
#else
    hipLaunchKernelGGL(index_scores_wmma16,
        dim3((key_rows+15U)/16U,(tokens+15U)/16U),dim3(32),0,stream,
        scores,pool,query,weights,position,score_stride,tokens);
#endif
}
#endif
extern "C" lie_status lie_glm53_gpu_latent_prefill(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *query,
    const lie_glm53_gpu_buffer *latent,const lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *workspace,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    lie_glm53_latent_prefill_plan p;
    s=lie_glm53_latent_prefill_plan_make(position,tokens,capacity,&p,e);if(s!=LIE_OK)return s;
    const lie_glm53_gpu_buffer *all[]={out,query,latent,selected,workspace};
    const size_t bytes[]={p.query_bytes,p.query_bytes,p.latent_bytes,p.selected_bytes,p.workspace_bytes};
    const uintptr_t masks[]={15,3,15,3,3};
    for(unsigned i=0;i<5;++i) {
        if(!has(g,all[i],bytes[i],i==0 || i==4) || overlaps(all[i],g->routes_buffer) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&masks[i]))
            return fail(e,LIE_INVALID,"Invalid Flash sparse prefill buffer");
        for(unsigned j=0;j<i;++j)if(overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased Flash sparse prefill buffers");
    }
#if LIE_GLM53_QWEN_MMQ
    s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_latent_prefill_launch(g->stream,&p,
        query->data,latent->data,reinterpret_cast<const int32_t *>(selected->data),
        workspace->data,out->data)),e);
    return s==LIE_OK?complete(g,e):s;
#else
    return fail(e,LIE_UNSUPPORTED,"Flash sparse prefill candidate is not compiled");
#endif
}
__global__ static void batch_pool(__half *pool,const float *tail,const float *raw,
    const float *gate,const float *norm,const float *bias,const uint16_t *ape,
    unsigned position) {
    unsigned group=position/4+blockIdx.x,d=threadIdx.x;
    const float *key[4],*gates[4];
    for(unsigned r=0;r<4;++r) {
        unsigned absolute=group*4+r;
        key[r]=absolute<position?tail+r*128:raw+(size_t)(absolute-position)*128;
        gates[r]=absolute<position?tail+512+r*128:gate+(size_t)(absolute-position)*128;
    }
    __shared__ float means[4],inverse[4];
    if(d<4) {
        float mean=0,squared=0;
        for(unsigned j=0;j<128;++j)mean+=key[d][j];mean/=128;
        for(unsigned j=0;j<128;++j) {float delta=key[d][j]-mean;squared=fmaf(delta,delta,squared);}
        means[d]=mean;inverse[d]=rsqrtf(squared/128+1e-6f);
    }
    __syncthreads();
    float weights[4],maximum=-INFINITY,total=0;
    for(unsigned r=0;r<4;++r) {
        weights[r]=gates[r][d]+__uint_as_float(static_cast<uint32_t>(ape[r*128+d])<<16);
        maximum=fmaxf(maximum,weights[r]);
    }
    for(unsigned r=0;r<4;++r) {weights[r]=expf(weights[r]-maximum);total+=weights[r];}
    float pooled=0;
    for(unsigned r=0;r<4;++r) {
        float x=(key[r][d]-means[r])*inverse[r]*norm[d]+bias[d];
        pooled=fmaf(weights[r]/total,x,pooled);
    }
    pool[(size_t)group*128+d]=__float2half_rn(pooled);
}
__global__ static void batch_pool_tail(float *tail,const float *raw,const float *gate,
    unsigned position,unsigned tokens,float *history) {
    unsigned d=threadIdx.x;
    if(history) {
        for(unsigned token=0;token<tokens;++token) {
            unsigned last=position+token;
            for(unsigned r=0;r<3;++r)if(last>=r) {
                unsigned absolute=last-(last-r)%4;
                if(absolute>=position) {
                    size_t source=(size_t)(absolute-position)*128+d;
                    tail[r*128+d]=raw[source];tail[512+r*128+d]=gate[source];
                }
            }
            __syncthreads();
            for(unsigned i=d;i<1024;i+=blockDim.x)
                history[(size_t)token*1024+i]=tail[i];
            __syncthreads();
        }
        return;
    }
    unsigned last=position+tokens-1;
    /* Keep even the inactive bytes equal to token-wise pooling: row3 is never
     * written, and each of rows0..2 retains its last suffix assignment. */
    for(unsigned r=0;r<3;++r)if(last>=r) {
        unsigned absolute=last-(last-r)%4;
        if(absolute>=position) {
            size_t source=(size_t)(absolute-position)*128+d;
            tail[r*128+d]=raw[source];tail[512+r*128+d]=gate[source];
        }
    }
}
extern "C" lie_status lie_glm53_gpu_dsa_cache_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!b || !batch_count(tokens) || !capacity || capacity>1048576 ||
       position>=capacity || tokens>capacity-position)
        return fail(e,LIE_INVALID,"Invalid Flash MTP DSA cache frontier");
    const size_t rows=capacity/4?capacity/4:1;
    const lie_glm53_gpu_buffer *all[]={latent,pool,tail,b[GB_KV_NORM],
        b[GB_INDEX_RAW],b[GB_INDEX_GATE],norm,bias,ape};
    const size_t bytes[]={(size_t)capacity*1024,rows*256,4096,
        (size_t)tokens*512*4,(size_t)tokens*128*4,(size_t)tokens*128*4,
        128*4,128*4,4*128*2};
    const unsigned alignment[]={1,1,3,3,3,3,3,3,1};
    for(unsigned i=0;i<9;++i) {
        if(!has(g,all[i],bytes[i],i<3) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&alignment[i]))
            return fail(e,LIE_INVALID,"Invalid or unaligned Flash MTP cache buffer");
        for(unsigned j=0;j<i;++j)if(overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased Flash MTP cache buffers");
    }
    hipLaunchKernelGGL(latent_store,dim3(tokens),dim3(512),0,g->stream,
        reinterpret_cast<__half *>(latent->data),b[GB_KV_NORM]->data,position);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    const unsigned groups=(position+tokens)/4-position/4;
    if(groups) {
        hipLaunchKernelGGL(batch_pool,dim3(groups),dim3(128),0,g->stream,
            reinterpret_cast<__half *>(pool->data),tail->data,
            b[GB_INDEX_RAW]->data,b[GB_INDEX_GATE]->data,norm->data,bias->data,
            reinterpret_cast<const uint16_t *>(ape->data),position);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    }
    hipLaunchKernelGGL(batch_pool_tail,dim3(1),dim3(128),0,g->stream,
        tail->data,b[GB_INDEX_RAW]->data,b[GB_INDEX_GATE]->data,position,tokens,nullptr);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    return complete(g,e);
}
#if LIE_GLM53_INDEX_SCORE_TILE512
/* The score allocation holds only 512 query rows. Every tile keeps the
 * original capacity stride, absolute causal positions and full-chunk top-k
 * specialization. The F32 scorer can use these same views without narrowing
 * queries or changing its reduction order. Views live on this stack; their
 * backing allocations stay owned until the enclosing scope drains. */
static lie_status dsa_index_score_tiles(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],
    const lie_glm53_gpu_buffer *pool,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    lie_glm53_index_plan full;
    lie_status s=lie_glm53_index_plan_make(capacity,position,tokens,&full,e);
    if(s!=LIE_OK)return s;
    const unsigned key_rows=full.last_pools;
#if LIE_GLM53_INDEX_WMMA
#if !LIE_GLM53_INDEX_WMMA_DIRECT_TOPK
    float *threshold=b[GB_ATTENDED]->data;
#if LIE_GLM53_INDEX_KEYMAX_PARALLEL
    if(key_rows>=8192) {
        const unsigned key_ctas=std::min<unsigned>((key_rows*128u+4095u)/4096u,1024u);
        float *parts=threshold+tokens+1;
        hipLaunchKernelGGL(index_refine_key_max_parts,dim3(key_ctas),dim3(256),0,
            g->stream,parts,reinterpret_cast<const __half *>(pool->data),key_rows);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
        hipLaunchKernelGGL(index_refine_key_max_merge,dim3(1),dim3(256),0,
            g->stream,threshold+tokens,parts,key_ctas);
    } else
#endif
    hipLaunchKernelGGL(index_refine_key_max,dim3(1),dim3(256),0,
        g->stream,threshold+tokens,
        reinterpret_cast<const __half *>(pool->data),key_rows);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;

    const unsigned refine_x=std::min<unsigned>((key_rows+7)/8,
        LIE_GLM53_INDEX_REFINE_CTA_CAP);
#endif
#endif
    const unsigned tile_rows=LIE_GLM53_INDEX_SCORE_TILE_ROWS(capacity);
    for(unsigned offset=0;offset<tokens;offset+=tile_rows) {
        lie_glm53_index_score_tile tile;
        s=lie_glm53_index_score_tile_make(capacity,position,tokens,offset,
            tile_rows,&tile,e);
        if(s!=LIE_OK)return s;
        const unsigned count=tile.tokens;
        const unsigned origin=tile.position;
        if(b[GB_SCORES]->bytes<tile.score_bytes ||
           b[GB_SELECTED]->bytes<tile.selected_offset+tile.selected_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Flash tiled index workspace is too small");
        lie_glm53_gpu_buffer selected=*b[GB_SELECTED];
        selected.next=nullptr;
        selected.kind=2;
        selected.host=nullptr;
        selected.data=reinterpret_cast<float *>(
            reinterpret_cast<unsigned char *>(selected.data)+tile.selected_offset);
        selected.bytes=tile.selected_bytes;
        const float *query=reinterpret_cast<const float *>(
            reinterpret_cast<const unsigned char *>(b[GB_INDEX_Q]->data)+tile.query_f32_offset);
        const float *weights=reinterpret_cast<const float *>(
            reinterpret_cast<const unsigned char *>(b[GB_INDEX_WEIGHTS]->data)+tile.weights_f32_offset);
#if LIE_GLM53_INDEX_WMMA
        const size_t query_count=(size_t)count*4096;
        if(b[GB_EXPERT]->bytes<tile.packed_query_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Flash tiled query workspace is too small");
        hipLaunchKernelGGL(index_pack_query_halves,dim3((query_count+255)/256),
            dim3(256),0,g->stream,query,
            reinterpret_cast<__half *>(b[GB_EXPERT]->data),query_count);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
        dsa_launch_index_scores(g->stream,
            b[GB_SCORES]->data,reinterpret_cast<const __half *>(pool->data),
            reinterpret_cast<const __half *>(b[GB_EXPERT]->data),weights,
            origin,tile.score_stride,count,key_rows);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#if LIE_GLM53_INDEX_WMMA_DIRECT_TOPK
        /* Defer the one destructive selection to the common call below. */
#else
        s=index_select_batch_checked(g,&selected,b[GB_SCORES],origin,capacity,
            count,false,true,static_cast<int>(tile.strategy),e);
        if(s!=LIE_OK)return s;
        hipLaunchKernelGGL(index_refine_threshold_bound,dim3(count),dim3(256),0,
            g->stream,threshold,b[GB_SCORES]->data,
            reinterpret_cast<const int32_t *>(selected.data),query,weights,
            threshold+tile.maximum_offset/4,origin,tile.score_stride);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
        hipLaunchKernelGGL(index_count_candidates,dim3(count),dim3(256),0,
            g->stream,reinterpret_cast<unsigned *>(b[GB_HEADS]->data)+offset,
            b[GB_SCORES]->data,threshold,origin,tile.score_stride);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#endif
        hipLaunchKernelGGL(index_refine_scores,dim3(refine_x,count),dim3(256),0,
            g->stream,b[GB_SCORES]->data,
            reinterpret_cast<const __half *>(pool->data),query,weights,
            threshold,origin,tile.score_stride);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#endif
#elif LIE_GLM53_INDEX_ROW4
        hipLaunchKernelGGL(index_scores_prefill_row4,
            dim3((key_rows+3)/4,count),dim3(256),0,g->stream,
            b[GB_SCORES]->data,reinterpret_cast<const __half *>(pool->data),
            query,weights,origin,tile.score_stride);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#else
        hipLaunchKernelGGL(index_scores_prefill,dim3(key_rows,count),dim3(256),
            0,g->stream,b[GB_SCORES]->data,
            reinterpret_cast<const __half *>(pool->data),query,weights,
            origin,tile.score_stride);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#endif
        /* Sole destructive selector for direct/scalar paths; final refined
         * selector when WMMA preview/refinement is enabled. */
        s=index_select_batch_checked(g,&selected,b[GB_SCORES],origin,capacity,
            count,false,false,static_cast<int>(tile.strategy),e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
#endif
static lie_status dsa_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,const lie_glm53_gpu_buffer *wk,
    const lie_glm53_gpu_buffer *wv,bool mha,bool sparse,bool verify,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!b || !batch_count(tokens) || (verify && tokens>3) || !capacity || capacity>1048576 ||
       position>=capacity || tokens>capacity-position)
        return fail(e,LIE_INVALID,"Invalid Flash batched DSA frontier");
    lie_glm53_mha_plan p{};
    lie_glm53_latent_prefill_plan sp{};
    if(mha) {
#if !LIE_GLM53_QWEN_MMQ
        return fail(e,LIE_UNSUPPORTED,"Flash dense attention candidate is not compiled");
#else
        s=lie_glm53_mha_plan_make(position,tokens,&p,e);if(s!=LIE_OK)return s;
#endif
    }
    if(sparse) {
#if !LIE_GLM53_QWEN_MMQ
        return fail(e,LIE_UNSUPPORTED,"Flash sparse prefill candidate is not compiled");
#else
        s=lie_glm53_latent_prefill_plan_make(position,tokens,capacity,&sp,e);if(s!=LIE_OK)return s;
#endif
    }
    const size_t rows=capacity/4?capacity/4:1;
    size_t score_tokens=tokens;
#if LIE_GLM53_INDEX_SCORE_TILE512
    if((sparse || mha) &&
       capacity>=LIE_GLM53_INDEX_SCORE_TILE512_MIN_CONTEXT && score_tokens>512) {
        const size_t tile_rows=LIE_GLM53_INDEX_SCORE_TILE_ROWS(capacity);
        score_tokens=score_tokens<tile_rows?score_tokens:tile_rows;
    }
#endif
    const lie_glm53_gpu_buffer *all[]={latent,pool,tail,b[GB_SCORES],b[GB_SELECTED],b[GB_ATTENDED],
        b[GB_KV_NORM],b[GB_INDEX_RAW],b[GB_INDEX_GATE],b[GB_INDEX_Q],
        b[GB_INDEX_WEIGHTS],b[GB_Q_LOW],norm,bias,ape,
        b[sparse?GB_EXPERT:GB_DSA_Q],b[GB_HEADS],b[GB_EXPERT],wk,wv};
    const size_t bytes[]={capacity*1024ull,rows*256,4096,rows*score_tokens*4,
        tokens*2051ull*4,mha?p.cache_bytes:tokens*131072ull,tokens*2048ull,tokens*512ull,
        tokens*512ull,tokens*16384ull,tokens*128ull,mha?p.cache_bytes:tokens*131072ull,
        512,512,1024,sparse?sp.workspace_bytes:p.query_bytes,
        p.query_bytes,p.workspace_bytes,p.weight_bytes,p.weight_bytes};
    const uintptr_t alignment_mask[]={mha || sparse?15u:1u,1,3,3,3,mha || sparse?15u:3u,3,3,3,3,3,
        mha?15u:3u,3,3,1,sparse?3u:15u,15,15,1,1};
    /* Check the entire group before the first cache/state mutation. */
    for(unsigned i=0;i<(mha?20u:sparse?16u:15u);++i) {
        bool writable=i<6 || (mha && (i==11 || i==16 || i==17)) || (sparse && i==15);
        if(!has(g,all[i],bytes[i],writable) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&alignment_mask[i]) ||
           ((mha || sparse) && overlaps(all[i],g->routes_buffer)))
            return fail(e,LIE_INVALID,"Invalid or unaligned Flash batched DSA buffer");
        for(unsigned j=0;j<i;++j)if(overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased Flash batched DSA buffers");
    }
    if(tail_history && (tokens>3 ||
       !has(g,tail_history,(size_t)tokens*1024*sizeof(float),true) ||
       overlaps(tail_history,tail)))
        return fail(e,LIE_INVALID,"Invalid Flash DSA state-history buffer");
    if(tail_history)for(unsigned i=0;i<(mha?20u:sparse?16u:15u);++i)
        if(overlaps(tail_history,all[i]))
            return fail(e,LIE_INVALID,"Aliased Flash DSA state-history buffer");
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
    if(sparse && position+tokens>2048) {
        if(!has(g,b[GB_HEADS],(size_t)tokens*sizeof(unsigned),true) ||
           overlaps(b[GB_HEADS],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash index diagnostic output");
        for(unsigned i=0;i<16;++i)if(overlaps(b[GB_HEADS],all[i]))
            return fail(e,LIE_INVALID,"Aliased Flash index diagnostic output");
    }
#endif
    hipLaunchKernelGGL(latent_store,dim3(tokens),dim3(512),0,g->stream,
        reinterpret_cast<__half *>(latent->data),b[GB_KV_NORM]->data,position);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    unsigned groups=(position+tokens)/4-position/4;
    if(groups) {
        hipLaunchKernelGGL(batch_pool,dim3(groups),dim3(128),0,g->stream,
            reinterpret_cast<__half *>(pool->data),tail->data,b[GB_INDEX_RAW]->data,
            b[GB_INDEX_GATE]->data,norm->data,bias->data,
            reinterpret_cast<const uint16_t *>(ape->data),position);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    }
    hipLaunchKernelGGL(batch_pool_tail,dim3(1),dim3(128),0,g->stream,
        tail->data,b[GB_INDEX_RAW]->data,b[GB_INDEX_GATE]->data,position,tokens,
        tail_history?tail_history->data:nullptr);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#if LIE_GLM53_QWEN_MMQ
    if(mha) {
        s=checked(g,static_cast<hipError_t>(lie_glm53_qwen_mha_launch(g->stream,&p,
            b[GB_DSA_Q]->data,latent->data,wk->data,wv->data,b[GB_Q_LOW]->data,
            b[GB_ATTENDED]->data,b[GB_EXPERT]->data,b[GB_HEADS]->data)),e);
        return s==LIE_OK?complete(g,e):s;
    }
#endif
#if LIE_GLM53_INDEX_SCORE_TILE512
    if(sparse && capacity>=LIE_GLM53_INDEX_SCORE_TILE512_MIN_CONTEXT && tokens>512) {
        s=dsa_index_score_tiles(g,b,pool,position,tokens,capacity,e);
        if(s!=LIE_OK)return s;
        return lie_glm53_gpu_latent_prefill(g,b[GB_ATTENDED],b[GB_Q_LOW],
            latent,b[GB_SELECTED],b[GB_EXPERT],position,tokens,capacity,e);
    }
#endif
    if(position+tokens>2048) {
#if LIE_GLM53_INDEX_WMMA
        bool matrix_index=sparse;
        if(sparse) {
            const size_t query_count=(size_t)tokens*4096;
            /* Query packing writes FP16 data to the expert buffer. The
             * latent-plan workspace is a separate sliced layout and is not
             * the capacity of this packed-query region. */
            if(b[GB_EXPERT]->bytes<query_count*sizeof(__half))
                return fail(e,LIE_RESOURCE_LIMIT,"Flash index query workspace is too small");
            hipLaunchKernelGGL(index_pack_query_halves,dim3((query_count+255)/256),
                dim3(256),0,g->stream,b[GB_INDEX_Q]->data,
                reinterpret_cast<__half *>(b[GB_EXPERT]->data),query_count);
            s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
            dsa_launch_index_scores(g->stream,
                b[GB_SCORES]->data,reinterpret_cast<const __half *>(pool->data),
                reinterpret_cast<const __half *>(b[GB_EXPERT]->data),
                b[GB_INDEX_WEIGHTS]->data,position,(unsigned)rows,tokens,
                (position+tokens)/4);
        } else
#endif
#if LIE_GLM53_INDEX_ROW4
        hipLaunchKernelGGL(index_scores_prefill_row4,dim3(((position+tokens)/4+3)/4,tokens),dim3(256),0,g->stream,
            b[GB_SCORES]->data,reinterpret_cast<const __half *>(pool->data),
            b[GB_INDEX_Q]->data,b[GB_INDEX_WEIGHTS]->data,position,(unsigned)rows);
#else
        hipLaunchKernelGGL(index_scores_prefill,dim3((position+tokens)/4,tokens),dim3(256),0,g->stream,
            b[GB_SCORES]->data,reinterpret_cast<const __half *>(pool->data),
            b[GB_INDEX_Q]->data,b[GB_INDEX_WEIGHTS]->data,position,(unsigned)rows);
#endif
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#if LIE_GLM53_INDEX_WMMA
        if(matrix_index) {
#if !LIE_GLM53_INDEX_WMMA_DIRECT_TOPK
            s=index_select_batch_preview(g,b[GB_SELECTED],b[GB_SCORES],
                position,capacity,tokens,e);
            if(s!=LIE_OK)return s;
#if LIE_GLM53_INDEX_WMMA_BOUND
            float *threshold=b[GB_ATTENDED]->data;
#if LIE_GLM53_INDEX_KEYMAX_PARALLEL
            const unsigned key_rows=(position+tokens)/4;
            if(key_rows>=8192) {
                const unsigned key_ctas=std::min<unsigned>((key_rows*128u+4095u)/4096u,1024u);
                float *parts=threshold+tokens+1;
                hipLaunchKernelGGL(index_refine_key_max_parts,dim3(key_ctas),dim3(256),0,
                    g->stream,parts,reinterpret_cast<const __half *>(pool->data),key_rows);
                s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
                hipLaunchKernelGGL(index_refine_key_max_merge,dim3(1),dim3(256),0,
                    g->stream,threshold+tokens,parts,key_ctas);
            } else
#endif
            hipLaunchKernelGGL(index_refine_key_max,dim3(1),dim3(256),0,
                g->stream,threshold+tokens,
                reinterpret_cast<const __half *>(pool->data),(position+tokens)/4);
            s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
            hipLaunchKernelGGL(index_refine_threshold_bound,dim3(tokens),dim3(256),0,
                g->stream,threshold,b[GB_SCORES]->data,
                reinterpret_cast<const int32_t *>(b[GB_SELECTED]->data),
                b[GB_INDEX_Q]->data,b[GB_INDEX_WEIGHTS]->data,threshold+tokens,
                position,(unsigned)rows);
#else
            hipLaunchKernelGGL(index_refine_threshold,dim3(tokens),dim3(1),0,
                g->stream,b[GB_ATTENDED]->data,b[GB_SCORES]->data,
                reinterpret_cast<const int32_t *>(b[GB_SELECTED]->data),
                position,(unsigned)rows);
#endif
            s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
            hipLaunchKernelGGL(index_count_candidates,dim3(tokens),dim3(256),0,
                g->stream,reinterpret_cast<unsigned *>(b[GB_HEADS]->data),
                b[GB_SCORES]->data,b[GB_ATTENDED]->data,position,(unsigned)rows);
            s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#endif
            hipLaunchKernelGGL(index_refine_scores,
                dim3(std::min<unsigned>(((position+tokens)/4+7)/8,
                    LIE_GLM53_INDEX_REFINE_CTA_CAP),tokens),
                dim3(256),0,g->stream,b[GB_SCORES]->data,
                reinterpret_cast<const __half *>(pool->data),b[GB_INDEX_Q]->data,
                b[GB_INDEX_WEIGHTS]->data,b[GB_ATTENDED]->data,
                position,(unsigned)rows);
            s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
#endif
        }
#endif
    }
    s=lie_glm53_gpu_index_select_batch(g,b[GB_SELECTED],b[GB_SCORES],
        position,capacity,tokens,e);
    if(s!=LIE_OK)return s;
#if LIE_GLM53_DSA_VERIFY_SPLIT
    if(verify && tokens>=2 && position+tokens>2048) {
        const size_t scratch=(size_t)tokens*64*LIE_GLM53_DSA_VERIFY_SPLITS*(512+2)*sizeof(float);
        if(!has(g,b[GB_EXPERT],scratch,true) || overlaps(b[GB_EXPERT],latent) ||
           overlaps(b[GB_EXPERT],pool) || overlaps(b[GB_EXPERT],tail) ||
           overlaps(b[GB_EXPERT],norm) || overlaps(b[GB_EXPERT],bias) || overlaps(b[GB_EXPERT],ape))
            return fail(e,LIE_INVALID,"Invalid GLM multi-query DSA partial workspace");
        for(unsigned i=0;i<GB_BUFFERS;++i)
            if(i!=GB_EXPERT && overlaps(b[GB_EXPERT],b[i]))
                return fail(e,LIE_INVALID,"Aliased GLM multi-query DSA partial workspace");
        hipLaunchKernelGGL(latent_verify_partial,dim3(kVerifyHeadPairs,LIE_GLM53_DSA_VERIFY_SPLITS,tokens),dim3(256),0,g->stream,
            b[GB_EXPERT]->data,b[GB_Q_LOW]->data,
            reinterpret_cast<const __half *>(latent->data),
            reinterpret_cast<const int32_t *>(b[GB_SELECTED]->data),position,tokens);
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
        hipLaunchKernelGGL(latent_verify_combine,dim3(64,tokens),dim3(256),0,g->stream,
            b[GB_ATTENDED]->data,b[GB_EXPERT]->data,tokens);
        s=checked(g,hipGetLastError(),e);return s==LIE_OK?complete(g,e):s;
    }
#else
    (void)verify;
#endif
    if(sparse)return lie_glm53_gpu_latent_prefill(g,b[GB_ATTENDED],b[GB_Q_LOW],
        latent,b[GB_SELECTED],b[GB_EXPERT],position,tokens,capacity,e);
    hipLaunchKernelGGL(latent_attention_pairs,dim3(32,tokens),dim3(256),0,g->stream,
        b[GB_ATTENDED]->data,b[GB_Q_LOW]->data,reinterpret_cast<const __half *>(latent->data),
        reinterpret_cast<const int32_t *>(b[GB_SELECTED]->data),position);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_dsa_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    return dsa_batch(g,b,latent,pool,tail,tail_history,norm,bias,ape,nullptr,nullptr,false,false,false,
        position,tokens,capacity,e);
}
extern "C" lie_status lie_glm53_gpu_dsa_verify_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,const lie_glm53_gpu_buffer *norm,
    const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,
    uint32_t position,uint32_t tokens,uint32_t capacity,lie_error *e) {
    return dsa_batch(g,b,latent,pool,tail,tail_history,norm,bias,ape,nullptr,nullptr,
        false,false,true,position,tokens,capacity,e);
}
extern "C" lie_status lie_glm53_gpu_dsa_sparse_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    return dsa_batch(g,b,latent,pool,tail,tail_history,norm,bias,ape,nullptr,nullptr,false,true,false,
        position,tokens,capacity,e);
}
extern "C" lie_status lie_glm53_gpu_dsa_mha_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,const lie_glm53_gpu_buffer *wk,
    const lie_glm53_gpu_buffer *wv,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *e) {
    return dsa_batch(g,b,latent,pool,tail,tail_history,norm,bias,ape,wk,wv,true,false,false,
        position,tokens,capacity,e);
}
