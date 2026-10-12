/* SPDX-License-Identifier: MIT */
/* Qwen SmallGemm token grouping and Gufo DeepSeek HC scheduling were reviewed
 * at pin f783fedb. Retain LIE's BF16 weights, F32 activations, explicit FMA
 * lane/column order, zero-initialized collapse and exact20-pass split body.
 * Gufo's fused RMS tree and initial-product collapse are not substituted.
 * These source candidates have no GPU/numerical/performance qualification. */
template<unsigned GROUP_TOKENS>
__global__ static void bf16_group(float *out,const unsigned char *w,
    const float *x,unsigned k,unsigned m,unsigned tokens) {
    unsigned lane=threadIdx.x&31,row=blockIdx.x*8+(threadIdx.x>>5);
    if(row>=m)return;
    unsigned first=blockIdx.y*GROUP_TOKENS;
    const unsigned char *weight=w+(size_t)row*k*2;
    float sum[GROUP_TOKENS]={};
    for(unsigned i=lane;i<k;i+=32) {
        float v=original_value(weight,30,i);
#pragma unroll
        for(unsigned token=0;token<GROUP_TOKENS;++token)if(first+token<tokens)
            sum[token]=fmaf(v,x[(size_t)(first+token)*k+i],sum[token]);
    }
#pragma unroll
    for(unsigned token=0;token<GROUP_TOKENS;++token) {
        float result=warp_sum_f32(sum[token]);
        if(!lane && first+token<tokens)out[(size_t)(first+token)*m+row]=result;
    }
}
extern "C" lie_status lie_glm53_gpu_bf16_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens) || !k || k>16384 || k%32 || !m || m>4096 ||
       !has(g,out,(size_t)tokens*m*4,true) ||
       !has(g,w,(size_t)m*k*2) || !has(g,x,(size_t)tokens*k*4) ||
       (reinterpret_cast<uintptr_t>(w->data)&1) || (reinterpret_cast<uintptr_t>(x->data)&3) ||
       overlaps(out,w) || overlaps(out,x) || overlaps(out,g->routes_buffer) ||
       overlaps(w,g->routes_buffer) || overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash grouped BF16 projection");
#if LIE_GLM53_BF16_GROUP8
    const bool index_shape=(k==1536 && m==4096) ||
        (k==4096 && (m==128 || m==32));
    if(index_shape) {
        hipLaunchKernelGGL(bf16_group<8>,dim3((m+7)/8,(tokens+7)/8),dim3(256),0,g->stream,
            out->data,reinterpret_cast<const unsigned char *>(w->data),x->data,k,m,tokens);
    } else
#endif
        hipLaunchKernelGGL(bf16_group<4>,dim3((m+7)/8,(tokens+3)/4),dim3(256),0,g->stream,
            out->data,reinterpret_cast<const unsigned char *>(w->data),x->data,k,m,tokens);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_bf16_matrix(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)out;(void)w;(void)k;(void)m;(void)x;(void)tokens;
    return fail(e,LIE_UNSUPPORTED,"Flash BF16 matrix candidate is not compiled");
#else
    if(!batch_count(tokens) || !k || k>16384 || k%32 || !m || m>4096 ||
       !has(g,out,(size_t)tokens*m*4,true) || !has(g,w,(size_t)m*k*2) ||
       !has(g,x,(size_t)tokens*k*4) || (reinterpret_cast<uintptr_t>(out->data)&3) ||
       (reinterpret_cast<uintptr_t>(w->data)&15) || (reinterpret_cast<uintptr_t>(x->data)&15) ||
       overlaps(out,w) || overlaps(out,x) || overlaps(out,g->routes_buffer) ||
       overlaps(w,g->routes_buffer) || overlaps(x,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash BF16 matrix buffers");
    s=checked(g,static_cast<hipError_t>(lie_glm53_bf16_matrix_launch(g->stream,
        out->data,w->data,x->data,k,m,tokens)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
__device__ __forceinline__ static void hc_coefficients(float *out,const float *mix,
    const float *scale,const float *base) {
#include "hc_split_body.hip.inc"
}
__global__ static void hc_split_collapse(float *out,float *split,const float *mix,
    const float *residual,const float *scale,const float *base) {
    unsigned token=blockIdx.x,tid=threadIdx.x;
    __shared__ float coefficients[24];
    if(!tid)hc_coefficients(coefficients,mix+(size_t)token*24,scale,base);
    __syncthreads();
    if(tid<24)split[(size_t)token*24+tid]=coefficients[tid];
    for(unsigned d=tid*4;d<4096;d+=blockDim.x*4) {
        float4 sum=make_float4(0,0,0,0);
        for(unsigned h=0;h<4;++h) {
            float4 v=*reinterpret_cast<const float4 *>(residual+((size_t)token*4+h)*4096+d);
            sum.x+=v.x*coefficients[h];sum.y+=v.y*coefficients[h];
            sum.z+=v.z*coefficients[h];sum.w+=v.w*coefficients[h];
        }
        *reinterpret_cast<float4 *>(out+(size_t)token*4096+d)=sum;
    }
}
#if LIE_GLM53_HC_FUSED_DECODE
/* Decode mHC fusion keeps the projection parallel across K slices. Each CTA
 * emits one (row, slice) dot and row zero also emits the input RMS partial.
 * The following collapse CTA grid reduces those small partial rows while
 * deriving coefficients, avoiding the separate input-RMS and projection
 * launches without serializing 24 outputs into one CTA. */
static constexpr unsigned kHcDecodeSlices=8;
static constexpr unsigned kHcDecodeSliceSize=16384/kHcDecodeSlices;
static constexpr unsigned kHcDecodePartialCount=24*kHcDecodeSlices+kHcDecodeSlices;
__global__ static void hc_decode_projection_partials(const float *residual,
    const unsigned char *fn,float *partials) {
    const unsigned row=blockIdx.y,slice=blockIdx.x,tid=threadIdx.x;
    const unsigned lane=tid&31u,wave=tid>>5;
    const unsigned begin=slice*kHcDecodeSliceSize,end=begin+kHcDecodeSliceSize;
    const uint16_t *weights=reinterpret_cast<const uint16_t *>(fn)+(size_t)row*16384;
    float dot=0.0f,squares=0.0f;
    for(unsigned i=begin+tid;i<end;i+=blockDim.x) {
        const float x=residual[i];
        const float w=__uint_as_float((uint32_t)weights[i]<<16);
        dot=fmaf(w,x,dot);
        if(row==0)squares=fmaf(x,x,squares);
    }
    __shared__ float wave_dots[8],wave_squares[8];
    dot=warp_sum_f32(dot);
    if(row==0)squares=warp_sum_f32(squares);
    if(!lane) {
        wave_dots[wave]=dot;
        if(row==0)wave_squares[wave]=squares;
    }
    __syncthreads();
    if(!tid) {
        float total=0.0f;
#pragma unroll
        for(unsigned w=0;w<8;++w)total+=wave_dots[w];
        partials[(size_t)row*kHcDecodeSlices+slice]=total;
        if(row==0) {
            total=0.0f;
#pragma unroll
            for(unsigned w=0;w<8;++w)total+=wave_squares[w];
            partials[(size_t)24*kHcDecodeSlices+slice]=total;
        }
    }
}
__global__ static void hc_decode_collapse_partials(float *collapsed,float *split,
    const float *residual,const float *partials,const float *scale,const float *base) {
    __shared__ float coefficients[24];
    if(!threadIdx.x) {
        float mix[24],input_sq=0.0f;
#pragma unroll
        for(unsigned s=0;s<kHcDecodeSlices;++s)
            input_sq+=partials[(size_t)24*kHcDecodeSlices+s];
        const float input_inv=rsqrtf(input_sq/16384.0f+1.0e-5f);
#pragma unroll
        for(unsigned j=0;j<24;++j) {
            float dot=0.0f;
#pragma unroll
            for(unsigned s=0;s<kHcDecodeSlices;++s)
                dot+=partials[(size_t)j*kHcDecodeSlices+s];
            mix[j]=dot*input_inv;
        }
        hc_coefficients(coefficients,mix,scale,base);
        if(blockIdx.x==0)
#pragma unroll
            for(unsigned j=0;j<24;++j)split[j]=coefficients[j];
    }
    __syncthreads();
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<4096) {
        float sum=0.0f;
#pragma unroll
        for(unsigned h=0;h<4;++h)
            sum+=residual[(size_t)h*4096+i]*coefficients[h];
        collapsed[i]=sum;
    }
}
extern "C" lie_status lie_glm53_gpu_hc_fused_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *collapsed,lie_glm53_gpu_buffer *split,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *residual,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    const lie_glm53_gpu_buffer *b[]={collapsed,split,scratch,residual,fn,scale,base};
    const size_t bytes[]={4096ull*4,24ull*4,kHcDecodePartialCount*4ull,
        16384ull*4,24ull*16384*2,3ull*4,24ull*4};
    for(unsigned i=0;i<7;++i) {
        const int writable=i<3;
        const uintptr_t alignment=(i==0 || i==3)?15u:(i==4?1u:3u);
        if(!has(g,b[i],bytes[i],writable) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&alignment) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid fused mHC decode extent");
        for(unsigned j=0;j<i;++j)if(overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased fused mHC decode buffers");
    }
    hipLaunchKernelGGL(hc_decode_projection_partials,dim3(kHcDecodeSlices,24),
        dim3(256),0,g->stream,residual->data,
        reinterpret_cast<const unsigned char *>(fn->data),scratch->data);
    hipLaunchKernelGGL(hc_decode_collapse_partials,dim3(16),dim3(256),0,g->stream,
        collapsed->data,split->data,residual->data,scratch->data,scale->data,base->data);
    return complete(g,e);
}
#endif
#if LIE_GLM53_HC_FUSED_PREFILL
__device__ __forceinline__ static float4 hc_fused_bf16x4(const unsigned char *fn,
    unsigned row,unsigned column4) {
    const uint2 p=reinterpret_cast<const uint2 *>(fn+(size_t)row*32768)[column4];
    return make_float4(__uint_as_float((p.x&0xffffu)<<16),
        __uint_as_float(p.x&0xffff0000u),
        __uint_as_float((p.y&0xffffu)<<16),
        __uint_as_float(p.y&0xffff0000u));
}
/* Kyojin's two-pass mHC schedule, translated to the original BF16 projection
 * matrix and LIE's F32 residual/norm output. Partial rows contain the 24 raw
 * FN dots plus the flattened residual sum of squares. */
__global__ static void hc_fused_partials(const float *residual,const unsigned char *fn,
    float *partials,uint32_t chunks,uint32_t chunk_cols) {
    constexpr unsigned M=24;
    const unsigned token=blockIdx.y,chunk=blockIdx.x,lane=threadIdx.x&31,
        warp=threadIdx.x>>5;
    const unsigned c0=chunk*chunk_cols,c1=min(c0+chunk_cols,16384u);
    const float4 *x4=reinterpret_cast<const float4 *>(residual+(size_t)token*16384);
    float acc[M+1];
#pragma unroll
    for(unsigned j=0;j<=M;++j)acc[j]=0.0f;
    for(unsigned c=c0/4+threadIdx.x;c<c1/4;c+=64) {
        const float4 x=x4[c];
        acc[M]=fmaf(x.x,x.x,acc[M]);acc[M]=fmaf(x.y,x.y,acc[M]);
        acc[M]=fmaf(x.z,x.z,acc[M]);acc[M]=fmaf(x.w,x.w,acc[M]);
#pragma unroll
        for(unsigned j=0;j<M;++j) {
            float4 v=hc_fused_bf16x4(fn,j,c);
            float dot=fmaf(x.x,v.x,fmaf(x.y,v.y,fmaf(x.z,v.z,x.w*v.w)));
            acc[j]+=dot;
        }
    }
    __shared__ float warp_sums[2][M+1];
#pragma unroll
    for(unsigned j=0;j<=M;++j) {
        float v=warp_sum_f32(acc[j]);
        if(!lane)warp_sums[warp][j]=v;
    }
    __syncthreads();
    if(warp==0)for(unsigned j=lane;j<=M;j+=32)
        partials[((size_t)token*chunks+chunk)*(M+1)+j]=warp_sums[0][j]+warp_sums[1][j];
}
/* Kyojin's one-pass regime: when chunk planning yields one projection partial
 * per row, the owning CTA can reduce it and finish mHC/RMS without a ticket or
 * cross-CTA synchronization. The first two waves project; eight waves then
 * preserve LIE's consumer-RMS reduction and write the F32 result. */
__global__ static void hc_fused_onepass(float *out,float *split,const float *residual,
    const unsigned char *fn,const float *scale,const float *base,const float *norm) {
    const unsigned token=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    __shared__ float projection_waves[2][25],mix[24],coeff[24],rms_waves[8],inv_norm;
    if(tid<64) {
        float acc[25];
#pragma unroll
        for(unsigned j=0;j<25;++j)acc[j]=0.0f;
        const float4 *x4=reinterpret_cast<const float4 *>(residual+(size_t)token*16384);
        for(unsigned c=tid;c<4096;c+=64) {
            const float4 x=x4[c];
            acc[24]=fmaf(x.x,x.x,acc[24]);acc[24]=fmaf(x.y,x.y,acc[24]);
            acc[24]=fmaf(x.z,x.z,acc[24]);acc[24]=fmaf(x.w,x.w,acc[24]);
#pragma unroll
            for(unsigned j=0;j<24;++j) {
                float4 v=hc_fused_bf16x4(fn,j,c);
                acc[j]+=fmaf(x.x,v.x,fmaf(x.y,v.y,fmaf(x.z,v.z,x.w*v.w)));
            }
        }
#pragma unroll
        for(unsigned j=0;j<25;++j) {
            float v=warp_sum_f32(acc[j]);
            if(!lane)projection_waves[warp][j]=v;
        }
    }
    __syncthreads();
    if(!tid) {
        float sums[25];
        for(unsigned j=0;j<25;++j)sums[j]=projection_waves[0][j]+projection_waves[1][j];
        float inv=rsqrtf(sums[24]/16384.0f+1.0e-5f);
        for(unsigned j=0;j<24;++j)mix[j]=sums[j]*inv;
        hc_coefficients(coeff,mix,scale,base);
        for(unsigned j=0;j<24;++j)split[(size_t)token*24+j]=coeff[j];
    }
    __syncthreads();
    const float *r=residual+(size_t)token*16384;
    float local_sq=0.0f;
    if(tid<256)for(unsigned d=tid;d<4096;d+=256) {
        float v=0.0f;
#pragma unroll
        for(unsigned h=0;h<4;++h)v+=r[(size_t)h*4096+d]*coeff[h];
        local_sq=fmaf(v,v,local_sq);
    }
    if(tid<256) {
        float wave=warp_sum_f32(local_sq);
        if(!lane)rms_waves[warp]=wave;
    }
    __syncthreads();
    if(!tid) {
        float total=0.0f;
        for(unsigned w=0;w<8;++w)total+=rms_waves[w];
        inv_norm=rsqrtf(total/4096.0f+1.0e-5f);
    }
    __syncthreads();
    if(tid<256)for(unsigned d=tid;d<4096;d+=256) {
        float v=0.0f;
#pragma unroll
        for(unsigned h=0;h<4;++h)v+=r[(size_t)h*4096+d]*coeff[h];
        out[(size_t)token*4096+d]=v*inv_norm*norm[d];
    }
}
#if LIE_GLM53_HC_APPLY_FUSED_PREFILL
/* Kyojin's single-chunk apply+next-mix fusion. The previous attention split
 * is copied to shared memory before the same per-token split row is replaced
 * by the FFN mHC coefficients. Expanded streams are computed on demand, so
 * no 16K intermediate is written or reread. */
__global__ static void hc_apply_fused_onepass(float *out,float *split,
    const float *residual,const float *block,const unsigned char *fn,
    const float *scale,const float *base,const float *norm) {
    const unsigned token=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    __shared__ float apply_coeff[24],projection_waves[2][25];
    __shared__ float mix[24],coeff[24],rms_waves[8],inv_norm;
    if(!tid)for(unsigned j=0;j<24;++j)apply_coeff[j]=split[(size_t)token*24+j];
    __syncthreads();
    if(tid<64) {
        float acc[25];
#pragma unroll
        for(unsigned j=0;j<25;++j)acc[j]=0.0f;
        for(unsigned c=tid;c<4096;c+=64) {
            const unsigned h=c/1024,d=(c%1024)*4;
            const size_t row=(size_t)token*16384+d;
            float4 old[4];
#pragma unroll
            for(unsigned g=0;g<4;++g)
                old[g]=*reinterpret_cast<const float4 *>(residual+row+(size_t)g*4096);
            const float4 y=*reinterpret_cast<const float4 *>(block+(size_t)token*4096+d);
            float4 v=make_float4(y.x*apply_coeff[4+h],y.y*apply_coeff[4+h],
                y.z*apply_coeff[4+h],y.w*apply_coeff[4+h]);
#pragma unroll
            for(unsigned g=0;g<4;++g) {
                const float k=apply_coeff[8+g*4+h];
                v.x=fmaf(k,old[g].x,v.x);v.y=fmaf(k,old[g].y,v.y);
                v.z=fmaf(k,old[g].z,v.z);v.w=fmaf(k,old[g].w,v.w);
            }
            acc[24]=fmaf(v.x,v.x,acc[24]);acc[24]=fmaf(v.y,v.y,acc[24]);
            acc[24]=fmaf(v.z,v.z,acc[24]);acc[24]=fmaf(v.w,v.w,acc[24]);
#pragma unroll
            for(unsigned j=0;j<24;++j) {
                const float4 w=hc_fused_bf16x4(fn,j,c);
                acc[j]+=fmaf(v.x,w.x,fmaf(v.y,w.y,fmaf(v.z,w.z,v.w*w.w)));
            }
        }
#pragma unroll
        for(unsigned j=0;j<25;++j) {
            float v=warp_sum_f32(acc[j]);
            if(!lane)projection_waves[warp][j]=v;
        }
    }
    __syncthreads();
    if(!tid) {
        float sums[25];
        for(unsigned j=0;j<25;++j)sums[j]=projection_waves[0][j]+projection_waves[1][j];
        float inv=rsqrtf(sums[24]/16384.0f+1.0e-5f);
        for(unsigned j=0;j<24;++j)mix[j]=sums[j]*inv;
        hc_coefficients(coeff,mix,scale,base);
        for(unsigned j=0;j<24;++j)split[(size_t)token*24+j]=coeff[j];
    }
    __syncthreads();
    const float *r=residual+(size_t)token*16384;
    const float *y=block+(size_t)token*4096;
    float local_sq=0.0f;
    float staged[16];
    /* Stage this thread's 16 collapsed values across the RMS reduction.
     * This avoids repeating apply/mix and a global temporary; inspect VGPR
     * allocation/spills in the device object before judging the tradeoff. */
#pragma unroll
    for(unsigned i=0;i<16;++i)if(tid<256) {
        const unsigned d=tid+256*i;
        float collapsed=0.0f;
#pragma unroll
        for(unsigned h=0;h<4;++h) {
            float v=y[d]*apply_coeff[4+h];
#pragma unroll
            for(unsigned g=0;g<4;++g)
                v=fmaf(apply_coeff[8+g*4+h],r[(size_t)g*4096+d],v);
            collapsed+=v*coeff[h];
        }
        local_sq=fmaf(collapsed,collapsed,local_sq);
        staged[i]=collapsed;
    }
    if(tid<256) {
        const float wave=warp_sum_f32(local_sq);
        if(!lane)rms_waves[warp]=wave;
    }
    __syncthreads();
    if(!tid) {
        float total=0.0f;
        for(unsigned w=0;w<8;++w)total+=rms_waves[w];
        inv_norm=rsqrtf(total/4096.0f+1.0e-5f);
    }
    __syncthreads();
#pragma unroll
    for(unsigned i=0;i<16;++i)if(tid<256) {
        const unsigned d=tid+256*i;
        out[(size_t)token*4096+d]=staged[i]*inv_norm*norm[d];
    }
}
#endif
__global__ static void hc_fused_finalize(float *out,float *split,const float *residual,
    const float *partials,uint32_t chunks,const float *scale,const float *base,
    const float *norm) {
    const unsigned token=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    __shared__ float mix[24],coeff[24],warp_sq[8],inv_norm;
    if(!tid) {
        float sums[25]={};
        for(unsigned c=0;c<chunks;++c)for(unsigned j=0;j<25;++j)
            sums[j]+=partials[((size_t)token*chunks+c)*25+j];
        const float inv=rsqrtf(sums[24]/16384.0f+1.0e-5f);
        for(unsigned j=0;j<24;++j)mix[j]=sums[j]*inv;
        hc_coefficients(coeff,mix,scale,base);
        for(unsigned j=0;j<24;++j)split[(size_t)token*24+j]=coeff[j];
    }
    __syncthreads();
    const float *r=residual+(size_t)token*16384;
    float local_sq=0.0f;
    for(unsigned d=tid;d<4096;d+=256) {
        float v=0.0f;
#pragma unroll
        for(unsigned h=0;h<4;++h)v+=r[(size_t)h*4096+d]*coeff[h];
        local_sq=fmaf(v,v,local_sq);
    }
    float wave=warp_sum_f32(local_sq);
    if(!lane)warp_sq[warp]=wave;
    __syncthreads();
    float total=lane<8?warp_sq[lane]:0.0f;
    total=warp_sum_f32(total);
    if(!tid)inv_norm=rsqrtf(total/4096.0f+1.0e-5f);
    __syncthreads();
    float *y=out+(size_t)token*4096;
    for(unsigned d=tid;d<4096;d+=256) {
        float v=0.0f;
#pragma unroll
        for(unsigned h=0;h<4;++h)v+=r[(size_t)h*4096+d]*coeff[h];
        y[d]=v*inv_norm*norm[d];
    }
}
#if LIE_GLM53_HC_APPLY_FUSED_PREFILL
extern "C" lie_status lie_glm53_gpu_hc_apply_fused_prefill(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *block,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,const lie_glm53_gpu_buffer *norm,
    uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!tokens || tokens>4096)
        return fail(e,LIE_INVALID,"Invalid fused mHC apply token count");
    uint32_t target=512u/tokens;
    if(!target)target=1;if(target>128)target=128;
    uint32_t target_cols=(16384u+target-1)/target;
    uint32_t chunk_cols=((target_cols+255u)/256u)*256u;
    uint32_t chunks=(16384u+chunk_cols-1)/chunk_cols;
    if(chunks!=1)return fail(e,LIE_UNSUPPORTED,"Fused mHC apply requires one projection chunk");
    const lie_glm53_gpu_buffer *b[]={out,split,residual,block,fn,scale,base,norm};
    const size_t bytes[]={tokens*4096ull,tokens*96ull,tokens*65536ull,
        tokens*16384ull,24ull*16384ull*2ull,12ull,96ull,4096ull*4ull};
    for(unsigned i=0;i<8;++i) {
        const uintptr_t alignment=(i==0 || i==2 || i==3)?15u:(i==4?7u:3u);
        if(!has(g,b[i],bytes[i],i<2) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&alignment) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid fused mHC apply extent");
        for(unsigned j=0;j<i;++j)if(overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased fused mHC apply buffers");
    }
    hipLaunchKernelGGL(hc_apply_fused_onepass,dim3(tokens),dim3(288),0,g->stream,
        out->data,split->data,residual->data,block->data,
        reinterpret_cast<const unsigned char *>(fn->data),scale->data,base->data,norm->data);
    return complete(g,e);
}
#endif
#endif
extern "C" lie_status lie_glm53_gpu_hc_pre_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *mix,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens))return fail(e,LIE_INVALID,"Invalid Flash fused mHC token count");
    const lie_glm53_gpu_buffer *b[]={out,split,mix,residual,scale,base};
    const size_t bytes[]={tokens*16384ull,tokens*96ull,tokens*96ull,tokens*65536ull,12,96};
    for(unsigned i=0;i<6;++i) {
        if(!has(g,b[i],bytes[i],i<2) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&((i==0 || i==3)?15:3)) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash fused mHC buffers");
        for(unsigned j=0;j<i;++j)if(overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased Flash fused mHC buffers");
    }
    hipLaunchKernelGGL(hc_split_collapse,dim3(tokens),dim3(256),0,g->stream,
        out->data,split->data,mix->data,residual->data,scale->data,base->data);
    return complete(g,e);
}
#if LIE_GLM53_HC_FUSED_PREFILL
extern "C" lie_status lie_glm53_gpu_hc_fused_prefill(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *fn,
    const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,
    const lie_glm53_gpu_buffer *norm,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!batch_count(tokens))return fail(e,LIE_INVALID,"Invalid fused mHC prefill token count");
    uint32_t target=512u/tokens;if(!target)target=1;if(target>128)target=128;
    uint32_t target_cols=(16384u+target-1)/target;
    uint32_t chunk_cols=((target_cols+255u)/256u)*256u;
    uint32_t chunks=(16384u+chunk_cols-1)/chunk_cols;
    const size_t partial_bytes=(size_t)tokens*chunks*25u*4u;
    const lie_glm53_gpu_buffer *b[]={out,split,residual,fn,scale,base,norm};
    const size_t bytes[]={tokens*4096ull,tokens*96ull,tokens*65536ull,
        24ull*16384ull*2ull,12ull,96ull,4096ull*4ull};
    for(unsigned i=0;i<7;++i) {
        const uintptr_t alignment=(i==0 || i==2)?15u:(i==3?7u:3u);
        if(!has(g,b[i],bytes[i],i<2) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&alignment) ||
           overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid fused mHC prefill extent");
        for(unsigned j=0;j<i;++j)if(overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased fused mHC prefill buffers");
    }
    if(chunks>1) {
        if(!has(g,scratch,partial_bytes,true) ||
           (reinterpret_cast<uintptr_t>(scratch->data)&3) || overlaps(scratch,g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid fused mHC partial workspace");
        for(unsigned i=0;i<7;++i)if(overlaps(scratch,b[i]))
            return fail(e,LIE_INVALID,"Aliased fused mHC partial workspace");
    }
    if(chunks==1)
        hipLaunchKernelGGL(hc_fused_onepass,dim3(tokens),dim3(288),0,g->stream,
            out->data,split->data,residual->data,
            reinterpret_cast<const unsigned char *>(fn->data),scale->data,base->data,norm->data);
    else {
        hipLaunchKernelGGL(hc_fused_partials,dim3(chunks,tokens),dim3(64),0,g->stream,
            residual->data,reinterpret_cast<const unsigned char *>(fn->data),scratch->data,
            chunks,chunk_cols);
        hipLaunchKernelGGL(hc_fused_finalize,dim3(tokens),dim3(256),0,g->stream,
            out->data,split->data,residual->data,scratch->data,chunks,scale->data,
            base->data,norm->data);
    }
    return complete(g,e);
}
#endif
__global__ static void hc_expand_vec4(float *out,const float *block,
    const float *residual,const float *split) {
    unsigned token=blockIdx.y,d=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    const size_t row=(size_t)token*4096,hc=(size_t)token*16384;
    float4 v=*reinterpret_cast<const float4 *>(block+row+d),r[4];
    for(unsigned src=0;src<4;++src)
        r[src]=*reinterpret_cast<const float4 *>(residual+hc+(size_t)src*4096+d);
    const float *coefficients=split+(size_t)token*24;
    for(unsigned h=0;h<4;++h) {
        float post=coefficients[4+h];
        float4 sum=make_float4(v.x*post,v.y*post,v.z*post,v.w*post);
        for(unsigned src=0;src<4;++src) {
            float c=coefficients[8+src*4+h];
            sum.x+=c*r[src].x;sum.y+=c*r[src].y;
            sum.z+=c*r[src].z;sum.w+=c*r[src].w;
        }
        *reinterpret_cast<float4 *>(out+hc+(size_t)h*4096+d)=sum;
    }
}
