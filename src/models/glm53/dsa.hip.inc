/* SPDX-License-Identifier: MIT */
/* No-RoPE GLM DSA operator graph, original latent/key F16 cache precision. */
#ifndef LIE_GLM53_DSA_DECODE_SPLIT
#define LIE_GLM53_DSA_DECODE_SPLIT 0
#endif
#ifndef LIE_GLM53_DSA_DECODE_PAIR_HEADS
#define LIE_GLM53_DSA_DECODE_PAIR_HEADS 0
#endif
__global__ static void latent_store(__half *cache,const float *x,unsigned pos) {
    pos+=blockIdx.x;x+=static_cast<size_t>(blockIdx.x)*512;
    unsigned i=threadIdx.x;
    if(i<512)cache[static_cast<size_t>(pos)*512+i]=__float2half_rn(x[i]);
}
extern "C" lie_status lie_glm53_gpu_store_latent(lie_glm53_gpu *g,lie_glm53_gpu_buffer *cache,const lie_glm53_gpu_buffer *x,uint32_t pos,uint32_t cap,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!cap || cap>1048576 || pos>=cap || !has(g,cache,cap*1024ull,true) || !has(g,x,512*4) || overlaps(cache,x))return fail(e,LIE_INVALID,"Invalid GLM latent frontier");
    hipLaunchKernelGGL(latent_store,dim3(1),dim3(512),0,g->stream,reinterpret_cast<__half *>(cache->data),x->data,pos);
    return complete(g,e);
}
__global__ static void index_pool(__half *pool,float *tail,const float *raw,const float *gate,const float *norm,const float *bias,const uint16_t *ape,unsigned pos) {
    unsigned d=threadIdx.x,r=pos%4;
    if(r!=3) { tail[r*128+d]=raw[d];tail[512+r*128+d]=gate[d];return; }
    __shared__ float means[4],inverse[4];
    if(d<4) {
        float mean=0,squared=0;
        for(unsigned j=0;j<128;++j)mean+=d==3?raw[j]:tail[d*128+j];mean/=128;
        for(unsigned j=0;j<128;++j) { float delta=(d==3?raw[j]:tail[d*128+j])-mean;squared=fmaf(delta,delta,squared); }
        means[d]=mean;inverse[d]=rsqrtf(squared/128+1e-6f);
    }
    __syncthreads();
    float weights[4],maximum=-INFINITY,total=0;
    for(unsigned row=0;row<4;++row) {
        weights[row]=(row==3?gate[d]:tail[512+row*128+d])+__uint_as_float(static_cast<uint32_t>(ape[row*128+d])<<16);
        maximum=fmaxf(maximum,weights[row]);
    }
    for(unsigned row=0;row<4;++row) {weights[row]=expf(weights[row]-maximum);total+=weights[row];}
    float pooled=0;
    for(unsigned row=0;row<4;++row) {
        float x=((row==3?raw[d]:tail[row*128+d])-means[row])*inverse[row]*norm[d]+bias[d];
        pooled=fmaf(weights[row]/total,x,pooled);
    }
    pool[static_cast<size_t>(pos/4)*128+d]=__float2half_rn(pooled);
}
extern "C" lie_status lie_glm53_gpu_pool(lie_glm53_gpu *g,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,const lie_glm53_gpu_buffer *raw,const lie_glm53_gpu_buffer *gate,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,uint32_t pos,uint32_t cap,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    size_t bytes=static_cast<size_t>(cap/4 ? cap/4 : 1)*256;
    if(!cap || cap>1048576 || pos>=cap || !has(g,pool,bytes,true) || !has(g,tail,1024*4,true) || !has(g,raw,128*4) || !has(g,gate,128*4) || !has(g,norm,128*4) || !has(g,bias,128*4) || !has(g,ape,4*128*2))return fail(e,LIE_INVALID,"Invalid GLM index pool frontier");
    const lie_glm53_gpu_buffer *all[]={pool,tail,raw,gate,norm,bias,ape};
    for(unsigned i=0;i<2;++i)for(unsigned j=i+1;j<7;++j)if(overlaps(all[i],all[j]))return fail(e,LIE_INVALID,"Aliased GLM index pool buffers");
    hipLaunchKernelGGL(index_pool,dim3(1),dim3(128),0,g->stream,reinterpret_cast<__half *>(pool->data),tail->data,raw->data,gate->data,norm->data,bias->data,reinterpret_cast<const uint16_t *>(ape->data),pos);
    return complete(g,e);
}
__global__ static void index_scores(float *scores,const __half *pool,const float *q,const float *weights,unsigned position,unsigned score_stride) {
    if(score_stride) {
        unsigned t=blockIdx.y,visible=position+t+1;
        if(visible<=2048 || blockIdx.x>=visible/4)return;
        scores+=static_cast<size_t>(t)*score_stride;q+=static_cast<size_t>(t)*4096;weights+=static_cast<size_t>(t)*32;
    }
    unsigned row=blockIdx.x,tid=threadIdx.x;__shared__ float partial[128];float score=0;
    for(unsigned h=0;h<32;++h) {
        partial[tid]=q[h*128+tid]*__half2float(pool[static_cast<size_t>(row)*128+tid]);__syncthreads();
        for(unsigned stride=64;stride;stride>>=1) { if(tid<stride)partial[tid]+=partial[tid+stride];__syncthreads(); }
        if(!tid)score+=fmaxf(partial[0]/64,0)*weights[h];__syncthreads();
    }
    if(!tid)scores[row]=score;
}
__global__ static void index_select(int32_t *selected,float *scores,unsigned visible,unsigned score_stride) {
    if(score_stride) {
        unsigned t=blockIdx.x;visible+=t+1;
        selected+=static_cast<size_t>(t)*2051;scores+=static_cast<size_t>(t)*score_stride;
    }
    if(visible<=2048) {for(unsigned i=0;i<visible;++i)selected[i]=static_cast<int32_t>(i);return;}
    unsigned pools=visible/4;
    for(unsigned slot=0;slot<512;++slot) {
        unsigned best=0;for(unsigned row=1;row<pools;++row)if(scores[row]>scores[best])best=row;
        for(unsigned j=0;j<4;++j)selected[slot*4+j]=static_cast<int32_t>(best*4+j);
        scores[best]=-INFINITY;
    }
    for(unsigned j=0;j<3;++j)selected[2048+j]=j<visible%4?static_cast<int32_t>(visible-visible%4+j):-1;
}
extern "C" lie_status lie_glm53_gpu_index(lie_glm53_gpu *g,lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,const lie_glm53_gpu_buffer *pool,const lie_glm53_gpu_buffer *q,const lie_glm53_gpu_buffer *weights,uint32_t visible,uint32_t cap,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;size_t rows=cap/4?cap/4:1;
    if(!cap || cap>1048576 || !visible || visible>cap || !has(g,selected,2051*4,true) || !has(g,scores,rows*4,true) || !has(g,pool,rows*256) || !has(g,q,4096*4) || !has(g,weights,32*4))return fail(e,LIE_INVALID,"Invalid GLM index selection frontier");
    const lie_glm53_gpu_buffer *all[]={selected,scores,pool,q,weights};
    for(unsigned i=0;i<2;++i)for(unsigned j=i+1;j<5;++j)if(overlaps(all[i],all[j]))return fail(e,LIE_INVALID,"Aliased GLM index selection buffers");
    if(visible>2048)hipLaunchKernelGGL(index_scores,dim3(visible/4),dim3(128),0,g->stream,scores->data,reinterpret_cast<const __half *>(pool->data),q->data,weights->data,0,0);
    hipLaunchKernelGGL(index_select,dim3(1),dim3(1),0,g->stream,reinterpret_cast<int32_t *>(selected->data),scores->data,visible,0);
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_index_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    const lie_glm53_gpu_buffer *pool,const lie_glm53_gpu_buffer *q,
    const lie_glm53_gpu_buffer *weights,uint32_t visible,uint32_t cap,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!cap || cap>1048576 || !visible || visible>cap)
        return fail(e,LIE_INVALID,"Invalid GLM decode index frontier");
    const size_t rows=cap/4?cap/4:1;
    const lie_glm53_gpu_buffer *all[]={selected,scores,pool,q,weights};
    const size_t bytes[]={2051*4,rows*4,rows*256,4096*4,32*4};
    /* Validate the entire composition before the score kernel can mutate it. */
    for(unsigned i=0;i<5;++i) {
        if(!has(g,all[i],bytes[i],i<2) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&(i==2?1u:3u)))
            return fail(e,LIE_INVALID,"Invalid GLM decode index buffer");
        for(unsigned j=0;j<i;++j)if((i<2 || j<2) && overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased GLM decode index buffers");
    }
    if(visible>2048) {
#if LIE_GLM53_DECODE_INDEX_WAVE
        /* The prefill wave tree groups the same four F32 products that the
         * original 128-lane reduction joins at strides 64 and 32, then
         * reduces at 16..1 and accumulates heads in ascending order. */
        hipLaunchKernelGGL(index_scores_prefill,dim3(visible/4,1),dim3(256),0,g->stream,
            scores->data,reinterpret_cast<const __half *>(pool->data),
            q->data,weights->data,visible-1,(unsigned)rows);
#else
        hipLaunchKernelGGL(index_scores,dim3(visible/4),dim3(128),0,g->stream,
            scores->data,reinterpret_cast<const __half *>(pool->data),
            q->data,weights->data,0,0);
#endif
        s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    }
    return lie_glm53_gpu_index_select_batch(g,selected,scores,visible-1,cap,1,e);
}
__global__ static void latent_attention(float *out,const float *low,const __half *cache,const int32_t *ids,unsigned visible,unsigned selected_count,unsigned batched) {
    if(batched) {
        unsigned t=blockIdx.y;visible+=t+1;selected_count=visible<=2048?visible:2051;
        out+=static_cast<size_t>(t)*64*512;low+=static_cast<size_t>(t)*64*512;
        ids+=static_cast<size_t>(t)*2051;
    }
    unsigned h=blockIdx.x,tid=threadIdx.x;__shared__ float reduction[256],scores[2051];float maximum=-INFINITY;
    for(unsigned slot=tid;slot<selected_count;slot+=256) {
        int32_t row=ids[slot];float sum=-INFINITY;
        if(row>=0 && static_cast<unsigned>(row)<visible) {
            sum=0;for(unsigned j=0;j<512;++j)sum+=low[h*512+j]*__half2float(cache[static_cast<size_t>(row)*512+j]);sum*=0.0625f;
        }
        scores[slot]=sum;maximum=fmaxf(maximum,sum);
    }
    reduction[tid]=maximum;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {if(tid<stride)reduction[tid]=fmaxf(reduction[tid],reduction[tid+stride]);__syncthreads();}
    maximum=reduction[0];__syncthreads();
    if(!isfinite(maximum)) {for(unsigned j=tid;j<512;j+=256)out[h*512+j]=0;return;}
    float total=0;
    for(unsigned slot=tid;slot<selected_count;slot+=256) {scores[slot]=expf(scores[slot]-maximum);total+=scores[slot];}
    reduction[tid]=total;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {if(tid<stride)reduction[tid]+=reduction[tid+stride];__syncthreads();}
    total=fmaxf(reduction[0],1e-20f);__syncthreads();
    for(unsigned j=tid;j<512;j+=256) {
        float sum=0;
        for(unsigned slot=0;slot<selected_count;++slot) {int32_t row=ids[slot];if(row>=0 && static_cast<unsigned>(row)<visible)sum+=scores[slot]/total*__half2float(cache[static_cast<size_t>(row)*512+j]);}
        out[h*512+j]=sum;
    }
}
extern "C" lie_status lie_glm53_gpu_latent_attention(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *low,const lie_glm53_gpu_buffer *cache,const lie_glm53_gpu_buffer *selected,uint32_t visible,uint32_t cap,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!cap || cap>1048576 || !visible || visible>cap || !has(g,out,64*512*4,true) || !has(g,low,64*512*4) || !has(g,cache,cap*1024ull) || !has(g,selected,2051*4) || overlaps(out,low) || overlaps(out,cache) || overlaps(out,selected))return fail(e,LIE_INVALID,"Invalid GLM latent attention frontier");
    hipLaunchKernelGGL(latent_attention,dim3(64),dim3(256),0,g->stream,out->data,low->data,reinterpret_cast<const __half *>(cache->data),reinterpret_cast<const int32_t *>(selected->data),visible,visible<=2048?visible:2051,0);
    return complete(g,e);
}
#if LIE_GLM53_DSA_DECODE_SPLIT
/* Kyojin's pinned DSA decode splits the selected-key range into independent
 * softmax partials, then combines (m,l,acc). This original-format HIP port
 * keeps LIE's F32 query, F16 latent cache and selected-ID representation. */
#if !LIE_GLM53_DSA_DECODE_PAIR_HEADS
__launch_bounds__(256) __global__ static void latent_attention_split(
    float *scratch,const float *low,const __half *cache,const int32_t *ids,
    unsigned visible,unsigned selected_count) {
    const unsigned h=blockIdx.x,split=blockIdx.y,tid=threadIdx.x;
    const unsigned chunk=(selected_count+LIE_GLM53_DSA_DECODE_SPLITS-1)/
        LIE_GLM53_DSA_DECODE_SPLITS;
    const unsigned first=split*chunk;
    const unsigned last=min(first+chunk,selected_count);
    __shared__ float reduction[256],scores[129];
    const unsigned warp=tid>>5U,lane=tid&31U;
    float qv[16];
#pragma unroll
    for(unsigned d=0;d<16;++d)
        qv[d]=low[(size_t)h*512+lane+d*32];
    float maximum=-INFINITY;
    /* A warp owns one key row and lanes traverse its contiguous latent width.
     * This follows the upstream dot-tile reuse instead of assigning one lane
     * per key and making that lane issue 512 strided scalar loads. */
    for(unsigned base=first;base<last;base+=8) {
        const unsigned slot=base+warp;
        const int32_t row=slot<last?ids[slot]:-1;
        float score=0.0f;
        if(row>=0 && static_cast<unsigned>(row)<visible) {
#pragma unroll
            for(unsigned d=0;d<16;++d)
                score=fmaf(qv[d],__half2float(
                    cache[(size_t)(unsigned)row*512+lane+d*32]),score);
            for(unsigned offset=16;offset;offset>>=1)
                score+=__shfl_down(score,offset,32);
            if(!lane) {
                score*=0.0625f;
                scores[slot-first]=score;
                maximum=fmaxf(maximum,score);
            }
        } else if(!lane && slot<last) scores[slot-first]=-INFINITY;
    }
    __syncthreads();
    reduction[tid]=(lane==0)?maximum:-INFINITY;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]=fmaxf(reduction[tid],reduction[tid+stride]);
        __syncthreads();
    }
    maximum=reduction[0];__syncthreads();
    const size_t partial=(size_t)h*LIE_GLM53_DSA_DECODE_SPLITS+split;
    float *meta=scratch+partial*2;
    float *acc=scratch+(size_t)64*LIE_GLM53_DSA_DECODE_SPLITS*2+partial*512;
    if(!isfinite(maximum)) {
        if(!tid){meta[0]=-INFINITY;meta[1]=0.0f;}
        for(unsigned j=tid;j<512;j+=256)acc[j]=0.0f;
        return;
    }
    float total=0.0f;
    for(unsigned slot=first+tid;slot<last;slot+=256) {
        const unsigned local=slot-first;
        scores[local]=expf(scores[local]-maximum);
        total+=scores[local];
    }
    reduction[tid]=total;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]+=reduction[tid+stride];
        __syncthreads();
    }
    total=reduction[0];__syncthreads();
    if(!tid){meta[0]=maximum;meta[1]=total;}
    for(unsigned j=tid;j<512;j+=256) {
        float sum=0.0f;
        for(unsigned slot=first;slot<last;++slot) {
            const int32_t row=ids[slot];
            if(row>=0 && static_cast<unsigned>(row)<visible)
                sum=fmaf(scores[slot-first],
                    __half2float(cache[(size_t)(unsigned)row*512+j]),sum);
        }
        acc[j]=sum;
    }
}
#endif
#if LIE_GLM53_DSA_DECODE_PAIR_HEADS
/* Kyojin's head-tiled decode principle adapted to original GLM F16 KV.
 * A CTA owns adjacent heads and reads each selected key fragment once. The
 * existing split-combine kernel and scratch ABI remain the control. */
__launch_bounds__(256) __global__ static void latent_attention_split_pair(
    float *scratch,const float *low,const __half *cache,const int32_t *ids,
    unsigned visible,unsigned selected_count) {
    const unsigned head=blockIdx.x*2,split=blockIdx.y,tid=threadIdx.x;
    const unsigned chunk=(selected_count+LIE_GLM53_DSA_DECODE_SPLITS-1)/
        LIE_GLM53_DSA_DECODE_SPLITS;
    const unsigned first=split*chunk,last=min(first+chunk,selected_count);
    const unsigned warp=tid>>5U,lane=tid&31U;
    __shared__ float reduction[2][256],scores[2][129];
    float q0[16],q1[16];
#pragma unroll
    for(unsigned d=0;d<16;++d) {
        q0[d]=low[(size_t)head*512+lane+d*32];
        q1[d]=low[(size_t)(head+1)*512+lane+d*32];
    }
    float maximum0=-INFINITY,maximum1=-INFINITY;
    for(unsigned base=first;base<last;base+=8) {
        const unsigned slot=base+warp;
        const int32_t row=slot<last?ids[slot]:-1;
        float score0=0,score1=0;
        if(row>=0 && static_cast<unsigned>(row)<visible) {
#pragma unroll
            for(unsigned d=0;d<16;++d) {
                const float kv=__half2float(cache[(size_t)(unsigned)row*512+lane+d*32]);
                score0=fmaf(q0[d],kv,score0);
                score1=fmaf(q1[d],kv,score1);
            }
            for(unsigned offset=16;offset;offset>>=1) {
                score0+=__shfl_down(score0,offset,32);
                score1+=__shfl_down(score1,offset,32);
            }
            if(!lane) {
                score0*=0.0625f;score1*=0.0625f;
                scores[0][slot-first]=score0;scores[1][slot-first]=score1;
                maximum0=fmaxf(maximum0,score0);
                maximum1=fmaxf(maximum1,score1);
            }
        } else if(!lane && slot<last) {
            scores[0][slot-first]=-INFINITY;
            scores[1][slot-first]=-INFINITY;
        }
    }
    __syncthreads();
    reduction[0][tid]=lane==0?maximum0:-INFINITY;
    reduction[1][tid]=lane==0?maximum1:-INFINITY;
    __syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride) {
            reduction[0][tid]=fmaxf(reduction[0][tid],reduction[0][tid+stride]);
            reduction[1][tid]=fmaxf(reduction[1][tid],reduction[1][tid+stride]);
        }
        __syncthreads();
    }
    maximum0=reduction[0][0];maximum1=reduction[1][0];
    __syncthreads();
    const size_t partial0=(size_t)head*LIE_GLM53_DSA_DECODE_SPLITS+split;
    const size_t partial1=partial0+LIE_GLM53_DSA_DECODE_SPLITS;
    float *meta0=scratch+partial0*2,*meta1=scratch+partial1*2;
    float *acc0=scratch+(size_t)64*LIE_GLM53_DSA_DECODE_SPLITS*2+partial0*512;
    float *acc1=scratch+(size_t)64*LIE_GLM53_DSA_DECODE_SPLITS*2+partial1*512;
    const bool valid0=isfinite(maximum0),valid1=isfinite(maximum1);
    float total0=0,total1=0;
    for(unsigned slot=first+tid;slot<last;slot+=256) {
        const unsigned local=slot-first;
        if(valid0) {scores[0][local]=expf(scores[0][local]-maximum0);total0+=scores[0][local];}
        if(valid1) {scores[1][local]=expf(scores[1][local]-maximum1);total1+=scores[1][local];}
    }
    reduction[0][tid]=total0;reduction[1][tid]=total1;
    __syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride) {
            reduction[0][tid]+=reduction[0][tid+stride];
            reduction[1][tid]+=reduction[1][tid+stride];
        }
        __syncthreads();
    }
    if(!tid) {
        meta0[0]=maximum0;meta0[1]=valid0?reduction[0][0]:0;
        meta1[0]=maximum1;meta1[1]=valid1?reduction[1][0]:0;
    }
    __syncthreads();
    for(unsigned j=tid;j<512;j+=256) {
        float sum0=0,sum1=0;
        for(unsigned slot=first;slot<last;++slot) {
            const int32_t row=ids[slot];
            if(row>=0 && static_cast<unsigned>(row)<visible) {
                const float kv=__half2float(cache[(size_t)(unsigned)row*512+j]);
                if(valid0)sum0=fmaf(scores[0][slot-first],kv,sum0);
                if(valid1)sum1=fmaf(scores[1][slot-first],kv,sum1);
            }
        }
        acc0[j]=sum0;acc1[j]=sum1;
    }
}
#endif
__launch_bounds__(256) __global__ static void latent_attention_split_combine(
    float *out,const float *scratch) {
    const unsigned h=blockIdx.x,tid=threadIdx.x;
    __shared__ float reduction[256];
    const size_t base=(size_t)h*LIE_GLM53_DSA_DECODE_SPLITS;
    const size_t acc_base=(size_t)64*LIE_GLM53_DSA_DECODE_SPLITS*2+
        base*512;
    float maximum=-INFINITY;
    for(unsigned split=tid;split<LIE_GLM53_DSA_DECODE_SPLITS;split+=256)
        maximum=fmaxf(maximum,scratch[(base+split)*2]);
    reduction[tid]=maximum;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]=fmaxf(reduction[tid],reduction[tid+stride]);
        __syncthreads();
    }
    maximum=reduction[0];__syncthreads();
    if(!isfinite(maximum)) {
        for(unsigned j=tid;j<512;j+=256)out[(size_t)h*512+j]=0.0f;
        return;
    }
    float local_total=0.0f;
    for(unsigned split=tid;split<LIE_GLM53_DSA_DECODE_SPLITS;split+=256) {
        const float m=scratch[(base+split)*2];
        const float l=scratch[(base+split)*2+1];
        if(isfinite(m))local_total+=l*expf(m-maximum);
    }
    reduction[tid]=local_total;__syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(tid<stride)reduction[tid]+=reduction[tid+stride];
        __syncthreads();
    }
    const float total=fmaxf(reduction[0],1e-20f);__syncthreads();
    for(unsigned j=tid;j<512;j+=256) {
        float sum=0.0f;
        for(unsigned split=0;split<LIE_GLM53_DSA_DECODE_SPLITS;++split) {
            const float m=scratch[(base+split)*2];
            if(isfinite(m))sum=fmaf(scratch[acc_base+(size_t)split*512+j],
                expf(m-maximum),sum);
        }
        out[(size_t)h*512+j]=sum/total;
    }
}
extern "C" lie_status lie_glm53_gpu_latent_attention_split(
    lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *low,const lie_glm53_gpu_buffer *cache,
    const lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scratch,
    uint32_t visible,uint32_t cap,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    const lie_glm53_gpu_buffer *all[]={out,low,cache,selected,scratch};
    const size_t bytes[]={64u*512u*4u,64u*512u*4u,(size_t)cap*1024u,
        2051u*4u,LIE_GLM53_DSA_DECODE_SCRATCH_BYTES};
    if(!cap || cap>1048576 || !visible || visible>cap)
        return fail(e,LIE_INVALID,"Invalid GLM split DSA decode frontier");
    for(unsigned i=0;i<5;++i) {
        if(!has(g,all[i],bytes[i],i==0 || i==4) ||
           (reinterpret_cast<uintptr_t>(all[i]->data)&3u))
            return fail(e,LIE_INVALID,"Invalid or unaligned GLM split DSA buffer");
        for(unsigned j=0;j<i;++j)if(overlaps(all[i],all[j]))
            return fail(e,LIE_INVALID,"Aliased GLM split DSA buffers");
    }
    const unsigned selected_count=visible<=2048?visible:2051;
#if LIE_GLM53_DSA_DECODE_PAIR_HEADS
    hipLaunchKernelGGL(latent_attention_split_pair,
        dim3(32,LIE_GLM53_DSA_DECODE_SPLITS),dim3(256),0,g->stream,
        reinterpret_cast<float *>(scratch->data),low->data,
        reinterpret_cast<const __half *>(cache->data),
        reinterpret_cast<const int32_t *>(selected->data),visible,selected_count);
#else
    hipLaunchKernelGGL(latent_attention_split,
        dim3(64,LIE_GLM53_DSA_DECODE_SPLITS),dim3(256),0,g->stream,
        reinterpret_cast<float *>(scratch->data),low->data,
        reinterpret_cast<const __half *>(cache->data),
        reinterpret_cast<const int32_t *>(selected->data),visible,selected_count);
#endif
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    hipLaunchKernelGGL(latent_attention_split_combine,dim3(64),dim3(256),0,
        g->stream,out->data,reinterpret_cast<const float *>(scratch->data));
    s=checked(g,hipGetLastError(),e);return s==LIE_OK?complete(g,e):s;
}
#endif
