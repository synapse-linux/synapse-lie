/* SPDX-License-Identifier: MIT */
/* No-RoPE GLM DSA operator graph, original latent/key F16 cache precision. */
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
