/* SPDX-License-Identifier: MIT */
/* Original GGUF representation; byte-level decoding follows the pinned antirez
 * format. Selected IQ2 codebook retains upstream notices in iq2_grid.inc. */
#define GLM_IQ2_TABLE_STORAGE static __device__ __constant__
#include "iq2_grid.inc"
#undef GLM_IQ2_TABLE_STORAGE

static size_t row_bytes(uint32_t type,uint32_t n) {
    switch (type) {
    case 0:return static_cast<size_t>(n)*4;
    case 30:return static_cast<size_t>(n)*2;
    case 8:return n%32 ? 0 : static_cast<size_t>(n/32)*34;
    case 10:return n%256 ? 0 : static_cast<size_t>(n/256)*84;
    case 12:return n%256 ? 0 : static_cast<size_t>(n/256)*144;
    case 16:return n%256 ? 0 : static_cast<size_t>(n/256)*66;
    default:return 0;
    }
}
static bool has(lie_glm53_gpu *g,const lie_glm53_gpu_buffer *b,size_t bytes,bool output=false) {
    return b && b->owner==g && bytes && b->bytes>=bytes && (!output || (!b->readonly && !(reinterpret_cast<uintptr_t>(b->data)&3)));
}
static bool overlaps(const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b) {
    return a && b && reinterpret_cast<uintptr_t>(a->data)<reinterpret_cast<uintptr_t>(b->data)+b->bytes &&
                     reinterpret_cast<uintptr_t>(b->data)<reinterpret_cast<uintptr_t>(a->data)+a->bytes;
}
static lie_status complete(lie_glm53_gpu *g,lie_error *e) {
    hipError_t rc=hipGetLastError();
    if (rc==hipSuccess && !g->submission_scope) rc=hipStreamSynchronize(g->stream);
    return checked(g,rc,e);
}
extern "C" lie_status lie_glm53_gpu_view(lie_glm53_gpu *g,lie_glm53_gpu_buffer *base,size_t offset,size_t bytes,lie_glm53_gpu_buffer **out,lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing GPU view output");
    *out=nullptr; lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!base || base->owner!=g || !bytes || offset>base->bytes || bytes>base->bytes-offset)
        return fail(e,LIE_INVALID,"Invalid GPU view range");
    auto *b=static_cast<lie_glm53_gpu_buffer *>(std::calloc(1,sizeof(lie_glm53_gpu_buffer)));
    if (!b) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GPU view");
    b->owner=g; b->kind=2; b->bytes=bytes; b->readonly=base->readonly;
    b->data=reinterpret_cast<float *>(reinterpret_cast<char *>(base->data)+offset);
    b->next=g->buffers; g->buffers=b; *out=b; return LIE_OK;
}
extern "C" lie_status lie_glm53_gpu_register(lie_glm53_gpu *g,const void *host,size_t bytes,lie_glm53_gpu_buffer **out,lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing registered GPU output");
    *out=nullptr; lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!host || !bytes || bytes>UINT64_C(137438953472)) return fail(e,LIE_RESOURCE_LIMIT,"Invalid registered weight mapping size");
    auto *b=static_cast<lie_glm53_gpu_buffer *>(std::calloc(1,sizeof(lie_glm53_gpu_buffer)));
    if (!b) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate registered GPU handle");
    hipError_t rc=hipHostRegister(const_cast<void *>(host),bytes,hipHostRegisterMapped);
    if (rc!=hipSuccess) { std::free(b); return checked(g,rc,e); }
    b->kind=1; b->host=host; b->owner=g; b->bytes=bytes; b->readonly=true;
    b->next=g->buffers; g->buffers=b;
    rc=hipHostGetDevicePointer(reinterpret_cast<void **>(&b->data),const_cast<void *>(host),0);
    s=checked(g,rc,e); if (s==LIE_OK) *out=b; return s;
}
extern "C" lie_status lie_glm53_gpu_copy(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,size_t bytes,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!has(g,out,bytes,true) || !has(g,x,bytes) || (out!=x && overlaps(out,x))) return fail(e,LIE_INVALID,"Invalid GPU copy range");
    if (out==x) return LIE_OK;
    hipError_t rc=hipMemcpyAsync(out->data,x->data,bytes,hipMemcpyDeviceToDevice,g->stream);
    if (rc!=hipSuccess) return checked(g,rc,e);
    return complete(g,e);
}
__device__ static uint16_t u16(const unsigned char *p) { return p[0]|static_cast<uint16_t>(p[1])<<8; }
__device__ static uint32_t u32(const unsigned char *p) { return p[0]|static_cast<uint32_t>(p[1])<<8|static_cast<uint32_t>(p[2])<<16|static_cast<uint32_t>(p[3])<<24; }
__device__ static float half_value(const unsigned char *p) { return __half2float(__ushort_as_half(u16(p))); }
__device__ static float original_value(const unsigned char *row,uint32_t type,uint32_t i) {
    if (type==0) return __uint_as_float(u32(row+4ull*i));
    if (type==30) return __uint_as_float(static_cast<uint32_t>(u16(row+2ull*i))<<16);
    if (type==8) {
        const unsigned char *b=row+(i/32ull)*34;
        return half_value(b)*static_cast<float>(static_cast<int8_t>(b[2+(i&31)]));
    }
    uint32_t j=i&255;
    if (type==10) {
        const unsigned char *b=row+(i/256ull)*84;
        uint32_t group=j/16,shift=((group/2)&3)*2;
        unsigned quant=(b[16+32*(group/8)+16*(group&1)+j%16]>>shift)&3;
        return half_value(b+80)*static_cast<float>(b[group]&15)*static_cast<float>(quant)-half_value(b+82)*static_cast<float>(b[group]>>4);
    }
    if (type==12) {
        const unsigned char *b=row+(i/256ull)*144,*sc=b+4;
        unsigned group=j/32;
        unsigned scale=group<4 ? sc[group]&63 : (sc[group+4]&15)|((sc[group-4]>>6)<<4);
        unsigned minimum=group<4 ? sc[group+4]&63 : (sc[group+4]>>4)|((sc[group]>>6)<<4);
        unsigned q=(b[16+32*(j/64)+j%32]>>(4*(group&1)))&15;
        return half_value(b)*static_cast<float>(scale)*static_cast<float>(q)-half_value(b+2)*static_cast<float>(minimum);
    }
    const unsigned char *b=row+(i/256ull)*66,*q=b+2+(j/32)*8;
    uint32_t grids=u32(q),bits=u32(q+4),sub=(j%32)/8,si=(bits>>(7*sub))&127;
    unsigned signs=si|((__popc(si)&1)<<7);
    uint64_t grid=glm_iq2_grid[(grids>>(8*sub))&255];
    float v=static_cast<float>((grid>>(8*(j%8)))&255);
    if ((signs>>(j%8))&1) v=-v;
    return (half_value(b)*0.125f)*static_cast<float>(2*(bits>>28)+1)*v;
}
__global__ static void matrix_vector(float *out,const unsigned char *w,const float *x,uint32_t type,uint32_t k,uint32_t m,size_t stride,int round_x) {
    unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp,head=blockIdx.y;
    out+=(static_cast<size_t>(blockIdx.z)*gridDim.y+head)*m;
    x+=(static_cast<size_t>(blockIdx.z)*gridDim.y+head)*k;
    w+=static_cast<size_t>(head)*m*stride;
    float sum=0;
    if (row<m) for (unsigned i=lane;i<k;i+=32) {
        float activation=x[i];
        if (round_x) {
            unsigned bits=__float_as_uint(activation);
            bits+=0x7fffu+((bits>>16)&1u); activation=__uint_as_float(bits&0xffff0000u);
        }
        sum=fmaf(original_value(w+static_cast<size_t>(row)*stride,type,i),activation,sum);
    }
    sum=warp_sum_f32(sum);
    if (!lane && row<m) out[row]=sum;
}
extern "C" lie_status lie_glm53_gpu_matvec(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,int round_x,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    size_t stride=row_bytes(type,k);
    if (!stride || !m || !banks || bank>=banks || banks>288 || k>16384 || m>154880 || (round_x!=0 && round_x!=1) ||
        !has(g,w,stride*m*banks) || !has(g,x,static_cast<size_t>(k)*4) || !has(g,out,static_cast<size_t>(m)*4,true) || overlaps(out,w) || overlaps(out,x))
        return fail(e,LIE_INVALID,"Invalid GLM original-format matrix vector");
    hipLaunchKernelGGL(matrix_vector,dim3((m+7)/8),dim3(256),0,g->stream,out->data,
        reinterpret_cast<const unsigned char *>(w->data)+stride*m*bank,x->data,type,k,m,stride,round_x);
    return complete(g,e);
}
__global__ static void embedding_vector(float *out,const unsigned char *w,uint32_t type,uint32_t width) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<width) out[i]=original_value(w,type,i);
}
extern "C" lie_status lie_glm53_gpu_embedding(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t width,uint32_t vocab,uint32_t token,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    size_t stride=row_bytes(type,width);
    if (!stride || !vocab || token>=vocab || width>16384 || !has(g,w,stride*vocab) || !has(g,out,static_cast<size_t>(width)*4,true) || overlaps(out,w))
        return fail(e,LIE_INVALID,"Invalid GLM embedding row");
    hipLaunchKernelGGL(embedding_vector,dim3((width+255)/256),dim3(256),0,g->stream,out->data,reinterpret_cast<const unsigned char *>(w->data)+stride*token,type,width);
    return complete(g,e);
}
__global__ static void rms_vector(float *out,const float *x,const float *weight,uint32_t n,float epsilon) {
    out+=static_cast<size_t>(blockIdx.x)*n;x+=static_cast<size_t>(blockIdx.x)*n;
    __shared__ float partial[8];
    unsigned tid=threadIdx.x; float sum=0;
    for (unsigned i=tid;i<n;i+=256) sum=fmaf(x[i],x[i],sum);
    sum=warp_sum_f32(sum);
    if (!(tid&31)) partial[tid>>5]=sum;
    __syncthreads();
    float total=(tid&31)<8 ? partial[tid&31] : 0;
    total=__shfl(warp_sum_f32(total),0,32);
    float scale=rsqrtf(total/static_cast<float>(n)+epsilon);
    for (unsigned i=tid;i<n;i+=256) out[i]=x[i]*scale*(weight?weight[i]:1.0f);
}
extern "C" lie_status lie_glm53_gpu_rms(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *w,uint32_t n,float epsilon,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s; size_t bytes=static_cast<size_t>(n)*4;
    if (!n || n>16384 || !(epsilon>0) || !std::isfinite(epsilon) || !has(g,out,bytes,true) || !has(g,x,bytes) || (w && !has(g,w,bytes)) || overlaps(out,w) || (out!=x && overlaps(out,x)))
        return fail(e,LIE_INVALID,"Invalid GLM RMS vector");
    hipLaunchKernelGGL(rms_vector,dim3(1),dim3(256),0,g->stream,out->data,x->data,w?w->data:nullptr,n,epsilon);
    return complete(g,e);
}
__global__ static void swiglu_vector(float *out,const float *gate,const float *up,uint32_t n,float limit) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        float a=gate[i],b=up[i];
        if (limit>0) { a=fminf(a,limit); b=fmaxf(-limit,fminf(b,limit)); }
        out[i]=(a/(1+expf(-a)))*b;
    }
}
extern "C" lie_status lie_glm53_gpu_swiglu(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,uint32_t n,float limit,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s; size_t bytes=static_cast<size_t>(n)*4;
    if (!n || n>16384 || !std::isfinite(limit) || limit<0 || !has(g,out,bytes,true) || !has(g,a,bytes) || !has(g,b,bytes) || (out!=a && overlaps(out,a)) || (out!=b && overlaps(out,b)))
        return fail(e,LIE_INVALID,"Invalid GLM SwiGLU vector");
    hipLaunchKernelGGL(swiglu_vector,dim3((n+255)/256),dim3(256),0,g->stream,out->data,a->data,b->data,n,limit);
    return complete(g,e);
}
__global__ static void add_vector(float *out,const float *a,const float *b,uint32_t n,float scale) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=a[i]+b[i]*scale;
}
extern "C" lie_status lie_glm53_gpu_add(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,uint32_t n,float scale,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s; size_t bytes=static_cast<size_t>(n)*4;
    if (!n || n>16384 || !std::isfinite(scale) || !has(g,out,bytes,true) || !has(g,a,bytes) || !has(g,b,bytes) || (out!=a && overlaps(out,a)) || (out!=b && overlaps(out,b)))
        return fail(e,LIE_INVALID,"Invalid GLM add vector");
    hipLaunchKernelGGL(add_vector,dim3((n+255)/256),dim3(256),0,g->stream,out->data,a->data,b->data,n,scale);
    return complete(g,e);
}
__global__ static void hc_split(float *out,const float *mix,const float *scale,const float *base) {
    out+=static_cast<size_t>(blockIdx.x)*24;mix+=static_cast<size_t>(blockIdx.x)*24;
    for (unsigned i=0;i<4;++i) { out[i]=1/(1+expf(-(mix[i]*scale[0]+base[i])))+1e-6f; out[4+i]=2/(1+expf(-(mix[4+i]*scale[1]+base[4+i]))); }
    float c[16];
    for (unsigned r=0;r<4;++r) {
        float maximum=-INFINITY,sum=0;
        for (unsigned j=0;j<4;++j) { c[r*4+j]=mix[8+r*4+j]*scale[2]+base[8+r*4+j]; maximum=fmaxf(maximum,c[r*4+j]); }
        for (unsigned j=0;j<4;++j) { c[r*4+j]=expf(c[r*4+j]-maximum); sum+=c[r*4+j]; }
        for (unsigned j=0;j<4;++j) c[r*4+j]=c[r*4+j]/sum+1e-6f;
    }
    for (unsigned pass=0;pass<20;++pass) {
        if (pass) for (unsigned r=0;r<4;++r) { float sum=1e-6f; for (unsigned j=0;j<4;++j) sum+=c[r*4+j]; for (unsigned j=0;j<4;++j) c[r*4+j]/=sum; }
        for (unsigned j=0;j<4;++j) { float sum=1e-6f; for (unsigned r=0;r<4;++r) sum+=c[r*4+j]; for (unsigned r=0;r<4;++r) c[r*4+j]/=sum; }
    }
    for (unsigned i=0;i<16;++i) out[8+i]=c[i];
}
extern "C" lie_status lie_glm53_gpu_hc_split(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *mix,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!has(g,out,24*4,true) || !has(g,mix,24*4) || !has(g,scale,3*4) || !has(g,base,24*4) || overlaps(out,mix) || overlaps(out,scale) || overlaps(out,base)) return fail(e,LIE_INVALID,"Invalid GLM mHC coefficients");
    hipLaunchKernelGGL(hc_split,dim3(1),dim3(1),0,g->stream,out->data,mix->data,scale->data,base->data);
    return complete(g,e);
}
__global__ static void hc_collapse(float *out,const float *residual,const float *split,uint32_t n,int mean) {
    out+=static_cast<size_t>(blockIdx.y)*n;
    residual+=static_cast<size_t>(blockIdx.y)*4*n;
    if(split)split+=static_cast<size_t>(blockIdx.y)*24;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) { float sum=0; for (unsigned h=0;h<4;++h) sum+=residual[static_cast<size_t>(h)*n+i]*(mean?0.25f:split[h]); out[i]=sum; }
}
extern "C" lie_status lie_glm53_gpu_hc_collapse(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *split,uint32_t n,int mean,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!n || n>4096 || (mean!=0 && mean!=1) || !has(g,out,n*4ull,true) || !has(g,residual,n*16ull) || (!mean && !has(g,split,24*4)) || overlaps(out,residual) || overlaps(out,split)) return fail(e,LIE_INVALID,"Invalid GLM mHC collapse");
    hipLaunchKernelGGL(hc_collapse,dim3((n+255)/256),dim3(256),0,g->stream,out->data,residual->data,split?split->data:nullptr,n,mean);
    return complete(g,e);
}
__global__ static void hc_expand(float *out,const float *block,const float *residual,const float *split,uint32_t n) {
    out+=static_cast<size_t>(blockIdx.y)*4*n;block+=static_cast<size_t>(blockIdx.y)*n;
    residual+=static_cast<size_t>(blockIdx.y)*4*n;split+=static_cast<size_t>(blockIdx.y)*24;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<4*n) { unsigned h=i/n,d=i%n; float sum=block[d]*split[4+h]; for (unsigned src=0;src<4;++src) sum+=split[8+src*4+h]*residual[static_cast<size_t>(src)*n+d]; out[i]=sum; }
}
extern "C" lie_status lie_glm53_gpu_hc_expand(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *block,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *split,uint32_t n,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!n || n>4096 || !has(g,out,n*16ull,true) || !has(g,residual,n*16ull) || !has(g,block,n*4ull) || !has(g,split,24*4) || overlaps(out,residual) || overlaps(out,block) || overlaps(out,split)) return fail(e,LIE_INVALID,"Invalid GLM mHC expansion");
    hipLaunchKernelGGL(hc_expand,dim3((4*n+255)/256),dim3(256),0,g->stream,out->data,block->data,residual->data,split->data,n);
    return complete(g,e);
}
__global__ static void route_top8(int32_t *ids,float *weight,const float *logits,const float *bias) {
    ids+=static_cast<size_t>(blockIdx.x)*8;weight+=static_cast<size_t>(blockIdx.x)*8;
    logits+=static_cast<size_t>(blockIdx.x)*288;
    float probability[288],score[288];
    for (unsigned i=0;i<288;++i) { float v=logits[i],ex=expf(v>=0?-v:v); probability[i]=v>=0?1/(1+ex):ex/(1+ex); score[i]=probability[i]+bias[i]; }
    float total=0;
    for (unsigned slot=0;slot<8;++slot) {
        unsigned best=0;
        for (unsigned i=1;i<288;++i) if (score[i]>score[best]) best=i;
        ids[slot]=static_cast<int32_t>(best); weight[slot]=probability[best]; total+=weight[slot]; score[best]=-INFINITY;
    }
    total=fmaxf(total,6.103515625e-5f);
    for (unsigned slot=0;slot<8;++slot) weight[slot]=weight[slot]/total*2.5f;
}
extern "C" lie_status lie_glm53_gpu_route(lie_glm53_gpu *g,lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *logits,const lie_glm53_gpu_buffer *bias,lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!has(g,ids,8*4,true) || !has(g,weights,8*4,true) || !has(g,logits,288*4) || !has(g,bias,288*4) || overlaps(ids,weights) || overlaps(ids,logits) || overlaps(ids,bias) || overlaps(weights,logits) || overlaps(weights,bias)) return fail(e,LIE_INVALID,"Invalid GLM router buffers");
    hipLaunchKernelGGL(route_top8,dim3(1),dim3(1),0,g->stream,reinterpret_cast<int32_t *>(ids->data),weights->data,logits->data,bias->data);
    return complete(g,e);
}

extern "C" lie_status lie_glm53_gpu_project_heads(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t heads,const lie_glm53_gpu_buffer *x,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;size_t stride=row_bytes(type,k);
    if(!stride || !heads || heads>64 || !k || k>512 || !m || m>512 || !has(g,out,heads*m*4ull,true) || !has(g,x,heads*k*4ull) || !has(g,w,stride*m*heads) || overlaps(out,x) || overlaps(out,w)) return fail(e,LIE_INVALID,"Invalid GLM per-head projection");
    hipLaunchKernelGGL(matrix_vector,dim3((m+7)/8,heads),dim3(256),0,g->stream,out->data,reinterpret_cast<const unsigned char *>(w->data),x->data,type,k,m,stride,0);
    return complete(g,e);
}
__global__ static void hc_repeat(float *out,const float *x,uint32_t n) {
    out+=static_cast<size_t>(blockIdx.y)*4*n;x+=static_cast<size_t>(blockIdx.y)*n;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<4*n)out[i]=x[i%n];
}
extern "C" lie_status lie_glm53_gpu_hc_repeat(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,uint32_t n,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!n || n>16384 || !has(g,out,n*16ull,true) || !has(g,x,n*4ull) || overlaps(out,x))return fail(e,LIE_INVALID,"Invalid GLM stream repeat");
    hipLaunchKernelGGL(hc_repeat,dim3((4*n+255)/256),dim3(256),0,g->stream,out->data,x->data,n);
    return complete(g,e);
}
