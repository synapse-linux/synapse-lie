/* SPDX-License-Identifier: MIT */
/* Owned preparation/state adapter around the selected Kyojin numerical loop.
 * Original GGUF projections and persistent state stay F32; the chunk arithmetic
 * has explicit BF16 rounding and is subject to independent qualification. */
#include "gpu_internal.h"
#include "kda_chunk_internal.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#ifndef LIE_GLM53_KDA_BLOCK_INVERSE
#define LIE_GLM53_KDA_BLOCK_INVERSE 0
#endif
#ifndef LIE_GLM53_KDA_FUSED_PREP
#define LIE_GLM53_KDA_FUSED_PREP 0
#endif
namespace glm53_kda_chunk {
#include "kda-inter-off.inc"
#include "kda-fused.inc"
struct KdaPrepShared {
    uint16_t q[64*128];
    uint16_t k[64*128];
    float gate[64*128];
};
struct KdaSolveShared {
    float a[64][65];
    float b[64][65];
    float tmp[16][17];
};
union alignas(16) KdaFusedShared {
    KdaPrepShared prep;
    KdaSolveShared solve;
};
__device__ static float sum32(float x) {
    for(unsigned n=16;n;n>>=1)x+=__shfl_down(x,n,32);
    return x;
}
__device__ static float sig(float x) {return 1.0f/(1.0f+expf(-x));}

/* Read every convolution source from the original suffix or saved three-row
 * frontier. Separate destinations allow independent token workgroups. History
 * is published by a later FIFO kernel after all these reads have completed. */
__global__ static void prepare(uint16_t *q,uint16_t *k,uint16_t *v,float *gate,
    uint16_t *beta,const float *xq,const float *xk,const float *xv,
    const float *history,const float *wq,const float *wk,const float *wv,
    const float *raw_gate,const float *raw_beta,const float *a_log,
    const float *dt,unsigned heads) {
    unsigned head=blockIdx.x,token=blockIdx.y,d=threadIdx.x;
    unsigned p=heads*128,c=head*128+d,lane=d&31,wave=d>>5;
    const float *x[3]={xq,xk,xv},*weights[3]={wq,wk,wv};
    float a[3]={0,0,0};
    for(unsigned kind=0;kind<3;++kind) {
        for(unsigned tap=0;tap<4;++tap) {
            int row=(int)token-3+(int)tap;
            float source=row<0?history[(size_t)kind*3*p+(row+3)*p+c]:
                x[kind][(size_t)row*p+c];
            a[kind]=fmaf(source,weights[kind][(size_t)c*4+tap],a[kind]);
        }
        a[kind]=a[kind]/(1.0f+expf(-a[kind]));
    }
    __shared__ float rq[4],rk[4];
    float qs=sum32(a[0]*a[0]),ks=sum32(a[1]*a[1]);
    if(!lane){rq[wave]=qs;rk[wave]=ks;}
    __syncthreads();
    qs=__shfl(sum32(lane<4?rq[lane]:0),0,32);
    ks=__shfl(sum32(lane<4?rk[lane]:0),0,32);
    size_t at=(size_t)token*p+c;
    q[at]=(uint16_t)f2bf(a[0]*(rsqrtf(qs+1e-6f)*0.08838834764831845f));
    k[at]=(uint16_t)f2bf(a[1]*rsqrtf(ks+1e-6f));v[at]=(uint16_t)f2bf(a[2]);
    float decay=expf(-5.0f*sig(expf(a_log[head])*(raw_gate[at]+dt[c])));
    gate[at]=log2f(decay);
    if(!d)beta[(size_t)token*heads+head]=(uint16_t)f2bf(sig(raw_beta[(size_t)token*heads+head]));
}
__global__ static void gate_prefix(float *g,unsigned heads,unsigned tokens) {
    unsigned head=blockIdx.x,start=blockIdx.y*64,c=head*128+threadIdx.x;
    float sum=0;
    for(unsigned t=start;t<tokens && t<start+64;++t) {
        size_t at=(size_t)t*heads*128+c;sum+=g[at];g[at]=sum;
    }
}
/* One wave per diagonal causal pair. F32 dots avoid any artificial gate clamping or
 * growing inverse exponent; every exponent is a nonpositive gate difference.
 * The strictly lower matrix is consumed by the separate triangular solve. */
__global__ static void intra(const uint16_t *q,const uint16_t *k,const float *g,
    const uint16_t *beta,float *lower,uint16_t *aqk,unsigned heads,unsigned tokens) {
    unsigned head=blockIdx.x,chunk=blockIdx.y,i=blockIdx.z;
    unsigned ti=chunk*64+i,lane=threadIdx.x&31,wave=threadIdx.x>>5;
    if(ti>=tokens)return;
    unsigned p=heads*128;size_t ai=(size_t)ti*p+head*128;
    float b=bf2f(beta[(size_t)ti*heads+head]);
    for(unsigned j=wave;j<64;j+=8) {
        float x=0,y=0;
        if(j<=i && j/16==i/16) {
            size_t aj=(size_t)(chunk*64+j)*p+head*128;
            for(unsigned d=lane;d<128;d+=32) {
                float kg=bf2f(k[aj+d])*exp2f(g[ai+d]-g[aj+d]);
                x+=bf2f(q[ai+d])*kg;y+=(bf2f(k[ai+d])*b)*kg;
            }
        }
        x=sum32(x);y=sum32(y);
        if(!lane) {
            size_t at=((size_t)ti*heads+head)*64+j;
            aqk[at]=(uint16_t)f2bf(x);lower[at]=j<i?y:0;
        }
    }
}
__global__ static void inverse(const float *lower,uint16_t *akk,unsigned heads,unsigned tokens) {
    unsigned head=blockIdx.x,first=blockIdx.y*64,j=threadIdx.x;
    unsigned count=min(64u,tokens-first);
    __shared__ float a[64][65],b[64][65];
    for(unsigned i=0;i<count;++i) {
        a[i][j]=lower[((size_t)(first+i)*heads+head)*64+j];b[i][j]=0;
    }
    __syncthreads();
    for(unsigned i=0;i<count;++i) {
        float sum=j==i?1.0f:j<i?-a[i][j]:0.0f;
        if(j<i)for(unsigned n=j+1;n<i;++n)sum-=a[i][n]*b[n][j];
        b[i][j]=sum;
        __syncthreads();
        akk[((size_t)(first+i)*heads+head)*64+j]=(uint16_t)f2bf(sum);
    }
}
/* Kyojin solves four 16-row diagonal blocks before composing the six lower
 * blocks. Keep the existing F32 lower matrix and BF16 output representation;
 * the opt-in changes only this prefill preparation body. */
__global__ static void inverse_block16(const float *lower,uint16_t *akk,
    unsigned heads,unsigned tokens) {
    unsigned head=blockIdx.x,first=blockIdx.y*64,tid=threadIdx.x;
    unsigned count=min(64u,tokens-first);
    __shared__ float a[64][65],b[64][65],tmp[16][17];
    for(unsigned at=tid;at<4096;at+=256) {
        unsigned i=at/64,j=at%64;
        a[i][j]=i<count?lower[((size_t)(first+i)*heads+head)*64+j]:0;
        b[i][j]=0;
    }
    __syncthreads();
    /* The four diagonal inverses are independent. */
    for(unsigned row=0;row<16;++row) {
        if(tid<64) {
            unsigned block=tid/16,col=tid%16;
            unsigned i=block*16+row,j=block*16+col;
            float value=col==row?1.0f:col<row?-a[i][j]:0.0f;
            if(col<row)
                for(unsigned n=col+1;n<row;++n)
                    value-=a[i][block*16+n]*b[block*16+n][j];
            b[i][j]=value;
        }
        __syncthreads();
    }
    /* B_ij = -D_i * sum(A_ik * B_kj), preserving the block dependencies. */
    unsigned row=tid/16,col=tid%16;
    for(unsigned bi=1;bi<4;++bi) {
        for(unsigned bj=0;bj<bi;++bj) {
            float value=0;
            for(unsigned bk=bj;bk<bi;++bk)
                for(unsigned q=0;q<16;++q)
                    value+=a[bi*16+row][bk*16+q]*b[bk*16+q][bj*16+col];
            tmp[row][col]=-value;
            __syncthreads();
            value=0;
            for(unsigned q=0;q<16;++q)
                value+=b[bi*16+row][bi*16+q]*tmp[q][col];
            b[bi*16+row][bj*16+col]=value;
            __syncthreads();
        }
    }
    for(unsigned at=tid;at<count*64;at+=256) {
        unsigned i=at/64,j=at%64;
        akk[((size_t)(first+i)*heads+head)*64+j]=(uint16_t)f2bf(b[i][j]);
    }
}
/* Scalar fusion prototype at Kyojin's chunk/head granularity, not its tiled
 * dot implementation. It stages the original BF16 Q/K rows and F32 gate
 * prefix, computes causal 64x64 Aqk/lower entries, then reuses LDS for the
 * blocked inverse. The F32 lower matrix remains in the aliased workspace;
 * performance is unknown and scalar exp2/FMA work may dominate. */
__global__ static void fused_intra_inverse(const uint16_t *q,const uint16_t *k,
    const float *g,const uint16_t *beta,float *lower,uint16_t *aqk,
    uint16_t *akk,unsigned heads,unsigned tokens) {
    __shared__ KdaFusedShared smem;
    const unsigned head=blockIdx.x,first=blockIdx.y*64,tid=threadIdx.x;
    const unsigned count=min(64u,tokens-first),p=heads*128;
    for(unsigned at=tid;at<64*128;at+=blockDim.x) {
        const unsigned row=at/128,d=at%128;
        if(row<count) {
            const size_t src=(size_t)(first+row)*p+head*128+d;
            smem.prep.q[at]=q[src];smem.prep.k[at]=k[src];smem.prep.gate[at]=g[src];
        } else {
            smem.prep.q[at]=0;smem.prep.k[at]=0;smem.prep.gate[at]=0;
        }
    }
    __syncthreads();
    for(unsigned at=tid;at<64*64;at+=blockDim.x) {
        const unsigned i=at/64,j=at%64;
        float x=0.0f,y=0.0f,off=0.0f;
        if(i<count && j<count && j<=i) {
            const float b=bf2f(beta[(size_t)(first+i)*heads+head]);
            const bool diagonal=i/16==j/16;
            for(unsigned d=0;d<128;++d) {
                const size_t qi=(size_t)i*128+d,qj=(size_t)j*128+d;
                const float kg=bf2f(smem.prep.k[qj])*
                    exp2f(smem.prep.gate[qi]-smem.prep.gate[qj]);
                x=fmaf(bf2f(smem.prep.q[qi]),kg,x);
                if(j<i) {
                    const float ki=bf2f(smem.prep.k[qi]);
                    if(diagonal)y=fmaf(ki*b,kg,y);
                    else off=fmaf(ki,kg,off);
                }
            }
            if(j<i && !diagonal)y=off*b;
        }
        if(i<count) {
            const size_t dst=((size_t)(first+i)*heads+head)*64+j;
            aqk[dst]=(uint16_t)f2bf(x);
            lower[dst]=j<i?y:0.0f;
        }
    }
    __syncthreads();
    /* Reload the lower matrix into shared memory after its input rows are dead;
     * all following barriers are CTA-local, matching inverse_block16. */
    for(unsigned at=tid;at<64*64;at+=blockDim.x) {
        const unsigned i=at/64,j=at%64;
        const size_t src=((size_t)(first+i)*heads+head)*64+j;
        smem.solve.a[i][j]=i<count?lower[src]:0.0f;
        smem.solve.b[i][j]=0.0f;
    }
    __syncthreads();
    for(unsigned row=0;row<16;++row) {
        if(tid<64) {
            const unsigned block=tid/16,col=tid%16;
            const unsigned i=block*16+row,j=block*16+col;
            float value=col==row?1.0f:col<row?-smem.solve.a[i][j]:0.0f;
            if(col<row)
                for(unsigned n=col+1;n<row;++n)
                    value-=smem.solve.a[i][block*16+n]*smem.solve.b[block*16+n][j];
            smem.solve.b[i][j]=value;
        }
        __syncthreads();
    }
    const unsigned row=tid/16,col=tid%16;
    for(unsigned bi=1;bi<4;++bi)for(unsigned bj=0;bj<bi;++bj) {
        float value=0.0f;
        for(unsigned bk=bj;bk<bi;++bk)for(unsigned n=0;n<16;++n)
            value+=smem.solve.a[bi*16+row][bk*16+n]*
                   smem.solve.b[bk*16+n][bj*16+col];
        smem.solve.tmp[row][col]=-value;
        __syncthreads();
        value=0.0f;
        for(unsigned n=0;n<16;++n)
            value+=smem.solve.b[bi*16+row][bi*16+n]*smem.solve.tmp[n][col];
        smem.solve.b[bi*16+row][bj*16+col]=value;
        __syncthreads();
    }
    for(unsigned at=tid;at<count*64;at+=blockDim.x) {
        const unsigned i=at/64,j=at%64;
        const size_t dst=((size_t)(first+i)*heads+head)*64+j;
        akk[dst]=(uint16_t)f2bf(smem.solve.b[i][j]);
    }
}
__global__ static void transpose_state(float *out,const float *in,unsigned heads) {
    unsigned head=blockIdx.x,i=blockIdx.y*256+threadIdx.x;
    if(head<heads)out[(size_t)head*16384+(i%128)*128+i/128]=in[(size_t)head*16384+i];
}
__global__ static void finish(float *out,const uint16_t *raw,const float *gate,
    const float *norm,unsigned heads) {
    unsigned token=blockIdx.x,head=blockIdx.y,d=threadIdx.x,lane=d&31,wave=d>>5;
    size_t at=((size_t)token*heads+head)*128+d;
    float x=bf2f(raw[at]),s=sum32(x*x);
    __shared__ float partial[4];if(!lane)partial[wave]=s;
    __syncthreads();s=__shfl(sum32(lane<4?partial[lane]:0),0,32);
    out[at]=x*rsqrtf(s/128.0f+1e-5f)*norm[d]*sig(gate[at]);
}
__global__ static void save_history(float *history,const float *q,const float *k,
    const float *v,unsigned heads,unsigned tokens) {
    unsigned c=blockIdx.x*256+threadIdx.x,p=heads*128;
    if(c>=p)return;
    const float *input[3]={q,k,v};
    for(unsigned kind=0;kind<3;++kind) {
        float old[3];
        for(unsigned j=0;j<3;++j)old[j]=history[(size_t)kind*3*p+j*p+c];
        for(unsigned j=0;j<3;++j) {
            int token=(int)tokens-3+(int)j;
            history[(size_t)kind*3*p+j*p+c]=token<0?old[token+3]:input[kind][(size_t)token*p+c];
        }
    }
}
}
extern "C" int lie_glm53_kda_chunk_launch(void *opaque,
    const lie_glm53_kda_chunk_plan *plan,float *const *b,void *workspace) {
    lie_glm53_kda_chunk_plan p;
    if(!opaque || !plan || !b || !workspace ||
       lie_glm53_kda_chunk_make(plan->heads,plan->tokens,&p,nullptr)!=LIE_OK)
        return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);auto *w=static_cast<unsigned char *>(workspace);
    auto *q=reinterpret_cast<uint16_t *>(w+p.q),*k=reinterpret_cast<uint16_t *>(w+p.k),
         *v=reinterpret_cast<uint16_t *>(w+p.v),*beta=reinterpret_cast<uint16_t *>(w+p.beta),
         *akk=reinterpret_cast<uint16_t *>(w+p.akk),*aqk=reinterpret_cast<uint16_t *>(w+p.aqk),
         *o=reinterpret_cast<uint16_t *>(w+p.output);
    auto *g=reinterpret_cast<float *>(w+p.gate),*h=reinterpret_cast<float *>(w+p.state);
    unsigned chunks=(p.tokens+63)/64;
#define KERNEL(fn,grid,block,...) do {hipLaunchKernelGGL(glm53_kda_chunk::fn,grid,block,0,stream,__VA_ARGS__); \
    hipError_t err=hipGetLastError();if(err!=hipSuccess)return int(err);} while(0)
    KERNEL(prepare,dim3(p.heads,p.tokens),dim3(128),q,k,v,g,beta,
        b[GLM_KDA_Q],b[GLM_KDA_K],b[GLM_KDA_V],b[GLM_KDA_CONV],
        b[GLM_KDA_Q_CONV],b[GLM_KDA_K_CONV],b[GLM_KDA_V_CONV],
        b[GLM_KDA_GATE],b[GLM_KDA_BETA],b[GLM_KDA_A_LOG],b[GLM_KDA_DT_BIAS],p.heads);
    KERNEL(gate_prefix,dim3(p.heads,chunks),dim3(128),g,p.heads,p.tokens);
#if LIE_GLM53_KDA_FUSED_PREP
    KERNEL(fused_intra_inverse,dim3(p.heads,chunks),dim3(256),q,k,g,beta,
        reinterpret_cast<float *>(o),aqk,akk,p.heads,p.tokens);
#else
    KERNEL(intra,dim3(p.heads,chunks,64),dim3(256),q,k,g,beta,
        reinterpret_cast<float *>(o),aqk,p.heads,p.tokens);
    /* Kyojin loads each head's rows once, then shares gated operands in LDS
     * across the six off-diagonal blocks. Heads are the fastest grid axis. */
    KERNEL(kda_inter_off_kernel,dim3(p.heads,chunks,1),dim3(256),q,k,g,beta,
        aqk,reinterpret_cast<float *>(o),1.0f,int(p.tokens),int(p.heads),int(p.heads));
#if LIE_GLM53_KDA_BLOCK_INVERSE
    KERNEL(inverse_block16,dim3(p.heads,chunks),dim3(256),reinterpret_cast<float *>(o),akk,p.heads,p.tokens);
#else
    KERNEL(inverse,dim3(p.heads,chunks),dim3(64),reinterpret_cast<float *>(o),akk,p.heads,p.tokens);
#endif
#endif
    KERNEL(transpose_state,dim3(p.heads,64),dim3(256),h,b[GLM_KDA_STATE],p.heads);
    KERNEL(kda_fused_h_o,dim3(p.heads),dim3(256),q,k,v,g,beta,akk,aqk,o,
        h,h,1.0f,int(p.tokens),int(p.heads),int(p.heads),nullptr,-1,nullptr,-1);
    KERNEL(finish,dim3(p.tokens,p.heads),dim3(128),b[GLM_KDA_OUT],o,b[GLM_KDA_OUT_GATE],
        b[GLM_KDA_OUT_NORM],p.heads);
    KERNEL(transpose_state,dim3(p.heads,64),dim3(256),b[GLM_KDA_STATE],h,p.heads);
    KERNEL(save_history,dim3((p.heads*128+255)/256),dim3(256),b[GLM_KDA_CONV],
        b[GLM_KDA_Q],b[GLM_KDA_K],b[GLM_KDA_V],p.heads,p.tokens);
#undef KERNEL
    return int(hipSuccess);
}
