// SPDX-License-Identifier: MIT
// GPU-only arithmetic comparison of register MMA with the preceding WMMA tile.
#include "spark_decode_tile.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

template<bool REGISTER,bool DIRECT=false,bool SWIZZLED=false,int BM=16>
__global__ void compare_tile(const __nv_bfloat16 *x,const __nv_bfloat16 *weights,
    const float *original,float *output,unsigned rows,unsigned k) {
    __shared__ __align__(32) __nv_bfloat16 sx[BM*64],sw[3*64*64];
    const int tid=threadIdx.x,warp=tid>>5;
    lie_spark_decode::tile16<REGISTER> acc[BM/16];
    for(int mi=0;mi<BM/16;++mi)acc[mi].clear();
    for(unsigned first=0;first<k;first+=64u) {
        for(unsigned i=(unsigned)tid;i<(unsigned)BM*64u;i+=128u) {
            const unsigned r=i/64u,c=first+i%64u;
            sx[lie_spark_decode::activation_at<SWIZZLED>((int)r,(int)(i%64u))]=
                r<rows&&c<k?x[(size_t)r*k+c]:__float2bfloat16_rn(0.f);
        }
        if constexpr(!DIRECT)for(unsigned i=(unsigned)tid;i<3u*64u*64u;i+=128u) {
            const unsigned p=i/(64u*64u),n=i/64u%64u,c=first+i%64u;
            sw[i]=c<k?weights[((size_t)p*64u+n)*k+c]:__float2bfloat16_rn(0.f);
        }
        __syncthreads();
        for(int kb=0;kb<64;kb+=16) {
            if constexpr(DIRECT) {
                auto source=[&](int nr,int kc) {
                    return first+(unsigned)kc<k?original[(size_t)(warp*16+nr)*k+first+(unsigned)kc]:0.f;
                };
                const auto fragment=lie_spark_decode::tile16<true>::decode_source<3>(source,kb);
                #pragma unroll
                for(int mi=0;mi<BM/16;++mi) {
                    uint32_t a[4];
                    if constexpr(SWIZZLED)
                        lie_spark_decode::tile16<true>::load_activation_swizzled(a,sx+mi*16*64,kb);
                    else lie_spark_decode::tile16<true>::load_activation(a,sx+mi*16*64,64,kb);
                    acc[mi].multiply_fragment(a,fragment);
                }
            } else for(int mi=0;mi<BM/16;++mi)
                lie_spark_decode::multiply_planes(acc[mi],sx+mi*16*64,sw+warp*16*64,
                    sw+64*64+warp*16*64,sw+2*64*64+warp*16*64,64,kb);
        }
        __syncthreads();
    }
    // Direct global stores use the same per-warp [16,16] layout as production.
    for(int mi=0;mi<BM/16;++mi)acc[mi].store(output+mi*16*64+warp*16*16);
}
static bool check(cudaError_t s) {
    if(s==cudaSuccess)return true;
    std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(s));return false;
}
static uint32_t mix(uint32_t x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
template<int BM=16>
static bool run(unsigned rows,unsigned k,unsigned seed) {
    std::vector<__nv_bfloat16> x((size_t)rows*k),w((size_t)3u*64u*k);
    std::vector<float> original((size_t)64u*k);
    for(size_t i=0;i<x.size();++i)
        x[i]=__float2bfloat16_rn((float)((int)(mix((unsigned)i+seed)%2047u)-1023)/127.f);
    for(unsigned i=0;i<64u*k;++i) {
        const float value=(float)((int)(mix(i+seed+9029u)%131071u)-65535)/9973.f;
        original[i]=value;
        w[i]=__float2bfloat16_rn(value);
        float residual=value-__bfloat162float(w[i]);
        w[64u*k+i]=__float2bfloat16_rn(residual);
        residual-=__bfloat162float(w[64u*k+i]);
        w[2u*64u*k+i]=__float2bfloat16_rn(residual);
    }
    __nv_bfloat16 *dx=nullptr,*dw=nullptr;float *dr=nullptr,*a=nullptr,*b=nullptr;
    float ha[BM*64],hb[BM*64];bool ok=false;
    if(!check(cudaMalloc(&dx,x.size()*2u))||!check(cudaMalloc(&dw,w.size()*2u))||
       !check(cudaMalloc(&dr,original.size()*sizeof(float)))||
       !check(cudaMalloc(&a,sizeof(ha)))||!check(cudaMalloc(&b,sizeof(hb))))goto done;
    if(!check(cudaMemcpy(dx,x.data(),x.size()*2u,cudaMemcpyHostToDevice))||
       !check(cudaMemcpy(dw,w.data(),w.size()*2u,cudaMemcpyHostToDevice))||
       !check(cudaMemcpy(dr,original.data(),original.size()*sizeof(float),cudaMemcpyHostToDevice)))goto done;
    compare_tile<false,false,false,BM><<<1,128>>>(dx,dw,dr,a,rows,k);
    compare_tile<true,false,false,BM><<<1,128>>>(dx,dw,dr,b,rows,k);
    if(!check(cudaGetLastError())||!check(cudaDeviceSynchronize())||
       !check(cudaMemcpy(ha,a,sizeof(ha),cudaMemcpyDeviceToHost))||
       !check(cudaMemcpy(hb,b,sizeof(hb),cudaMemcpyDeviceToHost)))goto done;
    ok=std::memcmp(ha,hb,sizeof(ha))==0;
    if(!ok)for(unsigned i=0;i<(unsigned)BM*64u;++i)if(std::memcmp(ha+i,hb+i,4u)) {
        std::fprintf(stderr,"Register/WMMA differs rows=%u K=%u seed=%u element=%u: %.9g vs %.9g\n",
            rows,k,seed,i,ha[i],hb[i]);break;
    }
    if(!ok)goto done;
    compare_tile<true,true,false,BM><<<1,128>>>(dx,dw,dr,b,rows,k);
    if(!check(cudaGetLastError())||!check(cudaDeviceSynchronize())||
       !check(cudaMemcpy(hb,b,sizeof(hb),cudaMemcpyDeviceToHost))) {ok=false;goto done;}
    ok=std::memcmp(ha,hb,sizeof(ha))==0;
    if(!ok) {std::fprintf(stderr,"Direct register weight mismatch rows=%u K=%u\n",rows,k);goto done;}
    compare_tile<true,true,true,BM><<<1,128>>>(dx,dw,dr,b,rows,k);
    if(!check(cudaGetLastError())||!check(cudaDeviceSynchronize())||
       !check(cudaMemcpy(hb,b,sizeof(hb),cudaMemcpyDeviceToHost))) {ok=false;goto done;}
    ok=std::memcmp(ha,hb,sizeof(ha))==0;
    if(!ok)std::fprintf(stderr,"Swizzled activation mismatch rows=%u K=%u\n",rows,k);
done:
    cudaFree(dx);cudaFree(dw);cudaFree(dr);cudaFree(a);cudaFree(b);return ok;
}
__global__ void check_banded_tiles(unsigned *seen,unsigned *bad,unsigned m,unsigned n,unsigned k) {
    const uint2 at=lie_spark_decode::dense_origin<128,64>(m,n,k);
    if(at.x>=m||at.y>=n||at.x%128u||at.y%64u) {atomicOr(bad,1u);return;}
    atomicAdd(seen+(size_t)(at.x/128u)*gridDim.x+at.y/64u,1u);
}
static bool banded_tiles() {
    constexpr unsigned M=33537,N=211,K=2560;
    constexpr unsigned NX=(N+63u)/64u,NY=(M+127u)/128u,TILES=NX*NY;
    unsigned *seen=nullptr,*bad=nullptr,bad_host=1u;
    std::vector<unsigned> host(TILES,0u);bool ok=false;
    if(!check(cudaMalloc(&seen,TILES*sizeof(unsigned)))||!check(cudaMalloc(&bad,sizeof(unsigned))))goto done;
    if(!check(cudaMemset(seen,0,TILES*sizeof(unsigned)))||!check(cudaMemset(bad,0,sizeof(unsigned))))goto done;
    check_banded_tiles<<<dim3(NX,NY),1>>>(seen,bad,M,N,K);
    if(!check(cudaGetLastError())||!check(cudaDeviceSynchronize())||
       !check(cudaMemcpy(host.data(),seen,TILES*sizeof(unsigned),cudaMemcpyDeviceToHost))||
       !check(cudaMemcpy(&bad_host,bad,sizeof(unsigned),cudaMemcpyDeviceToHost)))goto done;
    ok=bad_host==0u;
    for(unsigned value:host)ok=ok&&value==1u;
done:
    cudaFree(seen);cudaFree(bad);return ok;
}
int main() {
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    const unsigned columns[]={16u,64u,96u,256u,2560u};
    for(unsigned k:columns)for(unsigned rows:{1u,16u})if(!run(rows,k,rows+k))return 1;
    for(unsigned k:columns)for(unsigned rows:{1u,17u,63u,127u,128u})
        if(!run<128>(rows,k,rows+k))return 1;
    if(!banded_tiles())return 1;
    std::puts("{\"scope\":\"synthetic-spark-register-mma\",\"cases\":10,\"wmma_bitwise_exact\":true,\"direct_weight_cases\":10,\"swizzled_direct_weight_cases\":10,\"prefill_weight_reuse_cases\":25,\"prefill_wmma_bitwise_exact\":true,\"l2_banded_tiles_bijection\":true}");
    return 0;
}
