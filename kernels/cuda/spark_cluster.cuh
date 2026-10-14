// SPDX-License-Identifier: MIT AND Apache-2.0
// Ordered distributed-shared reduction adapted from feature/dgx-spark
// 89eb38d9 / TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788 qmm.cu.
// Retain third_party/tensorfold-v061-path/{LICENSE,NOTICE} and TensorFold-LICENSE.
#pragma once
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lie_spark_cluster {
template<int BM,int BN,bool F32>
__device__ __forceinline__ void finish_ordered(float *mine,void *output,
    unsigned m,unsigned n,unsigned m0,unsigned n0,unsigned split_k) {
#if __CUDA_ARCH__ >= 900
    auto cluster=cooperative_groups::this_cluster();
    cluster.sync();
    if(blockIdx.z==0) {
        for(unsigned at=threadIdx.x;at<BM*BN;at+=blockDim.x) {
            const unsigned row=m0+at/BN,col=n0+at%BN;
            if(row>=m||col>=n)continue;
            float value=mine[at];
            // Same ascending K-slice additions and final rounding as the
            // buffered reducer; every peer retains its shared slot until read.
            for(unsigned peer=1;peer<split_k;++peer)
                value+=cluster.map_shared_rank(mine,peer)[at];
            const size_t index=(size_t)row*n+col;
            if constexpr(F32)static_cast<float*>(output)[index]=value;
            else static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
        }
    }
    cluster.sync();
#else
    __trap(); // The host never selects clusters before SM90.
#endif
}

inline bool unsupported(cudaError_t status) {
    return status==cudaErrorInvalidValue||status==cudaErrorInvalidConfiguration||
        status==cudaErrorNotSupported;
}

template<class Kernel>
cudaError_t prepare(Kernel kernel,dim3 grid,dim3 block,size_t shared,
    cudaStream_t stream,unsigned split_k,cudaLaunchConfig_t &config,
    cudaLaunchAttribute &attribute,bool &eligible) {
    eligible=false;
    if(split_k<2u||split_k>8u||grid.z!=split_k)return cudaSuccess;
    int device=0,supported=0;
    cudaError_t status=cudaGetDevice(&device);
    if(status!=cudaSuccess)return status;
    status=cudaDeviceGetAttribute(&supported,cudaDevAttrClusterLaunch,device);
    if(status!=cudaSuccess)return status;
    if(!supported)return cudaSuccess;
    if(shared>48u*1024u) {
        status=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared);
        if(status!=cudaSuccess) {
            if(unsupported(status)) {(void)cudaGetLastError();return cudaSuccess;}
            return status;
        }
    }
    config={};attribute={};
    config.gridDim=grid;config.blockDim=block;
    config.dynamicSmemBytes=shared;config.stream=stream;
    attribute.id=cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x=1;attribute.val.clusterDim.y=1;
    attribute.val.clusterDim.z=split_k;
    config.attrs=&attribute;config.numAttrs=1;
    int active=0;
    status=cudaOccupancyMaxActiveClusters(&active,reinterpret_cast<const void*>(kernel),&config);
    if(status!=cudaSuccess) {
        if(unsupported(status)) {(void)cudaGetLastError();return cudaSuccess;}
        return status;
    }
    eligible=active>0;
    return cudaSuccess;
}
}
