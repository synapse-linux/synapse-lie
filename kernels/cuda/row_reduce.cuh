/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Selected contiguous F32 translation of PyTorch Reduce.cuh/SharedReduceOps.h
 * at 9186a08b2c12b534aa935ca92e3f94834939c06a. Preserve original thread
 * accumulation, alignment, X/Y trees and last-CTA reduction. BSD3 notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE. No ATen runtime. */
#ifndef LIE_CUDA_ROW_REDUCE_CUH
#define LIE_CUDA_ROW_REDUCE_CUH
#include "lie/cuda_row_reduce.h"
#include <cuda_runtime.h>
#include <cmath>

namespace lie_row_pinned {
struct MaxIndex {float value;int64_t index;};
static_assert(sizeof(MaxIndex)==16,"Original Float/I64 pair storage");
struct Sum {
    using arg_t=float;
    __device__ float identity() const {return 0.0f;}
    __device__ float combine(float a,float b) const {return a+b;}
    __device__ float reduce(float a,float b,int64_t) const {return combine(a,b);}
    __device__ float shuffle(float a,int offset) const {return __shfl_down_sync(0xffffffff,a,offset);}
    __device__ void store(float a,uint32_t row,float *value,int64_t *) const {value[row]=a;}
};
struct Amax {
    using arg_t=float;
    __device__ float identity() const {return -INFINITY;}
    __device__ float combine(float a,float b) const {return (isnan(a) || a>b)?a:b;}
    __device__ float reduce(float a,float b,int64_t) const {return combine(a,b);}
    __device__ float shuffle(float a,int offset) const {return __shfl_down_sync(0xffffffff,a,offset);}
    __device__ void store(float a,uint32_t row,float *value,int64_t *) const {value[row]=a;}
};
struct Max {
    using arg_t=MaxIndex;
    __device__ MaxIndex identity() const {return {-INFINITY,0};}
    __device__ bool greater(float a,float b,int64_t ai,int64_t bi) const {
        if(isnan(a))return isnan(b)?ai<bi:true;
        return a==b?ai<bi:a>b;
    }
    __device__ MaxIndex combine(MaxIndex a,MaxIndex b) const {
        return greater(a.value,b.value,a.index,b.index)?a:b;
    }
    __device__ MaxIndex reduce(MaxIndex a,float b,int64_t index) const {
        return greater(a.value,b,a.index,index)?a:MaxIndex{b,index};
    }
    __device__ MaxIndex shuffle(MaxIndex a,int offset) const {
        return {__shfl_down_sync(0xffffffff,a.value,offset),
                __shfl_down_sync(0xffffffff,a.index,offset)};
    }
    __device__ void store(MaxIndex a,uint32_t row,float *value,int64_t *index) const {
        value[row]=a.value;index[row]=a.index;
    }
};

template<class Ops> struct Reduction {
    using arg_t=typename Ops::arg_t;
    Ops ops;
    lie_cuda_row_reduce_config config;
    const float *src;
    float *dst;
    int64_t *indices;
    arg_t *cta_buf;
    int *semaphores;
    const uint32_t *guard;

    __device__ uint32_t input_idx() const {
        return threadIdx.x*config.input_mult[0]+threadIdx.y*config.input_mult[1]+blockIdx.y*config.input_mult[2];
    }
    __device__ uint32_t output_idx() const {
        return (threadIdx.x*config.output_mult[0]+threadIdx.y*config.output_mult[1]+
                blockIdx.x*config.step_output)*config.output_vec_size;
    }
    __device__ bool should_store(uint32_t row) const {
        return row<config.rows && (!config.input_mult[0] || threadIdx.x==0) &&
            (!config.input_mult[1] || threadIdx.y==0);
    }
    __device__ bool should_reduce_tail() const {
        return (!config.input_mult[1] || threadIdx.y==0) &&
            (!config.input_mult[2] || blockIdx.y==0);
    }
    __device__ uint32_t shared_offset(uint32_t offset) const {
        return threadIdx.x+(threadIdx.y+offset)*blockDim.x;
    }
    __device__ uint32_t staging_offset(uint32_t cta) const {
        return cta+blockIdx.x*gridDim.y;
    }
    __device__ arg_t vectorized_thread_reduce(const float *data) const {
        uint32_t end=config.columns;
        arg_t value=ops.identity();
        int shift=((uint64_t)data)%16/sizeof(float);
        if(shift>0) {
            data-=shift;end+=shift;
            if(threadIdx.x>=(uint32_t)shift && threadIdx.x<4 && should_reduce_tail())
                value=ops.reduce(value,data[threadIdx.x],threadIdx.x-shift);
            end-=4;data+=4;shift=4-shift;
        }
        uint32_t idx=input_idx(),stride=config.step_input;
        arg_t values[4];values[0]=value;
        #pragma unroll
        for(int i=1;i<4;++i)values[i]=ops.identity();
        while(idx*4+3<end) {
            float4 loaded=((const float4 *)data)[idx];
            float scalars[4]={loaded.x,loaded.y,loaded.z,loaded.w};
            #pragma unroll
            for(uint32_t i=0;i<4;++i)
                values[i]=ops.reduce(values[i],scalars[i],shift+idx*4+i);
            idx+=stride;
        }
        uint32_t tail_start=end-end%4;
        if(should_reduce_tail()) {
            uint32_t tail=tail_start+threadIdx.x;
            if(tail<end)values[0]=ops.reduce(values[0],data[tail],tail+shift);
        }
        #pragma unroll
        for(int i=1;i<4;++i)values[0]=ops.combine(values[0],values[i]);
        return values[0];
    }
    __device__ arg_t thread_reduce(const float *data) const {
        if(config.vectorize_input)return vectorized_thread_reduce(data);
        uint32_t idx=input_idx(),end=config.columns,stride=config.step_input;
        arg_t values[4];float loaded[4];
        #pragma unroll
        for(int i=0;i<4;++i)values[i]=ops.identity();
        while(idx+3*stride<end) {
            #pragma unroll
            for(uint32_t i=0;i<4;++i)loaded[i]=data[idx+i*stride];
            #pragma unroll
            for(uint32_t i=0;i<4;++i)values[i]=ops.reduce(values[i],loaded[i],idx+i*stride);
            idx+=stride*4;
        }
        uint32_t saved=idx;
        #pragma unroll
        for(uint32_t i=0;i<4;++i) {
            if(idx>=end)break;
            loaded[i]=data[idx];idx+=stride;
        }
        idx=saved;
        #pragma unroll
        for(uint32_t i=0;i<4;++i) {
            if(idx>=end)break;
            values[i]=ops.reduce(values[i],loaded[i],idx);idx+=stride;
        }
        #pragma unroll
        for(int i=1;i<4;++i)values[0]=ops.combine(values[0],values[i]);
        return values[0];
    }
    __device__ arg_t block_x_reduce(arg_t value,arg_t *shared) const {
        uint32_t dim_x=blockDim.x;
        if(dim_x>32) {
            uint32_t base=threadIdx.x+threadIdx.y*blockDim.x;
            shared[base]=value;
            for(uint32_t offset=dim_x/2;offset>=32;offset>>=1) {
                __syncthreads();
                if(threadIdx.x<offset && threadIdx.x+offset<blockDim.x) {
                    value=ops.combine(value,shared[base+offset]);shared[base]=value;
                }
            }
            dim_x=32;
        }
        __syncthreads();
        for(uint32_t offset=dim_x>>1;offset>0;offset>>=1)
            value=ops.combine(value,ops.shuffle(value,offset));
        return value;
    }
    __device__ arg_t block_y_reduce(arg_t value,arg_t *shared) const {
        shared[shared_offset(0)]=value;
        for(uint32_t offset=blockDim.y/2;offset>0;offset>>=1) {
            __syncthreads();
            if(threadIdx.y<offset && threadIdx.y+offset<blockDim.y) {
                value=ops.combine(value,shared[shared_offset(offset)]);
                shared[shared_offset(0)]=value;
            }
        }
        return value;
    }
    __device__ bool mark_block_finished() const {
        __shared__ bool last;
        __syncthreads();
        if(threadIdx.x==0 && threadIdx.y==0) {
            int previous=atomicAdd(semaphores+blockIdx.x,1);
            last=previous==(int)gridDim.y-1;
        }
        __syncthreads();return last;
    }
    __device__ void global_reduce(arg_t value,arg_t *shared,uint32_t row) const {
        bool store=should_store(row);
        if(store)cta_buf[staging_offset(blockIdx.y)]=value;
        __threadfence();__syncthreads();
        if(mark_block_finished()) {
            __threadfence();value=ops.identity();
            /* Contiguous rows always split X; final CTA ordering is Y then X,
             * whereas the initial block reduction below is X then Y. */
            uint32_t offset=threadIdx.x+threadIdx.y*blockDim.x;
            uint32_t step=blockDim.x*blockDim.y;
            for(;offset<config.ctas_per_output;offset+=step)
                value=ops.combine(value,cta_buf[staging_offset(offset)]);
            value=block_y_reduce(value,shared);
            if(config.input_mult[0])value=block_x_reduce(value,shared);
            if(store)ops.store(value,row,dst,indices);
        }
    }
    __device__ void run() const {
        if(*guard)return;
        if(config.columns==1) {
            uint32_t row=output_idx();
            if(row>=config.rows)return;
            float scalars[4];
            if(config.output_vec_size==4) {
                float4 loaded=((const float4 *)src)[row/4];
                scalars[0]=loaded.x;scalars[1]=loaded.y;scalars[2]=loaded.z;scalars[3]=loaded.w;
            } else if(config.output_vec_size==2) {
                float2 loaded=((const float2 *)src)[row/2];scalars[0]=loaded.x;scalars[1]=loaded.y;
            } else scalars[0]=src[row];
            for(uint32_t i=0;i<config.output_vec_size;++i) {
                arg_t value=ops.reduce(ops.identity(),scalars[i],0);
                #pragma unroll
                for(int accumulator=1;accumulator<4;++accumulator)
                    value=ops.combine(value,ops.identity());
                ops.store(value,row+i,dst,indices);
            }
            return;
        }
        extern __shared__ __align__(16) unsigned char row_shared[];
        arg_t *shared=(arg_t *)row_shared;
        uint32_t row=output_idx(),input=input_idx();
        arg_t value=ops.identity();
        if(row<config.rows && input<config.columns)
            value=thread_reduce(src+(uint64_t)row*config.columns);
        if(config.input_mult[0])value=block_x_reduce(value,shared);
        if(config.input_mult[1])value=block_y_reduce(value,shared);
        if(config.input_mult[2])global_reduce(value,shared,row);
        else if(should_store(row))ops.store(value,row,dst,indices);
    }
};
template<class Ops,int Threads=512> __launch_bounds__(Threads,4)
__global__ void reduce_kernel(Reduction<Ops> reduction) {reduction.run();}
}
#endif
