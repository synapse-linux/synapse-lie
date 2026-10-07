/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Typed-span launches for original NVIDIA top-k definitions in topk_pinned.cuh.
 * Original BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "cuda_topk_internal.h"
#include "topk_i64_pinned.cuh"
#include <cstdio>
#if CUB_VERSION >= 300400
#include <cuda/iterator>
#include <cuda/functional>
#elif CUB_VERSION >= 300000
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda/functional>
#else
#include <cuda/std/functional>
#endif
namespace {
using namespace lie_topk_pinned;
using Key=at::native::mbtopk::BlockIdxToKey;
#if CUB_VERSION >= 300400
using Count=::cuda::counting_iterator<uint32_t>;
using Keys=::cuda::transform_iterator<Key,Count>;
#elif CUB_VERSION >= 300000
using Count=::thrust::counting_iterator<uint32_t>;
using Keys=::thrust::transform_iterator<Key,Count>;
#else
using Count=::cub::CountingInputIterator<uint32_t>;
using Keys=::cub::TransformInputIterator<uint32_t,Key,Count>;
#endif
static lie_status result(cudaError_t status,lie_error *e) {
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
static cudaError_t scan(void *scratch,size_t &bytes,uint32_t *counts,uint32_t n,
    uint32_t blocks,cudaStream_t stream) {
    Keys keys(Count(0),Key(blocks));
    /* Original inclusive_sum_by_key uses an I64 item count, the SDK-version
     * selected iterators above, default unsigned sum and cuda::std equality. */
    return ::cub::DeviceScan::InclusiveSumByKey(scratch,bytes,keys,counts,counts,
        (int64_t)n,::cuda::std::equal_to<>(),stream);
}
template<class T> at::cuda::detail::TensorInfo<T,uint32_t> info(T *data,
    uint32_t rows,uint32_t stride) {
    at::cuda::detail::TensorInfo<T,uint32_t> result={};result.data=data;
    if(rows==1) {result.dims=1;result.sizes[0]=1;result.strides[0]=1;}
    else {result.dims=2;result.sizes[0]=rows;result.sizes[1]=1;result.strides[0]=stride;result.strides[1]=1;}
    return result;
}
template<class T,int Dim> lie_status launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *step,lie_error *e) {
    using namespace at::native;
    using Bitwise=typename TopKTypeConfig<T>::RadixType;
    const uint32_t *guard=(const uint32_t *)a->guard.data;
    auto input=info((const T *)a->input.data,z->rows,z->columns);
    auto values=info((T *)a->values.data,z->rows,z->k);
    auto indices=info((int64_t *)a->indices.data,z->rows,z->k);
    cudaStream_t stream=(cudaStream_t)a->stream;
    dim3 grid(z->grid_x,z->grid_y,z->grid_z),block(z->block_threads);
    if(step->op==LIE_TOPK_SORT) {
        /* Original sortCommon: the reduced contiguous singleton selects-2;
         * other row cohorts select2. ValueDims always uses original-1. */
        constexpr int KeyDims=Dim==1?-2:2;
        constexpr int Items=32;
        dim3 sort_grid(step->sort.grid_x,step->sort.grid_y,step->sort.grid_z);
        if(step->sort.sort_size==1024)
            radixSortKVInPlace<KeyDims,-1,32,Items><<<sort_grid,32,0,stream>>>(guard,values,z->rows,z->k,uint32_t(1),indices,uint32_t(1),(bool)z->largest);
        else if(step->sort.sort_size==2048)
            radixSortKVInPlace<KeyDims,-1,64,Items><<<sort_grid,64,0,stream>>>(guard,values,z->rows,z->k,uint32_t(1),indices,uint32_t(1),(bool)z->largest);
        else
            radixSortKVInPlace<KeyDims,-1,128,Items><<<sort_grid,128,0,stream>>>(guard,values,z->rows,z->k,uint32_t(1),indices,uint32_t(1),(bool)z->largest);
        return result(cudaGetLastError(),e);
    }
    if(step->op==LIE_TOPK_SINGLE) {
        sbtopk::gatherTopK<T,uint32_t,Dim,false><<<grid,block,0,stream>>>(guard,
            input,z->columns,z->k,(bool)z->largest,z->rows,1,values,1,indices,1,nullptr);
        return result(cudaGetLastError(),e);
    }
    auto scratch=(unsigned char *)a->scratch.data;
    T *kth=(T *)(scratch+z->kth_offset);
    uint32_t *ks=(uint32_t *)(scratch+z->ks_offset);
    Bitwise *desired=(Bitwise *)(scratch+z->desired_offset);
    short *counts=(short *)(scratch+z->counts_offset);
    uint32_t *cum=(uint32_t *)(scratch+z->cumsum_offset),*within=(uint32_t *)(scratch+z->within_offset);
    uint32_t *kth_counts=(uint32_t *)(scratch+z->kth_counts_offset);
    uint32_t *ks_in=ks+step->ping*z->rows,*ks_out=ks+(step->ping^1)*z->rows;
    Bitwise *desired_in=desired+step->ping*z->rows,*desired_out=desired+(step->ping^1)*z->rows;
    switch(step->op) {
    case LIE_TOPK_FILL:
        mbtopk::fill<uint32_t,uint32_t><<<(z->rows+511u)/512u,512,0,stream>>>(guard,ks,
            z->largest?z->columns-z->k+1:z->k,z->rows);break;
    case LIE_TOPK_DIGIT_COUNTS:
        mbtopk::computeBlockDigitCounts<T,uint32_t,Bitwise,Dim><<<grid,block,0,stream>>>(guard,
            input,z->columns,ks_in,z->rows,1,step->current_bit,z->items_per_thread,
            z->blocks_per_slice,(Bitwise)step->desired_mask,desired_in,counts);break;
    case LIE_TOPK_CUMSUM:
        mbtopk::computeDigitCumSum<<<z->rows,256,0,stream>>>(guard,counts,cum,z->blocks_per_slice);break;
    case LIE_TOPK_WITHIN:
        mbtopk::computeBlockwiseWithinKCounts<Bitwise,T><<<grid,256,0,stream>>>(guard,
            desired_in,counts,cum,ks_in,z->blocks_per_slice,step->current_bit,(bool)z->largest,
            within,kth,ks_out,desired_out,z->num_blocks);break;
    case LIE_TOPK_KTH_COUNTS:
        mbtopk::computeBlockwiseKthCounts<Bitwise><<<(z->rows+255u)/256u,256,0,stream>>>(guard,
            desired_in,counts,z->num_blocks,z->blocks_per_slice,kth_counts);break;
    case LIE_TOPK_SCAN_WITHIN:
    case LIE_TOPK_SCAN_KTH: {
        size_t bytes=(size_t)a->scan.bytes;
        return result(scan(a->scan_scratch.data,bytes,
            step->op==LIE_TOPK_SCAN_WITHIN?within:kth_counts,z->num_blocks,z->blocks_per_slice,stream),e);
    }
    case LIE_TOPK_GATHER:
        mbtopk::gatherTopK<T,uint32_t,Dim><<<grid,block,0,stream>>>(guard,
            input,z->columns,z->k,(bool)z->largest,z->rows,1,values,1,indices,1,
            z->items_per_thread,z->blocks_per_slice,kth,within,kth_counts,z->num_blocks);break;
    default:if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA top-k stage");return LIE_INVALID;
    }
    return result(cudaGetLastError(),e);
}
}
extern "C" lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *plan,lie_error *e) {
    if(!plan || plan->cub_version!=CUB_VERSION) {
        if(e)std::snprintf(e->message,sizeof(e->message),"CUDA top-k CUB plan belongs to a different SDK");
        return LIE_INVALID;
    }
    return LIE_OK;
}
extern "C" lie_status lie_cuda_topk_scan_prepare(const lie_cuda_topk_sizes *z,void *stream,
    lie_cuda_topk_scan_plan *out,lie_error *e) {
    if(!z || !out || !stream || !z->rows || z->rows>LIE_CUDA_TOPK_MAX_ROWS ||
       z->multiblock>1 || (z->multiblock && (!z->blocks_per_slice || !z->num_blocks || z->num_blocks>INT32_MAX))) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA top-k scan admission");return LIE_INVALID;
    }
    lie_cuda_topk_scan_plan prepared={};
    if(z->multiblock) {
        size_t bytes=0;
        lie_status r=result(scan(nullptr,bytes,nullptr,z->num_blocks,z->blocks_per_slice,(cudaStream_t)stream),e);
        if(r!=LIE_OK)return r;
        prepared={LIE_CUDA_TOPK_ABI,sizeof(prepared),CUB_VERSION,z->num_blocks,z->blocks_per_slice,bytes};
    }
    *out=prepared;return LIE_OK;
}
extern "C" lie_status lie_cuda_topk_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *step,lie_error *e) {
    if(step->scalar_bytes==4)
        return z->tensor_dims==1?launch<float,1>(a,z,step,e):launch<float,2>(a,z,step,e);
    if(step->scalar_bytes==8)
        return z->tensor_dims==1?launch<double,1>(a,z,step,e):launch<double,2>(a,z,step,e);
    if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA top-k scalar width");
    return LIE_INVALID;
}
extern "C" lie_status lie_cuda_topk_i64_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *step,lie_error *e) {
    return z->tensor_dims==1?launch<int64_t,1>(a,z,step,e):launch<int64_t,2>(a,z,step,e);
}
