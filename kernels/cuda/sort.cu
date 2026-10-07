/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original numerical definitions in sort_pinned.cuh; C17 owns scheduling.
 * BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "cuda_sort_internal.h"
#include "sort_i64_traits.cuh"
#include "sort_pinned.cuh"
#include <cstdio>
namespace {
using namespace lie_sort_pinned;
using Opaque=at::cuda::cub::detail::OpaqueType<8>;
static lie_status result(cudaError_t status,lie_error *e) {
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
template<class T> cudaError_t pairs(void *scratch,size_t &bytes,const T *input,T *output,
    const void *indices,void *sorted,int64_t n,bool descending,cudaStream_t stream) {
    /* Original radix_sort_pairs_impl uses OpaqueType<8>, not int2/I64 CUB
     * template values; retain the same type, 64-bit item count and bit range. */
    if(descending)return ::cub::DeviceRadixSort::SortPairsDescending(scratch,bytes,input,output,
        (const Opaque *)indices,(Opaque *)sorted,n,int64_t(0),int64_t(sizeof(T)*8),stream);
    return ::cub::DeviceRadixSort::SortPairs(scratch,bytes,input,output,
        (const Opaque *)indices,(Opaque *)sorted,n,int64_t(0),int64_t(sizeof(T)*8),stream);
}
static cudaError_t segment_keys(void *scratch,size_t &bytes,const int64_t *input,
    int64_t *output,int64_t n,uint32_t bits,cudaStream_t stream) {
    return ::cub::DeviceRadixSort::SortKeys(scratch,bytes,input,output,n,int64_t(0),int64_t(bits),stream);
}
template<class T> cudaError_t segmented(void *scratch,size_t &bytes,const T *input,T *output,
    const int64_t *indices,int64_t *sorted,const lie_cuda_sort_sizes *z,cudaStream_t stream) {
    using at::native::offset_t;
    if(z->descending)return ::cub::DeviceSegmentedRadixSort::SortPairsDescending(scratch,bytes,
        input,output,indices,sorted,(int64_t)z->elements,(int64_t)z->rows,
        offset_t{(int)z->columns,0},offset_t{(int)z->columns,1},int64_t(0),int64_t(sizeof(T)*8),stream);
    return ::cub::DeviceSegmentedRadixSort::SortPairs(scratch,bytes,
        input,output,indices,sorted,(int64_t)z->elements,(int64_t)z->rows,
        offset_t{(int)z->columns,0},offset_t{(int)z->columns,1},int64_t(0),int64_t(sizeof(T)*8),stream);
}
template<class T,int D> cudaError_t occupancy(uint32_t kind,int *grid) {
    using namespace at::native;
    int block=0;
    if(kind==LIE_CUDA_SORT_BITONIC)return cudaOccupancyMaxPotentialBlockSize(grid,&block,
        at::native::occupancy::bitonicSortKVInPlace<D,-1,16,16,T,int64_t,LTOp<T,true>,uint32_t>,0,256);
    return cudaOccupancyMaxPotentialBlockSize(grid,&block,
        at::native::occupancy::warpMergeSortKVInPlace<D,-1,128,16,T,int64_t,LTOp<T,true>,uint32_t,32>,0,512);
}
template<class T> lie_status prepare(lie_cuda_sort_sizes z,void *stream,lie_cuda_sort_sdk_plan *p,lie_error *e) {
    cudaStream_t queue=(cudaStream_t)stream;
    if(z.kind==LIE_CUDA_SORT_BITONIC || z.kind==LIE_CUDA_SORT_WARP) {
        int grid=0;cudaError_t status=z.key_dims==-2?occupancy<T,-2>(z.kind,&grid):occupancy<T,2>(z.kind,&grid);
        if(status!=cudaSuccess)return result(status,e);
        if(grid<=0) {if(e)std::snprintf(e->message,sizeof(e->message),"Invalid original small-sort occupancy");return LIE_BACKEND_FAILED;}
        p->minimum_grid=(uint32_t)grid;return LIE_OK;
    }
    size_t bytes=0;
    if(z.kind==LIE_CUDA_SORT_LARGE_SEGMENTS || z.kind==LIE_CUDA_SORT_FULL_SEGMENTS) {
        cudaError_t status=pairs<T>(nullptr,bytes,nullptr,nullptr,nullptr,nullptr,
            z.kind==LIE_CUDA_SORT_LARGE_SEGMENTS?(int64_t)z.columns:(int64_t)z.elements,(bool)z.descending,queue);
        if(status!=cudaSuccess)return result(status,e);
        p->primary_bytes=bytes;
        if(z.kind==LIE_CUDA_SORT_FULL_SEGMENTS) {
            bytes=0;status=segment_keys(nullptr,bytes,nullptr,nullptr,(int64_t)z.elements,z.segment_bits,queue);
            if(status!=cudaSuccess)return result(status,e);p->segment_bytes=bytes;
        }
    } else if(z.kind==LIE_CUDA_SORT_SEGMENTED) {
        cudaError_t status=segmented<T>(nullptr,bytes,nullptr,nullptr,nullptr,nullptr,&z,queue);
        if(status!=cudaSuccess)return result(status,e);p->primary_bytes=bytes;
    }
    return LIE_OK;
}
template<class T> at::cuda::detail::TensorInfo<T,uint32_t> info(T *data,uint32_t rows,uint32_t columns) {
    at::cuda::detail::TensorInfo<T,uint32_t> out={};out.data=data;
    if(rows==1) {out.dims=1;out.sizes[0]=1;out.strides[0]=1;}
    else {out.dims=2;out.sizes[0]=rows;out.sizes[1]=1;out.strides[0]=columns;out.strides[1]=1;}
    return out;
}
/* Original Sort.cu lower_bound/upper_bound: integer min/max, floating -inf/
 * NaN. Existing float branches retain their prior expressions. */
template<class T> __host__ __device__ T lower_key() {
    if constexpr(std::is_integral_v<T>)return std::numeric_limits<T>::lowest();
    else return -std::numeric_limits<T>::infinity();
}
template<class T> __host__ __device__ T upper_key() {
    if constexpr(std::is_integral_v<T>)return std::numeric_limits<T>::max();
    else return T(NAN);
}
template<class T,int D> lie_status launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *step,lie_error *e) {
    using namespace at::native;
    auto queue=(cudaStream_t)a->stream;auto guard=(const uint32_t *)a->guard.data;
    auto input=(const T *)a->input.data;auto values=(T *)a->values.data;auto indices=(int64_t *)a->indices.data;
    if(step->op==LIE_SORT_INPLACE) {
        auto keys=info(values,z->rows,z->columns);auto ids=info(indices,z->rows,z->columns);
        dim3 grid(z->grid_x,z->grid_y,z->grid_z),block(z->block_x,z->block_y);
        if(z->kind==LIE_CUDA_SORT_BITONIC) {
            if(z->descending)bitonicSortKVInPlace<D,-1,16,16><<<grid,block,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),GTOp<T,true>());
            else bitonicSortKVInPlace<D,-1,16,16><<<grid,block,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),LTOp<T,true>());
        } else if(z->kind==LIE_CUDA_SORT_WARP) {
            if(z->descending)warpMergeSortKVInPlace<D,-1,128,16,T,int64_t,GTOp<T,true>,uint32_t,32><<<grid,block,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),GTOp<T,true>(),lower_key<T>());
            else warpMergeSortKVInPlace<D,-1,128,16,T,int64_t,LTOp<T,true>,uint32_t,32><<<grid,block,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),LTOp<T,true>(),upper_key<T>());
        } else if(z->sort_size==1024)radixSortKVInPlace<D,-1,32,32><<<grid,32,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),(bool)z->descending);
        else if(z->sort_size==2048)radixSortKVInPlace<D,-1,64,32><<<grid,64,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),(bool)z->descending);
        else radixSortKVInPlace<D,-1,128,32><<<grid,128,0,queue>>>(guard,keys,z->rows,z->columns,uint32_t(1),ids,uint32_t(1),(bool)z->descending);
        return result(cudaGetLastError(),e);
    }
    auto scratch=(unsigned char *)a->scratch.data;
    auto first=scratch+z->reverse_offset;auto second=scratch+z->pairs_offset;
    dim3 grid(z->grid_x),block(z->block_x);
    at::cuda::detail::IntDivider<uint32_t> divider(z->columns);
    switch(step->op) {
    case LIE_SORT_FILL_REVERSE:
        fill_reverse_indices_kernel<<<grid,block,0,queue>>>(guard,(int64_t *)first,
            z->kind==LIE_CUDA_SORT_LARGE_SEGMENTS?(int)z->columns:(int)z->elements,divider);break;
    case LIE_SORT_FILL_PAIRS:
        fill_index_and_segment_kernel<<<grid,block,0,queue>>>(guard,(int2 *)first,(int)z->elements,divider);break;
    case LIE_SORT_PAIRS: {
        size_t bytes=(size_t)a->sdk.primary_bytes;
        if(z->kind==LIE_CUDA_SORT_LARGE_SEGMENTS) {
            uint64_t offset=(uint64_t)step->row*z->columns;
            return result(pairs(a->primary_scratch.data,bytes,input+offset,values+offset,first,
                indices+offset,(int64_t)z->columns,(bool)z->descending,queue),e);
        }
        return result(pairs(a->primary_scratch.data,bytes,input,(T *)(scratch+z->discarded_offset),
            first,second,(int64_t)z->elements,(bool)z->descending,queue),e);
    }
    case LIE_SORT_SEGMENT_KEYS: {
        size_t bytes=(size_t)a->sdk.segment_bytes;
        return result(segment_keys(a->segment_scratch.data,bytes,(const int64_t *)second,
            (int64_t *)first,(int64_t)z->elements,z->segment_bits,queue),e);
    }
    case LIE_SORT_POSTPROCESS:
        sort_postprocess_kernel<T><<<(z->elements+511u)/512u,512,0,queue>>>(guard,input,values,indices,(const int2 *)first,(int)z->rows,(int)z->columns);break;
    case LIE_SORT_SEGMENTED_PAIRS: {
        size_t bytes=(size_t)a->sdk.primary_bytes;
        return result(segmented(a->primary_scratch.data,bytes,input,values,(const int64_t *)first,indices,z,queue),e);
    }
    default:if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA sort stage");return LIE_INVALID;
    }
    return result(cudaGetLastError(),e);
}
}
extern "C" lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *p,lie_error *e) {
    if(!p || p->cub_version!=CUB_VERSION) {if(e)std::snprintf(e->message,sizeof(e->message),"CUDA sort plan belongs to a different SDK");return LIE_INVALID;}
    return LIE_OK;
}
extern "C" lie_status lie_cuda_sort_prepare(uint32_t rows,uint32_t columns,uint32_t width,
    uint32_t descending,uint32_t mode,void *stream,lie_cuda_sort_sdk_plan *out,lie_error *e) {
    if(!out || !stream) {if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA sort admission");return LIE_INVALID;}
    lie_cuda_sort_sizes z;lie_status status=lie_cuda_sort_plan(rows,columns,width,descending,mode,1,&z,e);
    if(status!=LIE_OK)return status;
    lie_cuda_sort_sdk_plan p={1,sizeof(p),CUB_VERSION,rows,columns,width,descending,mode,0,0,0};
    status=width==4?prepare<float>(z,stream,&p,e):prepare<double>(z,stream,&p,e);
    if(status==LIE_OK)*out=p;return status;
}
extern "C" lie_status lie_cuda_sort_i64_prepare(uint32_t rows,uint32_t columns,uint32_t descending,
    uint32_t mode,void *stream,lie_cuda_sort_sdk_plan *out,lie_error *e) {
    if(!out || !stream){if(e)std::snprintf(e->message,sizeof(e->message),"Invalid signed-I64 sort admission");return LIE_INVALID;}
    lie_cuda_sort_sizes z;lie_status status=lie_cuda_sort_plan(rows,columns,8,descending,mode,1,&z,e);
    if(status!=LIE_OK)return status;
    lie_cuda_sort_sdk_plan p={1,sizeof(p),CUB_VERSION,rows,columns,8,descending,mode,0,0,0};
    status=prepare<int64_t>(z,stream,&p,e);if(status==LIE_OK)*out=p;return status;
}
extern "C" lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *step,lie_error *e) {
    if(z->scalar_bytes==4)return z->key_dims==-2?launch<float,-2>(a,z,step,e):launch<float,2>(a,z,step,e);
    return z->key_dims==-2?launch<double,-2>(a,z,step,e):launch<double,2>(a,z,step,e);
}
extern "C" lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *step,lie_error *e) {
    return z->key_dims==-2?launch<int64_t,-2>(a,z,step,e):launch<int64_t,2>(a,z,step,e);
}
