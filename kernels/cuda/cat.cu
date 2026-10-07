/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original Shape.cu cat kernels/metadata retain BSD3 attribution in capsule. */
#include "cuda_cat_internal.h"
#include "cat_pinned.cuh"
#include <cstdio>
namespace lie_cat_pinned {
template<class T,int B,int S,int D>
cudaError_t launch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b) {
    CatArrInputTensorMetadata<T,unsigned int,B,S> meta={};
    TensorSizeStride<unsigned int,CAT_ARRAY_MAX_INPUT_DIMS> out={};
    for(int d=0;d<2;++d){out.tensorSize[d]=b->output_shape[d];out.tensorStride[d]=b->output_stride[d];}
    uint32_t offset=b->offset;
    for(uint32_t i=0;i<b->count;++i) {
        const lie_cuda_cat_input *x=&a->inputs[b->first+i];
        uint32_t n=x->rows*x->columns,dim=n?(a->dimension?x->columns:x->rows):0;
        meta.input[i]=(const T*)x->data.data;meta.offset[i]=offset;meta.dimSize[i]=dim;meta.nElements[i]=n;
        meta.isContiguous[i]=S==1;
        if constexpr(S>1) {
            meta.tensorStride[i].tensorSize[0]=x->rows;meta.tensorStride[i].tensorSize[1]=x->columns;
            meta.tensorStride[i].tensorStride[0]=x->row_broadcast?0:(x->columns?x->columns:1);
            meta.tensorStride[i].tensorStride[1]=1;
        }
        offset+=dim;
    }
    dim3 grid(b->grid_x,b->grid_y),block(b->block_x);auto stream=(cudaStream_t)a->stream;
    auto guard=(const uint32_t*)a->guard.data;auto output=(T*)a->output.data;
    if(b->kind==LIE_CAT_VECTOR) {
        CatArrayBatchedCopy_vectorized<T,unsigned int,D,B,S,16,16/sizeof(T)><<<grid,block,0,stream>>>(guard,(char*)output,meta,out,(int)a->dimension,b->trailing_size);
    } else if(b->kind==LIE_CAT_ALIGNED) {
        CatArrayBatchedCopy_alignedK_contig<T,unsigned int,D,B,S,sizeof(T)==2?8:16><<<grid,block,0,stream>>>(guard,output,meta,out,(int)a->dimension,a->dimension?1u:z->columns);
    } else if(b->kind==LIE_CAT_CONTIGUOUS) {
        CatArrayBatchedCopy_contig<T,unsigned int,D,B,S><<<grid,block,0,stream>>>(guard,output,meta,out,(int)a->dimension,a->dimension?1u:z->columns);
    } else {
        CatArrayBatchedCopy<T,unsigned int,D,B,S><<<grid,block,0,stream>>>(guard,output,meta,out,(int)a->dimension,a->dimension?1u:z->columns);
    }
    return cudaGetLastError();
}
template<class T>
cudaError_t dispatch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b) {
    if(!z->all_contiguous)return launch<T,64,64,2>(a,z,b);
    return b->dimensions==1?launch<T,128,1,1>(a,z,b):launch<T,128,1,2>(a,z,b);
}
}
extern "C" lie_status lie_cuda_cat_launch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b,lie_error *e) {
    using namespace lie_cat_pinned;cudaError_t status=cudaErrorInvalidValue;
    switch(a->scalar_bytes) {
    case 2:status=dispatch<OpaqueType<2>>(a,z,b);break;
    case 4:status=dispatch<OpaqueType<4>>(a,z,b);break;
    case 8:status=dispatch<OpaqueType<8>>(a,z,b);break;
    }
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
