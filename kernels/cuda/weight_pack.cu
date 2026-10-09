// SPDX-License-Identifier: MIT AND Apache-2.0
// qmm.pack/tile_words, original experts_pack.cu, cuda/nvfp4/{experts.py::_pack,nvfp4.py::_tile_bits}
// and cuda/nvfp4/linear.py::{_fragment_order,Mx8Linear.from_checkpoint,Fp8BlockLinear} at TensorFold
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788; frozen LICENSE/NOTICE retained.
// C ABI/checked composition is first-party MIT. No CPU model forward.
#include "lie/cuda_weight_pack.h"
#include "lie/nvfp4_expert.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <stdint.h>
namespace {
lie_status result(cudaError_t c,lie_error *e) {
    if(c==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA weight preparation failed: %s; retain sources and drain stream",cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
__global__ void fragment_words(const uint32_t *src,uint32_t *out,uint32_t rows,uint32_t k8,
    uint32_t groups,uint32_t start,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    uint32_t lane=i%4;uint64_t t=i/4;
    uint32_t r=t%8;t/=8;uint32_t j=t%8;t/=8;
    uint32_t group=t%groups;uint64_t tile=t/groups;
    uint64_t row=start+tile*64+j*8+r;uint32_t word=0;
    if(row<rows) {
        constexpr unsigned offsets[]={0,8,16,24,1,9,17,25};
        for(unsigned nib=0;nib<8;++nib) {
            uint32_t col=group*32+2*lane+offsets[nib];
            word|=((src[row*k8+col/8]>>(4*(col%8)))&15u)<<(4*nib);
        }
    }
    out[(uint64_t)start*k8+i]=word;
}
__global__ void tiled_words(const uint32_t *src,uint32_t *out,uint32_t rows,uint32_t k8,
    uint32_t groups,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    uint32_t lane=i%4;uint64_t t=i/4;uint32_t r=t%64;t/=64;
    uint32_t group=t%groups;uint64_t row=(t/groups)*64+r;
    out[i]=row<rows?src[row*k8+group*4+lane]:0;
}
__global__ void major(const uint16_t *src,uint16_t *out,uint32_t rows,uint32_t padded,uint32_t groups) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=(uint64_t)padded*groups)return;
    uint32_t row=i%padded;uint64_t group=i/padded;
    out[i]=row<rows?src[(uint64_t)row*groups+group]:0;
}
// Complete original numerical kernel below; Torch tensor/launch wrappers are
// replaced with the checked C ABI. Indexing, shuffle and launch bounds remain.
__device__ __forceinline__ uint32_t shuffle(uint32_t w) {
    uint32_t even=w&0x0F0F0F0Fu,odd=(w>>4)&0x0F0F0F0Fu;
    even=(even|(even>>4))&0x00FF00FFu;
    odd=(odd|(odd>>4))&0x00FF00FFu;
    even=(even|(even>>8))&0x0000FFFFu;
    odd=(odd|(odd>>8))&0x0000FFFFu;
    return even|(odd<<16);
}
template<int H>
__global__ void __launch_bounds__(32*4*H+32)
pack_kernel(const uint32_t* __restrict__ words,const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ biases,uint32_t* __restrict__ out,int n,int k8,int kg,int nb) {
    constexpr int WORDS=32*4*H;
    const int g=blockIdx.x,b=blockIdx.y,e=blockIdx.z,i=threadIdx.x;
    uint32_t* dst=out+((static_cast<int64_t>(e)*nb+b)*kg+g)*(WORDS+32);
    if(i<WORDS) {
        const int row=i/(4*H),kk=i%(4*H);
        const int t=row/8,r=row%8,q=kk/H,j=kk%H;
        const uint32_t w=words[(static_cast<int64_t>(e)*n+b*32+row)*k8+g*4*H+kk];
        const int f=((t*H+j)*8+r)*4+q;
        dst[(f/128)*128+(f%32)*4+(f/32)%4]=shuffle(w);
    } else {
        const int s=i-WORDS;
        const int p=s/8,t=s%4;
        const uint16_t* src=(s/4)%2?biases:scales;
        const int64_t at=(static_cast<int64_t>(e)*n+b*32+t*8+p*2)*kg+g;
        dst[WORDS+s]=static_cast<uint32_t>(src[at])|(static_cast<uint32_t>(src[at+kg])<<16);
    }
}
}
extern "C" lie_status lie_cuda_weight_pack_enqueue(const lie_cuda_weight_pack_args *a,lie_error *e) {
    lie_cuda_weight_pack_sizes sizes;lie_status s=lie_cuda_weight_pack_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=(cudaStream_t)a->stream;uint32_t groups=a->columns/32,k8=a->columns/8;
    const uint32_t *words=(const uint32_t*)a->words.data;uint32_t *out=(uint32_t*)a->out_words.data;
    if(a->layout==LIE_CUDA_WEIGHT_FRAGMENT) {
        // Preserve original pack(chunk=4096) boundaries, including zero rows.
        for(uint32_t start=0;start<sizes.packed.padded_rows;start+=4096) {
            uint32_t rows=sizes.packed.padded_rows-start;if(rows>4096)rows=4096;uint64_t count=(uint64_t)rows*k8;
            fragment_words<<<(count+255)/256,256,0,stream>>>(words,out,a->rows,k8,groups,start,count);
            s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
        }
    } else {
        uint64_t count=sizes.packed.words_bytes/4;
        tiled_words<<<(count+255)/256,256,0,stream>>>(words,out,a->rows,k8,groups,count);
        s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    }
    uint32_t padded=a->layout==LIE_CUDA_WEIGHT_FRAGMENT?sizes.packed.padded_rows:a->rows;
    uint64_t parameters=(uint64_t)padded*groups;
    major<<<(parameters+255)/256,256,0,stream>>>((const uint16_t*)a->scales.data,(uint16_t*)a->out_scales.data,a->rows,padded,groups);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    major<<<(parameters+255)/256,256,0,stream>>>((const uint16_t*)a->biases.data,(uint16_t*)a->out_biases.data,a->rows,padded,groups);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_weight_stack_enqueue(const lie_cuda_weight_stack_args *a,lie_error *e) {
    lie_affine4_layout total;lie_status s=lie_cuda_weight_stack_validate(a,&total,e);if(s!=LIE_OK)return s;
    lie_cuda_span dst[]={a->words,a->scales,a->biases};cudaStream_t stream=(cudaStream_t)a->stream;
    for(unsigned plane=0;plane<3;++plane) {
        size_t at=0;
        for(uint32_t i=0;i<a->count;++i) {
            const lie_cuda_weight_stack_part *p=a->parts+i;lie_affine4_layout raw;
            s=lie_affine4_plan(p->rows,a->columns,0,&raw,e);if(s!=LIE_OK)return s;
            lie_cuda_span src[]={p->words,p->scales,p->biases};
            size_t bytes=plane==0?raw.words_bytes:raw.biases_offset-raw.scales_offset;
            s=result(cudaMemcpyAsync((unsigned char*)dst[plane].data+at,src[plane].data,bytes,cudaMemcpyDeviceToDevice,stream),e);
            if(s!=LIE_OK)return s;at+=bytes;
        }
    }
    return LIE_OK;
}
extern "C" lie_status lie_cuda_expert_pack_enqueue(const lie_cuda_expert_pack_args *a,lie_error *e) {
    lie_cuda_expert_pack_sizes sizes;lie_status s=lie_cuda_expert_pack_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    dim3 grid(a->columns/a->group,a->rows/32,a->experts);cudaStream_t stream=(cudaStream_t)a->stream;
    const uint32_t *w=(const uint32_t*)a->words.data;const uint16_t *sc=(const uint16_t*)a->scales.data,*b=(const uint16_t*)a->biases.data;
    uint32_t *out=(uint32_t*)a->output.data;
    if(a->group==32)pack_kernel<1><<<grid,32*4+32,0,stream>>>(w,sc,b,out,a->rows,a->columns/8,a->columns/32,a->rows/32);
    else pack_kernel<2><<<grid,32*8+32,0,stream>>>(w,sc,b,out,a->rows,a->columns/8,a->columns/64,a->rows/32);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_expert_stack_enqueue(const lie_cuda_expert_stack_args *a,lie_error *e) {
    lie_cuda_expert_pack_sizes sizes;lie_status s=lie_cuda_expert_stack_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<a->matrices;++i) {
        s=result(cudaMemcpy2DAsync((unsigned char*)a->output.data+(size_t)i*sizes.block_bytes,
            (size_t)a->matrices*sizes.block_bytes,a->input[i].data,sizes.block_bytes,sizes.block_bytes,
            (size_t)sizes.blocks,cudaMemcpyDeviceToDevice,(cudaStream_t)a->stream),e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
namespace {
/* Byte permutation of pinned cuda/nvfp4/experts.py::_pack. One CUDA block
 * writes one 32-output x 32-input expert block: 128 code words, then 16
 * words containing the 64 original E4M3 scale bytes. */
__global__ void nvfp4_expert_pack_kernel(const uint8_t *codes,const uint8_t *scales,uint32_t *out,
                                         uint32_t n,uint32_t k,uint32_t nb,uint32_t kg) {
    uint32_t g=blockIdx.x,cb=blockIdx.y,expert=blockIdx.z,i=threadIdx.x;
    if(i>=144)return;
    uint32_t word=0;
    if(i<128) {
        uint32_t gq=i/16,t=(i/4)%4,j=i%4;
        uint32_t row=cb*32+j*8+gq;
        for(uint32_t h=0;h<2;++h)for(uint32_t q=0;q<4;++q) {
            uint32_t col=g*32+h*16+t*4+q;
            uint64_t at=((uint64_t)expert*n+row)*(k/2)+col/2;
            uint32_t nib=(codes[at]>>(4*(col&1u)))&15u;
            uint32_t slot=2*h+q/2+4*(q&1u);
            word|=nib<<(4*slot);
        }
    } else {
        for(uint32_t b=0;b<4;++b) {
            uint32_t x=(i-128)*4+b,t=x/16,h=(x/8)%2,j=(x/2)%4,c=x%2;
            uint32_t row=cb*32+j*8+t*2+c;
            uint64_t at=((uint64_t)expert*n+row)*(k/16)+g*2+h;
            word|=(uint32_t)scales[at]<<(8*b);
        }
    }
    uint64_t block=((uint64_t)expert*nb+cb)*kg+g;
    out[block*144+i]=word;
}
}
extern "C" lie_status lie_cuda_nvfp4_expert_pack_enqueue(const lie_cuda_nvfp4_expert_pack_args *a,lie_error *e) {
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    lie_status s=lie_cuda_nvfp4_expert_pack_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    dim3 grid(a->columns/32,a->rows/32,a->experts);
    nvfp4_expert_pack_kernel<<<grid,160,0,(cudaStream_t)a->stream>>>(
        (const uint8_t*)a->codes.data,(const uint8_t*)a->scales.data,(uint32_t*)a->output.data,
        a->rows,a->columns,a->rows/32,a->columns/32);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_nvfp4_expert_stack_enqueue(const lie_cuda_nvfp4_expert_stack_args *a,lie_error *e) {
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    lie_status s=lie_cuda_nvfp4_expert_stack_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    const lie_cuda_span inputs[]={a->gate,a->up};
    for(uint32_t i=0;i<2;++i) {
        s=result(cudaMemcpy2DAsync((unsigned char*)a->output.data+i*LIE_NVFP4_EXPERT_BLOCK_BYTES,
            2*LIE_NVFP4_EXPERT_BLOCK_BYTES,inputs[i].data,LIE_NVFP4_EXPERT_BLOCK_BYTES,
            LIE_NVFP4_EXPERT_BLOCK_BYTES,(size_t)sizes.blocks,cudaMemcpyDeviceToDevice,
            (cudaStream_t)a->stream),e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
namespace {
__global__ void bf16_fp4_tile(const uint16_t *src,uint16_t *out,uint32_t n,uint32_t k) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;
    uint64_t count=(uint64_t)n*k;if(i>=count)return;
    uint32_t row=i%64,kin=(i/64)%64,kg=(i/4096)%(k/64);
    uint64_t nb=i/((uint64_t)k*64);
    out[i]=src[(nb*64+row)*(uint64_t)k+(uint64_t)kg*64+kin];
}
__global__ void bf16_fp4_one(float *out,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;
    if(i<count)out[i]=1.0f;
}
}
extern "C" lie_status lie_cuda_bf16_fp4_table_enqueue(const lie_cuda_bf16_fp4_table_args *a,lie_error *e) {
    lie_cuda_bf16_fp4_table_sizes sizes;
    lie_status s=lie_cuda_bf16_fp4_table_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=(cudaStream_t)a->stream;
    uint64_t scale=sizes.scale/4,cells=sizes.input/2,rows=a->rows;
    bf16_fp4_one<<<(scale+255)/256,256,0,stream>>>((float*)a->scale.data,scale);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    bf16_fp4_tile<<<(cells+255)/256,256,0,stream>>>(
        (const uint16_t*)a->input.data,(uint16_t*)a->tiled.data,a->rows,a->columns);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    bf16_fp4_one<<<(rows+255)/256,256,0,stream>>>((float*)a->scale2.data,rows);
    return result(cudaGetLastError(),e);
}
namespace {
__global__ void weight_to_bf16(const void *src,uint16_t *dst,uint32_t count,uint32_t dtype) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    if(dtype==LIE_WEIGHT_BF16)dst[i]=((const uint16_t*)src)[i];
    else {
        float x=dtype==LIE_WEIGHT_F16?__half2float(((const __half*)src)[i]):
            dtype==LIE_WEIGHT_F8_E4M3?
                __half2float(__half(__nv_cvt_fp8_to_halfraw(
                    ((const uint8_t*)src)[i],__NV_E4M3))):((const float*)src)[i];
        ((__nv_bfloat16*)dst)[i]=__float2bfloat16_rn(x);
    }
}
}
extern "C" lie_status lie_cuda_weight_bf16_cast_enqueue(const lie_cuda_weight_bf16_cast_args *a,lie_error *e) {
    lie_status s=lie_cuda_weight_bf16_cast_validate(a,e);if(s!=LIE_OK)return s;
    weight_to_bf16<<<((uint64_t)a->count+255)/256,256,0,(cudaStream_t)a->stream>>>(
        a->input.data,(uint16_t*)a->output.data,a->count,a->dtype);
    return result(cudaGetLastError(),e);
}
namespace {
__global__ void weight_to_plain_f32(const void *src,float *dst,uint32_t count,uint32_t dtype) {
    uint32_t i=blockIdx.x*256+threadIdx.x;if(i>=count)return;
    if(dtype==LIE_WEIGHT_F32)dst[i]=((const float*)src)[i];
    else if(dtype==LIE_WEIGHT_F16)dst[i]=__half2float(((const __half*)src)[i]);
    else if(dtype==LIE_WEIGHT_F8_E4M3)
        dst[i]=__half2float(__half(__nv_cvt_fp8_to_halfraw(
            ((const uint8_t*)src)[i],__NV_E4M3)));
    else dst[i]=__bfloat162float(((const __nv_bfloat16*)src)[i]);
}
}
extern "C" lie_status lie_cuda_weight_plain_f32_enqueue(const lie_cuda_weight_plain_f32_args *a,lie_error *e) {
    lie_status s=lie_cuda_weight_plain_f32_validate(a,e);if(s!=LIE_OK)return s;
    weight_to_plain_f32<<<(a->count+255)/256,256,0,(cudaStream_t)a->stream>>>(
        a->input.data,(float*)a->output.data,a->count,a->dtype);
    return result(cudaGetLastError(),e);
}
namespace {
__global__ void mxfp8_fragment(const uint8_t *src,uint8_t *out,uint32_t n,uint32_t k,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    uint32_t byte=i%8;uint64_t t=i/8;
    uint32_t half=t%2;t/=2;uint32_t lane=t%32;t/=32;
    uint32_t group=t%8;t/=8;uint32_t kg=t%(k/64);uint64_t nb=t/(k/64);
    uint32_t p=16*(byte/4)+4*(lane%4)+(byte%4);
    uint32_t kin=16*(p/16)+2*((p%16)/4)+(p%2)+8*((p%4)/2);
    uint64_t row=nb*64+group*8+lane/4,col=(uint64_t)kg*64+half*32+kin;
    out[i]=row<n?src[row*k+col]:0;
}
__global__ void mxfp8_scale_tile(const uint8_t *src,uint8_t *out,uint32_t n,uint32_t k,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    uint32_t side=i%2;uint64_t t=i/2;uint32_t row=t%64;t/=64;
    uint32_t kg=t%(k/64);uint64_t nb=t/(k/64);
    uint64_t source_row=nb*64+row;
    out[i]=source_row<n?src[source_row*(k/32)+(uint64_t)kg*2+side]:127;
}
}
extern "C" lie_status lie_cuda_mxfp8_face_enqueue(const lie_cuda_mxfp8_face_args *a,lie_error *e) {
    lie_cuda_mxfp8_face_sizes z;
    lie_status s=lie_cuda_mxfp8_face_validate(a,&z,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=(cudaStream_t)a->stream;
    mxfp8_fragment<<<(z.out_weight+255)/256,256,0,stream>>>(
        (const uint8_t*)a->weight.data,(uint8_t*)a->out_weight.data,a->rows,a->columns,z.out_weight);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    mxfp8_scale_tile<<<(z.out_scale+255)/256,256,0,stream>>>(
        (const uint8_t*)a->scale.data,(uint8_t*)a->out_scale.data,a->rows,a->columns,z.out_scale);
    return result(cudaGetLastError(),e);
}
namespace {
__device__ float fp8_block_scale_float(const void *src,uint64_t at,uint32_t dtype) {
    // Fp8BlockLinear.column_scales calls scale_inv.float() before repeating
    // the 128x128 checkpoint block over rows and 64-input groups.
    switch(dtype) {
    case LIE_WEIGHT_BOOL:return ((const uint8_t*)src)[at]?1.0f:0.0f;
    case LIE_WEIGHT_U8:return (float)((const uint8_t*)src)[at];
    case LIE_WEIGHT_I8:return (float)((const int8_t*)src)[at];
    case LIE_WEIGHT_U16:return (float)((const uint16_t*)src)[at];
    case LIE_WEIGHT_I16:return (float)((const int16_t*)src)[at];
    case LIE_WEIGHT_F16:return __half2float(((const __half*)src)[at]);
    case LIE_WEIGHT_BF16:return __bfloat162float(((const __nv_bfloat16*)src)[at]);
    case LIE_WEIGHT_U32:return (float)((const uint32_t*)src)[at];
    case LIE_WEIGHT_I32:return (float)((const int32_t*)src)[at];
    case LIE_WEIGHT_F32:return ((const float*)src)[at];
    case LIE_WEIGHT_U64:return (float)((const uint64_t*)src)[at];
    case LIE_WEIGHT_I64:return (float)((const int64_t*)src)[at];
    case LIE_WEIGHT_F64:return (float)((const double*)src)[at];
    case LIE_WEIGHT_F8_E4M3:return __half2float(__half(__nv_cvt_fp8_to_halfraw(
        ((const uint8_t*)src)[at],__NV_E4M3)));
    default:return 0.0f; // The C17 plan rejects every other dtype.
    }
}
__global__ void fp8_block_expand(const void *src,float *dst,uint32_t rows,uint32_t k,uint32_t dtype) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;
    uint64_t count=(uint64_t)rows*(k/64);if(i>=count)return;
    uint32_t group=i%(k/64),row=i/(k/64);
    uint64_t at=(uint64_t)(row/128)*(k/128)+group/2;
    dst[i]=fp8_block_scale_float(src,at,dtype);
}
__global__ void fp8_block_scale_tile(const float *src,float *out,uint32_t n,uint32_t k,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    uint32_t row=i%64;uint64_t t=i/64;
    uint32_t kg=t%(k/64);uint64_t nb=t/(k/64);
    uint64_t source_row=nb*64+row;
    out[i]=source_row<n?src[source_row*(k/64)+kg]:1.0f;
}
}
extern "C" lie_status lie_cuda_fp8_block_expand_enqueue(const lie_cuda_fp8_block_expand_args *a,lie_error *e) {
    lie_cuda_fp8_block_expand_sizes z;
    lie_status s=lie_cuda_fp8_block_expand_validate(a,&z,e);if(s!=LIE_OK)return s;
    uint64_t count=z.row_scales/4;
    fp8_block_expand<<<(count+255)/256,256,0,(cudaStream_t)a->stream>>>(
        a->scale_inv.data,(float*)a->row_scales.data,a->rows,a->columns,a->dtype);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_fp8_block_face_enqueue(const lie_cuda_fp8_block_face_args *a,lie_error *e) {
    lie_cuda_fp8_block_face_sizes z;
    lie_status s=lie_cuda_fp8_block_face_validate(a,&z,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=(cudaStream_t)a->stream;
    mxfp8_fragment<<<(z.out_weight+255)/256,256,0,stream>>>(
        (const uint8_t*)a->weight.data,(uint8_t*)a->out_weight.data,a->rows,a->columns,z.out_weight);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    uint64_t count=z.out_scale/4;
    fp8_block_scale_tile<<<(count+255)/256,256,0,stream>>>(
        (const float*)a->row_scales.data,(float*)a->out_scale.data,a->rows,a->columns,count);
    return result(cudaGetLastError(),e);
}
namespace {
__global__ void weight_norm_cast(const __nv_bfloat16 *input,float *output,uint32_t count) {
    uint32_t i=blockIdx.x*256+threadIdx.x;if(i>=count)return;
    output[i]=__bfloat162float(input[i]);
}
__global__ void weight_norm_add(const float *input,float *output,uint32_t count) {
    uint32_t i=blockIdx.x*256+threadIdx.x;if(i<count)output[i]=__fadd_rn(1.0f,input[i]);
}
}
extern "C" lie_status lie_cuda_weight_norm_cast_enqueue(const lie_cuda_weight_norm_args *a,lie_error *e) {
    lie_status s=lie_cuda_weight_norm_cast_validate(a,e);if(s!=LIE_OK)return s;
    weight_norm_cast<<<(a->count+255)/256,256,0,(cudaStream_t)a->stream>>>(
        (const __nv_bfloat16*)a->input.data,(float*)(a->add_one?a->intermediate.data:a->output.data),a->count);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_weight_norm_add_enqueue(const lie_cuda_weight_norm_args *a,lie_error *e) {
    lie_status s=lie_cuda_weight_norm_add_validate(a,e);if(s!=LIE_OK || !a->add_one)return s;
    weight_norm_add<<<(a->count+255)/256,256,0,(cudaStream_t)a->stream>>>(
        (const float*)a->intermediate.data,(float*)a->output.data,a->count);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_weight_norm_enqueue(const lie_cuda_weight_norm_args *a,lie_error *e) {
    lie_status s=lie_cuda_weight_norm_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_norm_cast_enqueue(a,e);
    return s==LIE_OK?lie_cuda_weight_norm_add_enqueue(a,e):s;
}
namespace {
__global__ void dequantize_product(const uint32_t *words,const __nv_bfloat16 *scales,float *product,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    uint32_t q=(words[i/8]>>(4*(i%8)))&15u;
    product[i]=__fmul_rn((float)q,__bfloat162float(scales[i/32]));
}
__global__ void dequantize_sum(const float *product,const __nv_bfloat16 *biases,float *sum,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i>=count)return;
    sum[i]=__fadd_rn(product[i],__bfloat162float(biases[i/32]));
}
__global__ void dequantize_bf16(const float *sum,__nv_bfloat16 *output,uint64_t count) {
    uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;if(i<count)output[i]=__float2bfloat16_rn(sum[i]);
}
}
extern "C" lie_status lie_cuda_weight_dequantize_enqueue(const lie_cuda_weight_dequantize_args *a,lie_error *e) {
    lie_status s=lie_cuda_weight_dequantize_validate(a,e);if(s!=LIE_OK)return s;
    uint64_t count=(uint64_t)a->rows*a->columns;unsigned blocks=(unsigned)((count+255)/256);cudaStream_t stream=(cudaStream_t)a->stream;
    dequantize_product<<<blocks,256,0,stream>>>((const uint32_t*)a->words.data,
        (const __nv_bfloat16*)a->scales.data,(float*)a->product.data,count);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    dequantize_sum<<<blocks,256,0,stream>>>((const float*)a->product.data,
        (const __nv_bfloat16*)a->biases.data,(float*)a->sum.data,count);
    s=result(cudaGetLastError(),e);if(s!=LIE_OK)return s;
    dequantize_bf16<<<blocks,256,0,stream>>>((const float*)a->sum.data,(__nv_bfloat16*)a->output.data,count);
    return result(cudaGetLastError(),e);
}
