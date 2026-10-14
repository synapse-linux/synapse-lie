/* SPDX-License-Identifier: MIT */
/* Original dispatch metadata only, synthetic DEVICE addresses. Never reads
 * payload, compiles CUDA or proves grammar/model/runtime/device parity. */
#include "lie/cuda_grammar_ops.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_span address(uintptr_t at,uint64_t n) {return (lie_cuda_span){(void *)at,n};}
static void require(lie_status r,lie_error *e) {if(r!=LIE_OK)fprintf(stderr,"%d %s\n",r,e->message);assert(r==LIE_OK);}
int main(void) {
    lie_error e={0};lie_cuda_grammar_point_sizes z={0};
    lie_cuda_grammar_point_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=LIE_GPOINT_SHIFT_U8,.rows=14,.columns=8,.stream=(void *)1,
        .inputs={{(void *)0x20000,14},{(void *)0x30000,8}},.output={(void *)0x40000,112},.guard={(void *)0x50000,4}};
    require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);
    assert(z.kind==LIE_GPOINT_LEGACY && z.block_threads==128 && z.thread_work==4 && z.dimensions==2 && z.elements==112);
    assert(z.strides[0][0]==1 && z.strides[0][1]==8 && z.strides[1][0]==0 && z.strides[1][1]==1 && z.strides[2][0]==1 && !z.strides[2][1]);
    a.op=LIE_GPOINT_CAST_BOOL;a.rows=3;a.columns=17;a.input_row_stride=32;a.inputs[0]=address(0x20000,81);a.inputs[1]=(lie_cuda_span){0};a.output=address(0x40000,51);
    require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_CAST_LEGACY && z.thread_work==4 && z.bytes[1]==81);
    a.rows=1;require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_UNROLLED && z.dimensions==1 && z.bytes[1]==17);
    a.op=LIE_GPOINT_COPY_BOOL;a.rows=3;a.input_row_stride=0;a.output_row_stride=32;a.inputs[0]=address(0x20000,51);a.output=address(0x40000,81);
    require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_LEGACY && z.thread_work==4 && z.bytes[0]==81);
    a.rows=1;require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_MEMCPY && !z.grid_x && z.elements==17);
    a.op=LIE_GPOINT_MASK_BF16;a.rows=2;a.columns=64;a.output_row_stride=0;a.output=address(0x40000,256);a.inputs[0]=a.output;a.inputs[1]=address(0x20000,128);
    require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_VECTOR && z.vector_size==4 && z.arity==2);
    a.output.data=(void *)0x40002;a.inputs[0]=a.output;require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_UNROLLED && z.thread_work==4);
    lie_cuda_grammar_point_sizes unchanged=z;a.inputs[0].data=(void *)0x40004;
    assert(lie_cuda_grammar_point_validate(&a,&z,&e)==LIE_INVALID && !memcmp(&z,&unchanged,sizeof(z)));
    a.op=LIE_GPOINT_ARANGE_U8;a.rows=1;a.columns=8;a.inputs[0]=a.inputs[1]=(lie_cuda_span){0};a.output=address(0x40000,8);
    require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_RANGE && z.block_threads==64 && z.thread_work==1 && z.grid_x==1);
    a.columns=9;assert(lie_cuda_grammar_point_validate(&a,&z,&e)==LIE_INVALID);
    a.op=LIE_GPOINT_FILL_BOOL;a.columns=2049;a.output=address(0x40000,2049);
    require(lie_cuda_grammar_point_validate(&a,&z,&e),&e);assert(z.kind==LIE_GPOINT_VECTOR && z.thread_work==16 && z.grid_x==2);
    lie_cuda_grammar_index_args index={1,sizeof(index),0,5,1,8,65535,(void *)1,address(0x20000,80),address(0x30000,8),address(0x40000,16),address(0x50000,4)};
    lie_cuda_grammar_index_sizes ix={0};require(lie_cuda_grammar_index_validate(&index,&ix,&e),&e);
    assert(!ix.vectorized && ix.block_threads==128 && ix.thread_work==4 && ix.iterator.dimensions==1 && ix.iterator.shape[0]==8);
    index.rows=2;index.indices.bytes=16;index.output.bytes=32;require(lie_cuda_grammar_index_validate(&index,&ix,&e),&e);
    assert(ix.vectorized && ix.block_threads==32 && ix.grid_x==2 && ix.grid_y==1 && ix.iterator.dimensions==2);
    index.input.data=(void *)0x20002;require(lie_cuda_grammar_index_validate(&index,&ix,&e),&e);assert(!ix.vectorized && ix.thread_work==4);
    index.put=1;index.input=address(0x20000,32);index.output=address(0x40000,80);require(lie_cuda_grammar_index_validate(&index,&ix,&e),&e);
    assert(!ix.vectorized && ix.block_threads==128 && !ix.iterator.strides[0][1] && ix.iterator.strides[1][1]==16 && ix.iterator.strides[2][1]==8);
    lie_cuda_grammar_index_sizes kept=ix;index.indices=index.input;
    assert(lie_cuda_grammar_index_validate(&index,&ix,&e)==LIE_INVALID && !memcmp(&kept,&ix,sizeof(ix)));
    index.rows=UINT32_MAX;assert(lie_cuda_grammar_index_plan(&index,&ix,&e)==LIE_INVALID);
}
