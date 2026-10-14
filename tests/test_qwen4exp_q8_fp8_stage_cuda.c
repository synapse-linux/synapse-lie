/* SPDX-License-Identifier: MIT */
/* Independent original-Q8 to TensorFold W8 fragment-order oracle. */
#include "lie/cuda_modelopt_prefill8w.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N=130, NPAD=256, K=128, GROUPS=K/64 };

static int cuda_ok(cudaError_t code,const char *where) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(code));return 0;
}
static float bf16_float(uint16_t bits) {
    uint32_t word=(uint32_t)bits<<16u;float value;
    memcpy(&value,&word,sizeof(value));return value;
}
static uint16_t bf16_round(float value) {
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    return (uint16_t)((bits+0x7fffu+((bits>>16u)&1u))>>16u);
}
static float fp8_float(unsigned code) {
    const unsigned exponent=(code>>3u)&15u,mantissa=code&7u;
    const float value=exponent?ldexpf(1.f+(float)mantissa/8.f,(int)exponent-7):
        ldexpf((float)mantissa,-9);
    return code&128u?-value:value;
}
static uint8_t fp8_nearest(float value) {
    const unsigned sign=signbit(value)?128u:0u;
    const float magnitude=fminf(fabsf(value),448.f);
    unsigned best=0u;float distance=INFINITY;
    for(unsigned code=0u;code<127u;++code) {
        const float delta=fabsf(fp8_float(code)-magnitude);
        if(delta<distance || (delta==distance && !(code&1u) && (best&1u))) {
            best=code;distance=delta;
        }
    }
    return (uint8_t)(sign|best);
}
static float source_value(const uint8_t *source,unsigned col,unsigned k) {
    const uint8_t *block=source+((size_t)col*(K/32u)+k/32u)*34u;
    const uint16_t scale_bits=(uint16_t)block[0]|(uint16_t)block[1]<<8u;
    const unsigned exponent=(scale_bits>>10u)&31u,mantissa=scale_bits&1023u;
    const float scale=exponent?ldexpf(1.f+(float)mantissa/1024.f,(int)exponent-15):
        ldexpf((float)mantissa,-24);
    return scale*(float)(int8_t)block[2u+(k&31u)];
}

static int quantize_rows_case(cudaStream_t stream) {
    enum { M=17, STRIDE=K+3 };
    const size_t input_bytes=(size_t)M*STRIDE*2u,x8_bytes=(size_t)M*K;
    uint16_t *input=malloc(input_bytes);uint8_t *x8=malloc(x8_bytes);
    float *scales=malloc(M*sizeof(*scales));
    void *d_input=NULL,*d_x8=NULL,*d_scales=NULL;
    int ok=0;unsigned checked=0u;
    if(!input||!x8||!scales)goto done;
    for(unsigned row=0;row<M;++row)for(unsigned col=0;col<STRIDE;++col) {
        float value=col>=K||row==0u?0.f:
            (float)((int)((row*11u+col*7u)%129u)-64)/16.f;
        uint32_t word;memcpy(&word,&value,sizeof(word));
        input[(size_t)row*STRIDE+col]=col>=K?0x7f80u:(uint16_t)(word>>16u);
    }
    if(!cuda_ok(cudaMalloc(&d_input,input_bytes),"activation allocation")||
       !cuda_ok(cudaMalloc(&d_x8,x8_bytes),"quantized activation allocation")||
       !cuda_ok(cudaMalloc(&d_scales,M*sizeof(*scales)),"row-scale allocation")||
       !cuda_ok(cudaMemcpyAsync(d_input,input,input_bytes,cudaMemcpyHostToDevice,stream),
                "activation upload"))goto done;
    lie_cuda_modelopt_quantize8_args args={.abi_version=1u,.struct_bytes=sizeof(args),
        .m=M,.k=K,.input_stride=STRIDE,.stream=stream,
        .input={d_input,input_bytes},.x8={d_x8,x8_bytes},
        .row_scale={d_scales,M*sizeof(*scales)}};
    lie_error error={0};
    if(lie_cuda_modelopt_quantize8_enqueue(&args,&error)!=LIE_OK) {
        fprintf(stderr,"FP8 activation quantization failed: %s\n",error.message);
        goto done;
    }
    if(!cuda_ok(cudaMemcpyAsync(x8,d_x8,x8_bytes,cudaMemcpyDeviceToHost,stream),
                "quantized activation download")||
       !cuda_ok(cudaMemcpyAsync(scales,d_scales,M*sizeof(*scales),
                cudaMemcpyDeviceToHost,stream),"row-scale download")||
       !cuda_ok(cudaStreamSynchronize(stream),"activation quantization complete"))goto done;
    for(unsigned row=0;row<M;++row) {
        float top=0.f;
        for(unsigned col=0;col<K;++col)
            top=fmaxf(top,fabsf(bf16_float(input[(size_t)row*STRIDE+col])));
        const float expected_scale=top>0.f?top/448.f:1.f;
        if(!isfinite(scales[row])||fabsf(scales[row]-expected_scale)>1e-6f) {
            fprintf(stderr,"FP8 row scale mismatch row=%u got=%.9g expected=%.9g\n",
                row,(double)scales[row],(double)expected_scale);
            goto done;
        }
        for(unsigned col=0;col<K;++col) {
            const unsigned j=col&3u;
            const unsigned source=(col&~31u)+((col&31u)>>4u)*16u+
                ((col&15u)>>2u)*2u+(j&1u)+(j>>1u)*8u;
            const float value=bf16_float(input[(size_t)row*STRIDE+source]);
            const uint8_t expected=fp8_nearest(value/scales[row]);
            const uint8_t actual=x8[(size_t)row*K+col];
            if(actual!=expected) {
                fprintf(stderr,"FP8 activation fragment mismatch row=%u col=%u source=%u got=%02x expected=%02x\n",
                    row,col,source,actual,expected);
                goto done;
            }
            ++checked;
        }
    }
    printf("{\"scope\":\"bf16-activation-to-fp8-fragment\",\"checked_bytes\":%u,\"row_scales_checked\":%u,\"zero_row\":true,\"odd_stride\":true}\n",
        checked,M);
    ok=1;
done:
    if(d_input)cudaFree(d_input);
    if(d_x8)cudaFree(d_x8);
    if(d_scales)cudaFree(d_scales);
    free(input);free(x8);free(scales);
    return ok;
}

/* Exercise the complete selected W8A8 operator after Q8 staging. The CPU
 * oracle independently rounds each original Q8 coefficient and BF16 input to
 * E4M3, then applies the stored group and row scales. This checks fragment
 * consumption and both output dtypes, beyond byte-layout equivalence. */
static int operator_case(cudaStream_t stream,const uint8_t *raw,
                         void *d_encoded,void *d_scales,const uint16_t *scales) {
    enum { M=17, STRIDE=K+3 };
    const size_t input_bytes=(size_t)M*STRIDE*2u,x8_bytes=(size_t)M*K;
    const size_t output_bytes=(size_t)M*N*4u;
    uint16_t *input=malloc(input_bytes),*out_bf16=malloc(output_bytes/2u);
    float *output=malloc(output_bytes),*row_scales=malloc(M*sizeof(*row_scales));
    void *d_input=NULL,*d_x8=NULL,*d_row_scales=NULL,*d_output=NULL;
    int ok=0;float max_f32=0.f,max_bf16=0.f,max_q8_delta=0.f;
    unsigned max_bf16_ulp=0u;
    if(!input||!out_bf16||!output||!row_scales)goto done;
    for(unsigned row=0;row<M;++row)for(unsigned col=0;col<STRIDE;++col) {
        const float value=col>=K||row==0u?0.f:
            (float)((int)((row*11u+col*7u)%129u)-64)/16.f;
        uint32_t word;memcpy(&word,&value,sizeof(word));
        input[(size_t)row*STRIDE+col]=col>=K?0x7f80u:(uint16_t)(word>>16u);
    }
    if(!cuda_ok(cudaMalloc(&d_input,input_bytes),"operator input allocation")||
       !cuda_ok(cudaMalloc(&d_x8,x8_bytes),"operator x8 allocation")||
       !cuda_ok(cudaMalloc(&d_row_scales,M*sizeof(*row_scales)),"operator row scales")||
       !cuda_ok(cudaMalloc(&d_output,output_bytes),"operator output allocation")||
       !cuda_ok(cudaMemcpyAsync(d_input,input,input_bytes,cudaMemcpyHostToDevice,stream),
                "operator input upload"))goto done;
    lie_error error={0};
    const lie_cuda_modelopt_quantize8_args quant={
        .abi_version=1u,.struct_bytes=sizeof(quant),.m=M,.k=K,.input_stride=STRIDE,
        .stream=stream,.input={d_input,input_bytes},.x8={d_x8,x8_bytes},
        .row_scale={d_row_scales,M*sizeof(*row_scales)}};
    if(lie_cuda_modelopt_quantize8_enqueue(&quant,&error)!=LIE_OK) {
        fprintf(stderr,"Operator activation stage failed: %s\n",error.message);goto done;
    }
    lie_cuda_modelopt_prefill8w_args mm={
        .abi_version=1u,.struct_bytes=sizeof(mm),.m=M,.n=N,.k=K,.npad=NPAD,
        .group=64u,.tile=0u,.l64=0u,.f32=1u,.stream=stream,
        .x8={d_x8,x8_bytes},.row_scale={d_row_scales,M*sizeof(*row_scales)},
        .weight={d_encoded,(size_t)NPAD*K},
        .group_scale={d_scales,(size_t)NPAD*GROUPS*2u},
        .output={d_output,output_bytes}};
    if(lie_cuda_modelopt_prefill8w_enqueue(&mm,&error)!=LIE_OK) {
        fprintf(stderr,"W8A8 F32 operator failed: %s\n",error.message);goto done;
    }
    if(!cuda_ok(cudaMemcpyAsync(output,d_output,output_bytes,cudaMemcpyDeviceToHost,stream),
                "W8A8 F32 download")||
       !cuda_ok(cudaMemcpyAsync(row_scales,d_row_scales,M*sizeof(*row_scales),
                cudaMemcpyDeviceToHost,stream),"W8A8 row scales download")||
       !cuda_ok(cudaStreamSynchronize(stream),"W8A8 F32 complete"))goto done;
    mm.f32=0u;mm.output.bytes=output_bytes/2u;
    if(lie_cuda_modelopt_prefill8w_enqueue(&mm,&error)!=LIE_OK) {
        fprintf(stderr,"W8A8 BF16 operator failed: %s\n",error.message);goto done;
    }
    if(!cuda_ok(cudaMemcpyAsync(out_bf16,d_output,output_bytes/2u,cudaMemcpyDeviceToHost,stream),
                "W8A8 BF16 download")||
       !cuda_ok(cudaStreamSynchronize(stream),"W8A8 BF16 complete"))goto done;
    for(unsigned row=0;row<M;++row)for(unsigned col=0;col<N;++col) {
        float expected=0.f,native=0.f;
        for(unsigned group=0;group<GROUPS;++group) {
            const float group_scale=bf16_float(scales[(size_t)group*NPAD+col]);
            float dot=0.f;
            for(unsigned k=group*64u;k<(group+1u)*64u;++k) {
                const float x=bf16_float(input[(size_t)row*STRIDE+k]);
                const float w=source_value(raw,col,k);
                const float xq=fp8_float(fp8_nearest(x/row_scales[row]));
                const float wq=fp8_float(fp8_nearest(w/group_scale));
                dot=fmaf(xq,wq,dot);
                native=fmaf(x,w,native);
            }
            expected=fmaf(dot,group_scale,expected);
        }
        expected*=row_scales[row];
        const float got=output[(size_t)row*N+col];
        const float got_bf16=bf16_float(out_bf16[(size_t)row*N+col]);
        const float f32_error=fabsf(got-expected);
        const float bf16_error=fabsf(got_bf16-expected);
        const unsigned rounded=bf16_round(expected);
        const unsigned actual=out_bf16[(size_t)row*N+col];
        const unsigned bf16_ulp=actual>rounded?actual-rounded:rounded-actual;
        if(!isfinite(got)||!isfinite(got_bf16)||
           f32_error>0.005f+0.00002f*fabsf(expected)||bf16_ulp>1u) {
            fprintf(stderr,"W8A8 operator mismatch row=%u col=%u got=%.9g bf16=%.9g expected=%.9g bf16_ulp=%u\n",
                row,col,(double)got,(double)got_bf16,(double)expected,bf16_ulp);
            goto done;
        }
        max_f32=fmaxf(max_f32,f32_error);
        max_bf16=fmaxf(max_bf16,bf16_error);
        if(bf16_ulp>max_bf16_ulp)max_bf16_ulp=bf16_ulp;
        max_q8_delta=fmaxf(max_q8_delta,fabsf(expected-native));
    }
    printf("{\"scope\":\"original-q8-to-w8a8-operator\",\"cells_checked\":%u,\"output_dtypes\":[\"f32\",\"bf16\"],\"max_f32_abs_error\":%.9g,\"max_bf16_abs_error\":%.9g,\"max_bf16_ulp_error\":%u,\"max_q8_to_fp8_abs_delta\":%.9g}\n",
        M*N,(double)max_f32,(double)max_bf16,max_bf16_ulp,(double)max_q8_delta);
    ok=1;
done:
    if(d_input)cudaFree(d_input);
    if(d_x8)cudaFree(d_x8);
    if(d_row_scales)cudaFree(d_row_scales);
    if(d_output)cudaFree(d_output);
    free(input);free(out_bf16);free(output);free(row_scales);
    return ok;
}

int main(void) {
    int devices=0;
    if(!cuda_ok(cudaGetDeviceCount(&devices),"device query")||!devices)return 77;
    const size_t raw_bytes=(size_t)N*(K/32u)*34u;
    const size_t fp8_bytes=(size_t)NPAD*K;
    const size_t scale_bytes=(size_t)NPAD*GROUPS*2u;
    uint8_t *raw=malloc(raw_bytes),*encoded=malloc(fp8_bytes);
    uint16_t *scales=malloc(scale_bytes);
    void *d_raw=NULL,*d_encoded=NULL,*d_scales=NULL;
    cudaStream_t stream=NULL;
    int ok=0;unsigned checked=0u,nonzero=0u,padded=0u;
    if(!raw||!encoded||!scales)goto done;
    static const uint16_t powers[5]={0x3000u,0x3400u,0x3800u,0x3c00u,0x4000u};
    for(unsigned col=0;col<N;++col)for(unsigned group=0;group<K/32u;++group) {
        uint8_t *block=raw+((size_t)col*(K/32u)+group)*34u;
        const uint16_t scale=powers[(col+group*3u)%5u];
        block[0]=(uint8_t)scale;block[1]=(uint8_t)(scale>>8u);
        for(unsigned i=0;i<32u;++i)
            block[2u+i]=(uint8_t)(int8_t)((int)((col*13u+group*29u+i*7u)%253u)-126);
    }
    if(!cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream")||
       !cuda_ok(cudaMalloc(&d_raw,raw_bytes),"raw allocation")||
       !cuda_ok(cudaMalloc(&d_encoded,fp8_bytes),"FP8 allocation")||
       !cuda_ok(cudaMalloc(&d_scales,scale_bytes),"scale allocation")||
       !cuda_ok(cudaMemcpyAsync(d_raw,raw,raw_bytes,cudaMemcpyHostToDevice,stream),"raw upload"))
        goto done;
    lie_cuda_q8_0_stage_fp8_args args={.abi_version=1u,.struct_bytes=sizeof(args),
        .n=N,.npad=NPAD,.k=K,.stream=stream,
        .q8_0={d_raw,raw_bytes},.fp8={d_encoded,fp8_bytes},
        .group_scale={d_scales,scale_bytes}};
    lie_error error={0};
    if(lie_cuda_q8_0_stage_fp8_enqueue(&args,&error)!=LIE_OK) {
        fprintf(stderr,"Q8 FP8 stage failed: %s\n",error.message);goto done;
    }
    if(!cuda_ok(cudaMemcpyAsync(encoded,d_encoded,fp8_bytes,cudaMemcpyDeviceToHost,stream),"FP8 download")||
       !cuda_ok(cudaMemcpyAsync(scales,d_scales,scale_bytes,cudaMemcpyDeviceToHost,stream),"scale download")||
       !cuda_ok(cudaStreamSynchronize(stream),"stage complete"))goto done;
    static const unsigned offsets[8]={0,8,16,24,1,9,17,25};
    static const unsigned slots[8]={0,4,1,5,2,6,3,7};
    for(unsigned col=0;col<NPAD;++col)for(unsigned group=0;group<GROUPS;++group) {
        float top=0.f;
        if(col<N)for(unsigned k=0;k<64u;++k)
            top=fmaxf(top,fabsf(source_value(raw,col,group*64u+k)));
        const float scale=bf16_float(scales[(size_t)group*NPAD+col]);
        const float target=top>0.f?top/448.f:1.f;
        if(!isfinite(scale)||scale<target||scale>target*1.008f) {
            fprintf(stderr,"FP8 group scale mismatch col=%u group=%u got=%.9g target=%.9g\n",
                col,group,(double)scale,(double)target);
            goto done;
        }
        const unsigned tile=col/64u,within=col%64u,warp=within/8u,local=within%8u;
        for(unsigned sub=0;sub<4u;++sub) {
            const unsigned lane=local*4u+sub;
            const size_t base=((size_t)tile*GROUPS+group)*4096u+
                ((size_t)warp*32u+lane)*16u;
            for(unsigned half=0;half<2u;++half)
                for(unsigned slot=0;slot<8u;++slot) {
                    const unsigned p=slots[slot],k=group*64u+half*32u+2u*sub+offsets[p];
                    const float value=col<N?source_value(raw,col,k):0.f;
                    const uint8_t expected=fp8_nearest(value/scale);
                    const uint8_t actual=encoded[base+half*8u+slot];
                    if(actual!=expected) {
                        fprintf(stderr,"FP8 fragment mismatch col=%u k=%u got=%02x expected=%02x\n",
                            col,k,actual,expected);
                        goto done;
                    }
                    ++checked;if(col>=N)++padded;else if(actual&127u)++nonzero;
                }
        }
    }
    if(checked!=NPAD*K||padded!=(NPAD-N)*K||!nonzero)goto done;
    printf("{\"scope\":\"q8-original-to-fp8-fragment\",\"checked_bytes\":%u,\"padded_bytes\":%u,\"nonzero_bytes\":%u,\"group_scales_checked\":%u}\n",
        checked,padded,nonzero,NPAD*GROUPS);
    ok=quantize_rows_case(stream)&&
       operator_case(stream,raw,d_encoded,d_scales,scales);
done:
    if(stream)cudaStreamSynchronize(stream);
    if(d_raw)cudaFree(d_raw);
    if(d_encoded)cudaFree(d_encoded);
    if(d_scales)cudaFree(d_scales);
    if(stream)cudaStreamDestroy(stream);
    free(raw);free(encoded);free(scales);
    return ok?0:1;
}
