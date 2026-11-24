/* SPDX-License-Identifier: MIT */
/* Test-only scalar reference for ds4_gpu_dsv41_pool2 in the MIT-licensed
 * ds4_deepseek41_cuda.cuh at matrixfede/ds4@31a4f814. */
#include "deepseek41_pool2_reference.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static lie_status refuse(lie_error *error,lie_status status,const char *message){
    if(error)snprintf(error->message,sizeof(error->message),"%s",message);
    return status;
}

static float mul_rn(float a,float b){volatile float result=a*b;return result;}
static float add_rn(float a,float b){volatile float result=a+b;return result;}
static float div_rn(float a,float b){volatile float result=a/b;return result;}

static float bf16_rne(float value){
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    if((bits&UINT32_C(0x7f800000))!=UINT32_C(0x7f800000))
        bits+=UINT32_C(0x7fff)+((bits>>16u)&1u);
    bits&=UINT32_C(0xffff0000);
    memcpy(&value,&bits,sizeof(value));
    return value;
}

static int spans_overlap(const void *a,size_t a_bytes,const void *b,size_t b_bytes){
    if(!a_bytes||!b_bytes)return 0;
    const uintptr_t a_begin=(uintptr_t)a,b_begin=(uintptr_t)b;
    if(a_bytes>UINTPTR_MAX-a_begin||b_bytes>UINTPTR_MAX-b_begin)return 1;
    const uintptr_t a_end=a_begin+a_bytes,b_end=b_begin+b_bytes;
    return a_begin<b_end&&b_begin<a_end;
}

static int finite_span(const float *values,uint64_t count){
    for(uint64_t i=0;i<count;++i)if(!isfinite(values[i]))return 0;
    return 1;
}

static int float_span_bytes(uint64_t count,size_t *bytes){
    if(count>(uint64_t)(SIZE_MAX/sizeof(float)))return 0;
    *bytes=(size_t)count*sizeof(float);
    return 1;
}

lie_status lie_deepseek41_pool2_reference(const float *kv,size_t kv_count,
        const float *scores,size_t score_count,const float *previous_kv,
        const float *previous_scores,size_t previous_count,uint32_t width,
        uint32_t rows,uint32_t start,float *output,size_t output_capacity,
        float *next_previous_kv,float *next_previous_scores,
        size_t next_previous_capacity,uint32_t *pair_count,lie_error *error){
    if(error)error->message[0]=0;
    if(!kv||!scores||!previous_kv||!previous_scores||!width||!rows||
       !next_previous_kv||!next_previous_scores||!pair_count||
       rows>UINT32_MAX-start)
        return refuse(error,LIE_INVALID,"Invalid DeepSeek V4.1 pair-pooling arguments");
    const uint64_t input_count=(uint64_t)width*rows;
    const uint64_t pairs=((uint64_t)rows+(start&1u))/2u;
    const uint64_t output_count=(uint64_t)width*pairs;
    size_t output_bytes=0,carry_bytes=0;
    if(!float_span_bytes(output_count,&output_bytes)||!float_span_bytes(width,&carry_bytes)||
       input_count>kv_count||input_count>score_count||width>previous_count||
       width>next_previous_capacity||output_count>output_capacity||(output_count&&!output))
        return refuse(error,LIE_INVALID,"DeepSeek V4.1 pair-pooling extent or capacity is invalid");
    if(spans_overlap(output,output_bytes,next_previous_kv,carry_bytes)||
       spans_overlap(output,output_bytes,next_previous_scores,carry_bytes)||
       spans_overlap(next_previous_kv,carry_bytes,next_previous_scores,carry_bytes)||
       spans_overlap(pair_count,sizeof(*pair_count),output,output_bytes)||
       spans_overlap(pair_count,sizeof(*pair_count),next_previous_kv,carry_bytes)||
       spans_overlap(pair_count,sizeof(*pair_count),next_previous_scores,carry_bytes))
        return refuse(error,LIE_INVALID,"DeepSeek V4.1 pair-pooling output spans overlap");
    if(!finite_span(kv,input_count)||!finite_span(scores,input_count)||
       !finite_span(previous_kv,width)||!finite_span(previous_scores,width))
        return refuse(error,LIE_INVALID,"DeepSeek V4.1 pair-pooling input is non-finite");

    float *temporary_output=malloc(output_bytes?output_bytes:sizeof(float));
    float *temporary_previous_kv=malloc(carry_bytes);
    float *temporary_previous_scores=malloc(carry_bytes);
    if(!temporary_output||!temporary_previous_kv||!temporary_previous_scores){
        free(temporary_output);free(temporary_previous_kv);free(temporary_previous_scores);
        return refuse(error,LIE_RESOURCE_LIMIT,"Cannot allocate bounded pair-pooling oracle buffers");
    }
    memcpy(temporary_previous_kv,previous_kv,carry_bytes);
    memcpy(temporary_previous_scores,previous_scores,carry_bytes);

    for(uint64_t pair=0;pair<pairs;++pair){
        const int64_t row=(int64_t)(pair*2u)-(int64_t)(start&1u);
        const uint64_t second=(uint64_t)(row+1)*(uint64_t)width;
        for(uint32_t column=0;column<width;++column){
            const uint64_t index=pair*(uint64_t)width+column;
            const float a_value=row<0?previous_kv[column]:kv[(uint64_t)row*width+column];
            const float a_score=row<0?previous_scores[column]:scores[(uint64_t)row*width+column];
            const float b_value=kv[second+column],b_score=scores[second+column];
            const float peak=fmaxf(a_score,b_score);
            const float a_weight=expf(a_score-peak),b_weight=expf(b_score-peak);
            const float numerator=add_rn(mul_rn(a_value,a_weight),mul_rn(b_value,b_weight));
            const float denominator=add_rn(a_weight,b_weight);
            const float pooled=bf16_rne(div_rn(numerator,denominator));
            if(!isfinite(pooled)){
                free(temporary_output);free(temporary_previous_kv);free(temporary_previous_scores);
                return refuse(error,LIE_INVALID,"DeepSeek V4.1 pair-pooling result is non-finite");
            }
            temporary_output[index]=pooled;
        }
    }

    const uint32_t last_even=(start+rows-1u)&~1u;
    uint32_t result_pairs=(uint32_t)pairs;
    if(last_even>=start){
        const uint64_t row=(uint64_t)(last_even-start),offset=row*width;
        if(offset>input_count||width>input_count-offset){
            free(temporary_output);free(temporary_previous_kv);free(temporary_previous_scores);
            return refuse(error,LIE_INVALID,"DeepSeek V4.1 pair-pooling carry exceeds input rows");
        }
        memcpy(temporary_previous_kv,kv+offset,carry_bytes);
        memcpy(temporary_previous_scores,scores+offset,carry_bytes);
    }

    if(output_bytes)memcpy(output,temporary_output,output_bytes);
    memcpy(next_previous_kv,temporary_previous_kv,carry_bytes);
    memcpy(next_previous_scores,temporary_previous_scores,carry_bytes);
    *pair_count=result_pairs;
    free(temporary_output);free(temporary_previous_kv);free(temporary_previous_scores);
    return LIE_OK;
}
