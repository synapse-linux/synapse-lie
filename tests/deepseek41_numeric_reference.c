/* SPDX-License-Identifier: MIT */
/* Scalar C17 oracle for the pinned DS4 V4.1 activation contract. The arithmetic
 * is independently implemented from the MIT-licensed reference
 * ds4_deepseek41_cuda.cuh at matrixfede/ds4@31a4f814. It performs no model
 * forward, allocation, device call or weight access. */
#include "deepseek41_numeric_reference.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static lie_status invalid(lie_error *error,const char *message){
    if(error)snprintf(error->message,sizeof(error->message),"%s",message);
    return LIE_INVALID;
}

static float bf16_round(float value){
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    if((bits&UINT32_C(0x7f800000))!=UINT32_C(0x7f800000))
        bits+=UINT32_C(0x7fff)+((bits>>16u)&1u);
    bits&=UINT32_C(0xffff0000);
    memcpy(&value,&bits,sizeof(value));
    return value;
}

static float mul_rn(float a,float b){volatile float result=a*b;return result;}
static float div_rn(float a,float b){volatile float result=a/b;return result;}

static float pow2_ceil_positive(float value){
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    bits=(bits&UINT32_C(0x7f800000))+((bits&UINT32_C(0x007fffff))?UINT32_C(0x00800000):0u);
    memcpy(&value,&bits,sizeof(value));
    return value;
}

static float e4m3fn_value(int code){
    const int exponent=(code>>3)&15,mantissa=code&7;
    if(!exponent)return (float)mantissa*0.001953125f;
    return (1.0f+(float)mantissa*0.125f)*exp2f((float)exponent-7.0f);
}

static float e4m3fn_dequant(float value){
    const float sign=value<0.0f?-1.0f:1.0f;
    const float magnitude=fminf(fabsf(value),448.0f);
    int low=0,high=126;
    while(low<high){
        const int middle=(low+high+1)>>1;
        if(e4m3fn_value(middle)<=magnitude)low=middle;
        else high=middle-1;
    }
    int best=low;
    if(best<126){
        const float lower=fabsf(magnitude-e4m3fn_value(best));
        const float upper=fabsf(magnitude-e4m3fn_value(best+1));
        if(upper<lower||(upper==lower&&((best+1)&1)==0&&(best&1)!=0))++best;
    }
    return sign*e4m3fn_value(best);
}

static float e2m1fn_value(int code){
    switch(code&7){
    case 0:return 0.0f;
    case 1:return 0.5f;
    case 2:return 1.0f;
    case 3:return 1.5f;
    case 4:return 2.0f;
    case 5:return 3.0f;
    case 6:return 4.0f;
    default:return 6.0f;
    }
}

static float e2m1fn_dequant(float value){
    const float sign=value<0.0f?-1.0f:1.0f;
    const float magnitude=fminf(fabsf(value),6.0f);
    int best=0;
    float best_distance=fabsf(magnitude-e2m1fn_value(0));
    for(int code=1;code<8;++code){
        const float distance=fabsf(magnitude-e2m1fn_value(code));
        if(distance<best_distance||(distance==best_distance&&(code&1)==0&&(best&1)!=0)){
            best=code;best_distance=distance;
        }
    }
    return sign*e2m1fn_value(best);
}

lie_status lie_deepseek41_activation_reference(float *values,size_t value_count,
        uint32_t width,uint32_t rows,lie_deepseek41_activation_format format,
        lie_error *error){
    if(error)error->message[0]=0;
    if(!values||!width||!rows)return invalid(error,"Invalid DeepSeek V4.1 activation reference arguments");
    uint32_t block=1;
    switch(format){
    case LIE_DEEPSEEK41_BF16:break;
    case LIE_DEEPSEEK41_FP8_E8M0:
    case LIE_DEEPSEEK41_FP4_E8M0:block=32;break;
    case LIE_DEEPSEEK41_FP4_E4M3:block=16;break;
    default:return invalid(error,"Unsupported DeepSeek V4.1 activation format");
    }
    if(format!=LIE_DEEPSEEK41_BF16&&width%block)
        return invalid(error,"DeepSeek V4.1 activation width is not block aligned");
    const uint64_t count=(uint64_t)width*rows;
    if(count>SIZE_MAX/sizeof(*values)||count>value_count)
        return invalid(error,"DeepSeek V4.1 activation buffer is too small");
    for(uint64_t i=0;i<count;++i)if(!isfinite(values[i]))
        return invalid(error,"DeepSeek V4.1 activation input is non-finite");
    if(format==LIE_DEEPSEEK41_BF16){
        for(uint64_t i=0;i<count;++i)values[i]=bf16_round(values[i]);
        return LIE_OK;
    }
    for(uint32_t row=0;row<rows;++row){
        for(uint32_t first=0;first<width;first+=block){
            const uint64_t base=(uint64_t)row*width+first;
            float peak=0.0f;
            for(uint32_t lane=0;lane<block;++lane)
                peak=fmaxf(peak,fabsf(bf16_round(values[base+lane])));
            float scale;
            if(format==LIE_DEEPSEEK41_FP8_E8M0){
                scale=pow2_ceil_positive(mul_rn(fmaxf(peak,1.0e-4f),1.0f/448.0f));
            }else if(format==LIE_DEEPSEEK41_FP4_E4M3){
                scale=e4m3fn_dequant(div_rn(fmaxf(peak,0.01171875f),6.0f));
            }else{
                scale=pow2_ceil_positive(mul_rn(fmaxf(peak,0x1.8p-124f),1.0f/6.0f));
            }
            for(uint32_t lane=0;lane<block;++lane){
                const float value=bf16_round(values[base+lane]);
                const float magnitude=div_rn(fabsf(value),scale);
                const float quantized=format==LIE_DEEPSEEK41_FP8_E8M0?
                    e4m3fn_dequant(magnitude):e2m1fn_dequant(magnitude);
                values[base+lane]=bf16_round(mul_rn(copysignf(quantized,value),scale));
            }
        }
    }
    return LIE_OK;
}
