/* SPDX-License-Identifier: MIT */
#include "lie/qwen_blas.h"
#include <limits.h>
#include <stdio.h>
lie_status lie_qwen_blas_plan_make(uint32_t storage,uint32_t m,uint32_t n,uint32_t k,lie_matrix_plan *out,lie_error *e) {
    if(!out||!m||!n||!k||m>INT_MAX||n>INT_MAX||k>INT_MAX){
        if(e){snprintf(e->message,sizeof(e->message),"Matrix dimensions must be positive and fit signed indices");}
        return LIE_INVALID;}
    lie_matrix_plan p={.variant=LIE_QWEN_BLAS_LT,.storage=storage,.m=m,.n=n,.k=k,.cached=true};
    if(storage==0){p.variant=LIE_QWEN_BLAS_F32;p.cached=false;}
    else if(storage==1){
        if(m==320&&n>=96&&n<=2048&&k==10240){p.variant=LIE_QWEN_BLAS_HC_BK256;p.cached=false;}
        else if((k==2560&&(m==96||m==513))||
            (n>=96&&((m==320&&k==10240)||(m==10240&&k==320)))){p.variant=LIE_QWEN_BLAS_HALF;p.cached=false;}
    }else if(storage!=30){if(e){snprintf(e->message,sizeof(e->message),"Unsupported matrix storage");}
        return LIE_UNSUPPORTED;}
    *out=p;return LIE_OK;
}
