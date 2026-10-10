/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original HOST classification in TensorFold qwen4_exp/cuda/reader.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Frozen LICENSE/NOTICE retained.
 * Inputs are retired GPU mean scalars, not CPU model/weight reductions. */
#include "lie/qwen_hc_weights.h"
#include <math.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
lie_status lie_qwen_norm_classify_means(const double *means,uint32_t count,uint64_t payload,
    lie_qwen_norm_convention *out,lie_error *e) {
    if(!out || count>LIE_QWEN_MLX_LAYERS || (count && !means) || (!count && payload))
        return fail(e,"Invalid original completed Qwen norm means");
    lie_qwen_norm_convention result={.mode=LIE_QWEN_NORM_SCALE,.layers=count,.payload_bytes=payload};
    if(!count) {*out=result;return LIE_OK;}
    double sorted[LIE_QWEN_MLX_LAYERS];uint32_t above=0,nan=0;
    for(uint32_t i=0;i<count;++i) {
        double x=means[i];above+=x>0.5;nan|=isnan(x)!=0;uint32_t j=i;
        while(j && sorted[j-1]>x) {sorted[j]=sorted[j-1];--j;}
        sorted[j]=x;
    }
    /* NumPy median propagates any NaN. The sorted HOST values otherwise
     * implement the original even/odd double median, without F32 bounds. */
    double middle=nan?NAN:count%2?sorted[count/2]:(sorted[count/2-1]+sorted[count/2])/2.0;
    double fraction=(double)above/count;
    unsigned one=fraction>=0.9 && middle>=0.75 && middle<=1.5;
    unsigned zero=fraction<=0.1 && middle>=-0.5 && middle<=0.25;
    if(!one && !zero)return fail(e,"Cannot determine original Qwen normalization convention");
    result.mode=one?LIE_QWEN_NORM_SCALE:LIE_QWEN_NORM_DELTA;
    result.minimum_mean=sorted[0];result.maximum_mean=sorted[count-1];
    result.median=result.median_lower=result.median_upper=middle;
    *out=result;return LIE_OK;
}
