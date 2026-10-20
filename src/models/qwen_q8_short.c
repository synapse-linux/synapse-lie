/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_short.h"
bool lie_qwen_q8_short_plan_make(size_t rows,size_t m,size_t k,
    uint32_t waves,lie_qwen_q8_short_plan *out) {
 lie_qwen_vector_plan base;
 if(!out||(rows!=2&&rows!=3)||(waves!=2&&waves!=4&&waves!=8)||
    !lie_qwen_vector_plan_make(rows,m,k,false,&base)||
    base.route!=LIE_QWEN_VECTOR_SINGLE)return false;
 const lie_qwen_q8_short_plan plan={
  (uint32_t)rows,(uint32_t)m,(uint32_t)k,base.input_stride,waves,
  (uint32_t)((m+waves-1)/waves),32*waves};
 *out=plan;return true;
}
