/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include <limits.h>
static bool multiply(size_t a,size_t b,size_t *out) {
 if(b&&a>SIZE_MAX/b)return false;
 *out=a*b;return true;
}
bool lie_qwen_hc_plan_make(lie_qwen_hc_operation op,const lie_qwen_hc_shape *s,lie_qwen_hc_plan *out) {
 if(!s||!out||!s->rows||!s->hidden||!s->streams||s->rows>INT_MAX||s->hidden>INT_MAX||s->streams>INT_MAX)return false;
 size_t elements,bytes,partials;
 if(!multiply(s->rows,s->hidden,&elements)||!multiply(elements,s->streams,&elements)||
    !multiply(elements,4,&bytes)||!multiply(s->rows,s->streams,&partials)||
    !multiply(partials,s->inject_parts,&partials)||!multiply(partials,4,&bytes))return false;
 lie_qwen_hc_plan p={.route=op,.grid_x=s->rows,.grid_y=1,.threads=256,.elements=elements};
 const uint32_t scalar_parts=(uint32_t)(((uint64_t)s->hidden+255)/256);
 const uint32_t vec_parts=(uint32_t)((((uint64_t)s->hidden+3)/4+255)/256);
 p.inject_parts=scalar_parts;
 switch(op){
 case LIE_QWEN_HC_MIX_SCALAR:
 case LIE_QWEN_HC_MIX_VEC4:
  if(s->streams>8)return false;
  if(op==LIE_QWEN_HC_MIX_VEC4&&s->streams==4&&s->hidden%4==0){p.grid_y=vec_parts;p.inject_parts=vec_parts;}
  else{p.route=LIE_QWEN_HC_MIX_SCALAR;p.grid_y=scalar_parts;}
  break;
 case LIE_QWEN_HC_MIX_F16:
  if(s->streams!=4||s->hidden%4)return false;
  p.inject_parts=vec_parts;
  if(s->hidden%32==0){p.grid_x=vec_parts;p.grid_y=s->rows;}
  else{p.route=LIE_QWEN_HC_MIX_F16_FALLBACK;p.grid_y=vec_parts;}
  break;
 case LIE_QWEN_HC_COMBINE_F32:
 case LIE_QWEN_HC_COMBINE_F16:
  if(s->streams==4&&s->hidden%128==0&&s->hidden<=2560&&
      (op==LIE_QWEN_HC_COMBINE_F16||(!s->decode&&s->rows>=16)))
    p.route=op==LIE_QWEN_HC_COMBINE_F32?LIE_QWEN_HC_COMBINE_F32_VEC4:LIE_QWEN_HC_COMBINE_F16_VEC4;
  else p.grid_y=s->streams;
  break;
 case LIE_QWEN_HC_COMBINE_F32_HALF:
  if(s->rows<16||s->hidden!=2560||s->streams!=4||!s->inject_parts)return false;
  break;
 case LIE_QWEN_HC_MOE_F32:
 case LIE_QWEN_HC_MOE_F32_HALF:
 case LIE_QWEN_HC_DEFERRED_F32:
 case LIE_QWEN_HC_DEFERRED_HALF:
  if(s->rows<16||s->hidden!=2560||s->streams!=4||!s->used||s->used>32||!s->gate_stride||!s->inject_parts)return false;
  if((uint64_t)s->rows*s->used>UINT32_MAX)return false;
  if(!multiply(s->rows,s->used,&bytes)||!multiply(bytes,s->hidden,&bytes)||!multiply(bytes,4,&bytes))return false;
  break;
 case LIE_QWEN_HC_MOE_F16:
  if(s->streams!=4||s->hidden%128||s->hidden>3072)return false;
  /* Zero used/stride/parts are supported by the original F16 kernel. Its
   * weight index is uint32_t, even though expert addressing is size_t. */
  if((uint64_t)s->rows*s->used>UINT32_MAX)return false;
  if(!multiply(s->rows,s->used,&bytes)||!multiply(bytes,s->hidden,&bytes)||!multiply(bytes,2,&bytes))return false;
  break;
 case LIE_QWEN_HC_RECONSTRUCT:
  if(s->hidden!=2560||s->streams!=4||elements/4>SIZE_MAX-255||(elements/4+255)/256>UINT32_MAX)return false;
  p.grid_x=(uint32_t)((elements/4+255)/256);
  break;
 case LIE_QWEN_HC_MIX_DEFERRED:
  if(s->rows<96||s->hidden!=2560||s->streams!=4||s->rank!=320)return false;
  p.grid_x=(uint32_t)(((uint64_t)s->rows+127)/128);p.grid_y=4*s->hidden/256;p.threads=512;
  p.inject_grid_x=s->rows;p.inject_grid_y=vec_parts;p.inject_threads=256;p.inject_parts=vec_parts;
  break;
 default:return false;
 }
 *out=p;return true;
}
