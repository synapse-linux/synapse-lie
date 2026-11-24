/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include "lie/qwen_hc_moe_next.h"
#include "lie/gguf.h"
#include "lie/qwen_token_ops.h"
#include <limits.h>
bool lie_qwen_hc_projection_route_make(const lie_qwen_hc_projection_request *r,
                                      lie_qwen_hc_projection_route *out) {
 if(!r||!out)return false;
 const bool extras=r->rows<=r->max_batch&&r->hidden<=r->max_half_cols;
 const bool common=r->streams==4&&r->hidden==2560&&r->rank==320;
 const bool f16_pair=r->down.storage_type==LIE_GGUF_F16&&
   r->down.rows==r->rank&&r->down.cols==r->hc_dim&&
   r->up.storage_type==LIE_GGUF_F16&&r->up.rows==r->hc_dim&&
   r->up.cols==r->rank&&
   (!r->inject_output||!r->has_inject||r->inject.storage_type==LIE_GGUF_F32);
 lie_qwen_hc_projection_route route={0};
 route.extras=extras;
 route.fused_projection=r->xn_half&&r->rows>=96&&extras&&common&&
   r->up.storage_type==LIE_GGUF_Q8_0&&r->up.rows==r->hc_dim&&
   r->up.cols==r->rank;
 route.fused_raw_projection=!r->xn_half&&r->rows>=96&&extras&&common&&f16_pair;
 route.fused_scalar_projection=!r->xn_half&&
   (r->rows==1||(r->rows>=2&&r->rows<=8&&r->exact_verify_pair))&&
   !r->matrix_rows&&
   common&&f16_pair;
 *out=route;
 return true;
}
bool lie_qwen_hc_pair_plan_make(const lie_qwen_hc_projection_request *r,
                               lie_qwen_hc_pair_plan *out) {
 lie_qwen_hc_projection_route route;
 if(!out||!r||!lie_qwen_hc_projection_route_make(r,&route)||
    !route.fused_scalar_projection||!r->exact_verify_pair||
    r->rows<2||r->rows>8||r->rows>r->max_batch||r->hc_dim!=10240||
    (r->inject_output&&r->has_inject&&
     (r->inject.rows!=4||r->inject.cols!=10240)))return false;
 const lie_qwen_hc_pair_plan plan={r->rows,320,512,320,256,10};
 *out=plan;return true;
}
bool lie_qwen_hc_epilogue_route_make(const lie_qwen_hc_epilogue_request *r,
                                   lie_qwen_hc_epilogue_route *out) {
 if(!r||!out)return false;
 lie_qwen_hc_epilogue_route route={0};
 route.fused_inject=r->inject_output&&r->has_inject&&
   r->inject_storage_type==LIE_GGUF_F32;
 route.vectorized=!r->batch&&
   (r->xn_half||(r->matrix_rows&&r->streams==4&&r->hidden%4==0));
 route.consume_deferred=!r->batch&&r->has_deferred&&r->normed&&
   !r->xn_half&&r->fused_raw_projection&&!r->produce_q8;
 route.needs_inject_projection=r->inject_output&&r->has_inject&&
   !route.fused_inject;
 route.refresh_f32_for_inject=!r->batch&&route.needs_inject_projection&&
   r->xn_half;
 route.inject_parts=route.fused_inject?
   lie_qwen_hc_inject_parts(r->hidden,route.vectorized):1;
 if(r->batch)route.kind=LIE_QWEN_HC_EPILOGUE_SCALAR;
 else if(r->fused_scalar_projection)route.kind=LIE_QWEN_HC_EPILOGUE_SCALAR_UP;
 else if(r->xn_half)route.kind=r->fused_projection?
   LIE_QWEN_HC_EPILOGUE_HALF_FUSED:LIE_QWEN_HC_EPILOGUE_HALF;
 else if(route.consume_deferred)route.kind=LIE_QWEN_HC_EPILOGUE_DEFERRED;
 else if(r->fused_raw_projection&&r->produce_q8)
   route.kind=LIE_QWEN_HC_EPILOGUE_RAW_Q8;
 else if(r->fused_raw_projection)route.kind=LIE_QWEN_HC_EPILOGUE_RAW_F16;
 else route.kind=route.vectorized?
   LIE_QWEN_HC_EPILOGUE_VEC4:LIE_QWEN_HC_EPILOGUE_SCALAR;
 *out=route;
 return true;
}
bool lie_qwen_hc_down8_plan_make(uint32_t storage_type, uint32_t rows,
    uint32_t output_width, uint32_t input_width, uintptr_t weights,
    uintptr_t input, lie_qwen_hc_down8_plan *out) {
 if(!out || storage_type != LIE_GGUF_F16 || rows != 8 ||
    output_width != 320 || input_width != 10240 || !weights || !input ||
    weights % 8 || input % 16) return false;
 const lie_qwen_hc_down8_plan plan = {320 / 4, 4 * 32};
 *out=plan; return true;
}
bool lie_qwen_hc_cache_rows_plan_make(uint32_t storage_type, uint32_t rows,
    uint32_t output_width, uint32_t input_width, uintptr_t weights,
    uintptr_t input, lie_qwen_hc_cache_rows_plan *out) {
 if(!out || storage_type != LIE_GGUF_F16 || rows < 8 || rows > 2048 ||
    !weights || !input || weights % 8 || input % 16 ||
    !((output_width == 320 && input_width == 10240) ||
      (output_width == 10240 && input_width == 320))) return false;
 const uint32_t groups = rows / 8;
 const lie_qwen_hc_cache_rows_plan plan = {
    output_width / 4, groups, 128, groups * 8, rows % 8};
 *out=plan; return true;
}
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
 case LIE_QWEN_HC_COMBINE_NEXT_INJECT:
  if(s->decode||s->rows<16||s->rows>8192||s->hidden!=2560||
     s->streams!=4||s->inject_parts!=3)return false;
  p.inject_parts=3;
  break;
 case LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE:
  if(s->decode||s->rows>8192)return false;
  /* Same numerical envelope and 256-thread mapping as the native producer. */
  /* fall through */
 case LIE_QWEN_HC_COMBINE_F32_HALF_AUTO:
 case LIE_QWEN_HC_COMBINE_F32_HALF:
  if(s->rows<16||s->hidden!=2560||s->streams!=4||!s->inject_parts)return false;
  if(op==LIE_QWEN_HC_COMBINE_F32_HALF_AUTO)
   p.route=!s->decode&&s->rows==2048
      ?LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE:LIE_QWEN_HC_COMBINE_F32_HALF;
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

bool lie_qwen_hc_down_chain_plan_make(const lie_qwen_hc_down_chain_bindings *b,
 lie_qwen_hc_down_chain_plan *out) {
 if(!b||!out||b->rows<96||b->rows>8192||b->m!=320||b->k!=10240||
    b->streams!=4)return false;
 const void *ptr[]={b->weights,b->input,b->activated,b->half};
 const size_t bytes[]={b->weight_bytes,b->input_bytes,b->activated_bytes,b->half_bytes};
 const size_t need[]={320u*10240u*2u,(size_t)b->rows*10240u*2u,
   (size_t)b->rows*320u*4u,(size_t)b->rows*320u*2u};
 const size_t align[]={16,16,4,2};
 for(size_t i=0;i<4;++i){
   const uintptr_t at=(uintptr_t)ptr[i];
   if(!ptr[i]||bytes[i]<need[i]||at%align[i]||at>UINTPTR_MAX-bytes[i])return false;
   for(size_t j=0;j<i;++j){
     const uintptr_t other=(uintptr_t)ptr[j];
     if(!(at+bytes[i]<=other||other+bytes[j]<=at))return false;
   }
 }
 const lie_qwen_hc_down_chain_plan p={5,(b->rows+31)/32,256,0.25f};
 *out=p;return true;
}

bool lie_qwen_hc_down_fixed_surface_plan_make(
 const lie_qwen_hc_down_chain_bindings *b,lie_qwen_hc_down_chain_plan *out) {
 if(!b||b->rows!=2048)return false;
 return lie_qwen_hc_down_chain_plan_make(b,out);
}

bool lie_qwen_hc_down_chain_eligible(const lie_qwen_hc_projection_request *r,
 bool ordinary_prefill) {
 lie_qwen_hc_projection_route route;
 return ordinary_prefill&&r&&r->rows==2048&&r->hc_dim==10240&&
   r->max_half_cols>=r->hc_dim&&
   lie_qwen_hc_projection_route_make(r,&route)&&route.fused_raw_projection;
}

lie_qwen_hc_moe_register_even_variant lie_qwen_hc_moe_register_even_select(
    const lie_qwen_hc_moe_next_binding *binding, bool issue_fence_qualified) {
  if (!lie_qwen_hc_moe_register_even_shape(binding))
    return LIE_QWEN_HMN_VARIANT_REFUSED;
  return issue_fence_qualified ? LIE_QWEN_HMN_VARIANT_ISSUE_FENCE
                               : LIE_QWEN_HMN_VARIANT_REGISTER_EVEN;
}

lie_qwen_hc_moe_register_even_variant lie_qwen_hc_moe_balanced_select(
    const lie_qwen_hc_moe_next_binding *binding, bool balanced_qualified) {
  const lie_qwen_hc_moe_register_even_variant parent =
      lie_qwen_hc_moe_register_even_select(binding, true);
  return parent != LIE_QWEN_HMN_VARIANT_REFUSED && balanced_qualified
      ? LIE_QWEN_HMN_VARIANT_BALANCED_PREPARE : parent;
}
