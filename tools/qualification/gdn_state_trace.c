/* SPDX-License-Identifier: MIT */
#include "gdn_state_trace.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static const size_t bytes[]={48u*128*128*4,3u*10240*4,2048u*10240*4,
 2048u*16*3*4,2048u*48*2*4,2048u*48*128*4,48u*128*128*4,
 2048u*48*2*4,48u*4,48u*4,128u*4,48u*128*4,48u*128*2,3u*10240*4};
const char *lie_qual_gdn_filename(enum lie_qual_gdn_role r) {
 static const char *const n[]={"gdn-state-before.f32","gdn-history-before.f32",
 "gdn-convolved.f32","gdn-scales.f32","gdn-decay-beta.f32","gdn-raw.f32",
 "gdn-state-after.f32","gdn-alpha-beta.f32","gdn-a.f32","gdn-dt.f32",
 "gdn-norm.f32","gdn-z-last.f32","gdn-output-last.f16","gdn-history-after.f32"};
 return (unsigned)r<LIE_QUAL_GDN_ROLES?n[r]:NULL;
}
size_t lie_qual_gdn_bytes(enum lie_qual_gdn_role r) {return (unsigned)r<LIE_QUAL_GDN_ROLES?bytes[r]:0;}
bool lie_qual_gdn_init(lie_qual_gdn_trace *p,lie_qual_gdn_copy copy,
 lie_qual_gdn_drain drain,lie_qual_gdn_write write,void *ctx) {
 if(!p||p->scratch||p->busy||p->pending||!copy||!drain||!write)return false;
 void *scratch=malloc(bytes[LIE_QUAL_GDN_CONVOLVED]);if(!scratch)return false;
 *p=(lie_qual_gdn_trace){.copy=copy,.drain=drain,.write=write,.context=ctx,
 .scratch=scratch,.scratch_bytes=bytes[LIE_QUAL_GDN_CONVOLVED]};return true;
}
bool lie_qual_gdn_retire(lie_qual_gdn_trace *p) {
 if(!p||p->busy)return false;
 if(!p->pending)return true;
 p->busy=true;uint32_t rc=p->drain(p->context,p->pending_stream);p->busy=false;
 if(rc){p->failed=true;return false;}p->pending=false;p->pending_stream=NULL;return true;
}
static bool span(const void *base,size_t offset,size_t count,const void **out) {
 uintptr_t v=(uintptr_t)base;
 if(!v||offset>UINTPTR_MAX-v||count>UINTPTR_MAX-v-offset)return false;
 *out=(const void *)(v+offset);return true;
}
static bool emit(lie_qual_gdn_trace *p,enum lie_qual_gdn_role role,const void *src) {
 size_t n=lie_qual_gdn_bytes(role);const void *checked;
 if(!n||n>p->scratch_bytes||!span(src,0,n,&checked)){p->failed=true;return false;}
 p->busy=true;p->pending=true;p->pending_stream=p->stream;
 uint32_t rc=p->copy(p->context,p->scratch,checked,n,p->stream);p->busy=false;
 bool retired=lie_qual_gdn_retire(p);
 if(rc||!retired||p->failed){p->failed=true;return false;}
 p->busy=true;bool ok=p->write(p->context,role,p->scratch,n);p->busy=false;
 if(!ok||p->failed){p->failed=true;return false;}
 ++p->records;p->bytes_written+=n;return true;
}
bool lie_qual_gdn_before(lie_qual_gdn_trace *p,const lie_qwen_gdn_bindings *b,
 uint32_t rows,uint32_t kh,uint32_t vh,uint32_t d,uint32_t taps,bool split,
 bool convolved,void *stream) {
 if(!p||!p->scratch)return false;
 if(p->busy){p->failed=true;return false;}
 if(p->failed)return false;
 if(p->sealed)return true;
 if(p->pending||p->started||!b||rows!=2048||kh!=16||vh!=48||d!=128||taps!=4||
 !split||!convolved||b->qkv_stride!=16384||b->z_stride!=16384||b->eps!=1e-6f||
 !b->state||!b->conv_state||!b->conv_scratch||!b->qn||!b->kn||!b->raw||
 !b->alpha_beta||!b->a||!b->dt||!b->norm_w||!b->z||!b->out_half||b->out_q8) {
  p->failed=true;return false;
 }
 for(unsigned i=0;i<7;++i)if(b->state_snapshots.rows[i]||b->conv_snapshots.rows[i]){p->failed=true;return false;}
 p->source=*b;p->stream=stream;p->started=true;
 return emit(p,LIE_QUAL_GDN_STATE_BEFORE,b->state)&&emit(p,LIE_QUAL_GDN_HISTORY_BEFORE,b->conv_state);
}
bool lie_qual_gdn_after(lie_qual_gdn_trace *p,const lie_qwen_gdn_bindings *b,void *stream,bool native) {
 if(!p||!p->scratch)return false;
 if(p->busy){p->failed=true;return false;}
 if(p->failed)return false;
 if(p->sealed)return true;
 if(!native||!p->started||p->pending||!b||stream!=p->stream||
 b->state!=p->source.state||b->conv_state!=p->source.conv_state||
 b->conv_scratch!=p->source.conv_scratch||b->qn!=p->source.qn||b->kn!=p->source.kn||
 b->raw!=p->source.raw||b->alpha_beta!=p->source.alpha_beta||b->a!=p->source.a||
 b->dt!=p->source.dt||b->norm_w!=p->source.norm_w||b->z!=p->source.z||
 b->out_half!=p->source.out_half||b->z_stride!=p->source.z_stride) {p->failed=true;return false;}
 const void *z,*half;
 if(!span(b->z,(size_t)2047*16384*4,bytes[LIE_QUAL_GDN_Z_LAST],&z)||
 !span(b->out_half,(size_t)2047*6144*2,bytes[LIE_QUAL_GDN_HALF_LAST],&half)){p->failed=true;return false;}
 const void *src[]={b->conv_scratch,b->qn,b->kn,b->raw,b->state,b->alpha_beta,
 b->a,b->dt,b->norm_w,z,half,b->conv_state};
 for(unsigned i=2;i<LIE_QUAL_GDN_ROLES;++i)if(!emit(p,(enum lie_qual_gdn_role)i,src[i-2]))return false;
 p->sealed=true;return true;
}
bool lie_qual_gdn_destroy(lie_qual_gdn_trace *p) {
 if(!p||p->busy||p->pending)return false;
 free(p->scratch);memset(p,0,sizeof(*p));return true;
}
