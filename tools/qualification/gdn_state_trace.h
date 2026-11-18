/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_GDN_STATE_TRACE_H
#define LIE_QUAL_GDN_STATE_TRACE_H
#include "lie/qwen_recurrent.h"
#include <stddef.h>
enum lie_qual_gdn_role {
 LIE_QUAL_GDN_STATE_BEFORE,LIE_QUAL_GDN_HISTORY_BEFORE,LIE_QUAL_GDN_CONVOLVED,
 LIE_QUAL_GDN_SCALES,LIE_QUAL_GDN_AB,LIE_QUAL_GDN_RAW,LIE_QUAL_GDN_STATE_AFTER,
 LIE_QUAL_GDN_ALPHA_BETA,LIE_QUAL_GDN_A,LIE_QUAL_GDN_DT,LIE_QUAL_GDN_NORM,
 LIE_QUAL_GDN_Z_LAST,LIE_QUAL_GDN_HALF_LAST,LIE_QUAL_GDN_HISTORY_AFTER,
 LIE_QUAL_GDN_ROLES
};
typedef uint32_t (*lie_qual_gdn_copy)(void *,void *,const void *,size_t,void *);
typedef uint32_t (*lie_qual_gdn_drain)(void *,void *);
typedef bool (*lie_qual_gdn_write)(void *,enum lie_qual_gdn_role,const void *,size_t);
typedef struct {
 lie_qual_gdn_copy copy;lie_qual_gdn_drain drain;lie_qual_gdn_write write;void *context;
 unsigned char *scratch;size_t scratch_bytes,bytes_written;unsigned records;
 lie_qwen_gdn_bindings source;void *stream,*pending_stream;
 bool started,sealed,failed,busy,pending;
} lie_qual_gdn_trace;
size_t lie_qual_gdn_bytes(enum lie_qual_gdn_role);
const char *lie_qual_gdn_filename(enum lie_qual_gdn_role);
bool lie_qual_gdn_init(lie_qual_gdn_trace *,lie_qual_gdn_copy,lie_qual_gdn_drain,lie_qual_gdn_write,void *);
bool lie_qual_gdn_before(lie_qual_gdn_trace *,const lie_qwen_gdn_bindings *,
 uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,bool,bool,void *);
bool lie_qual_gdn_after(lie_qual_gdn_trace *,const lie_qwen_gdn_bindings *,void *,bool);
bool lie_qual_gdn_retire(lie_qual_gdn_trace *);
bool lie_qual_gdn_destroy(lie_qual_gdn_trace *);
void lie_qual_gdn_wrap_bind(lie_qual_gdn_trace *);
uint32_t lie_qual_gdn_hip_copy(void *,void *,const void *,size_t,void *);
uint32_t lie_qual_gdn_hip_drain(void *,void *);
#endif
