/* SPDX-License-Identifier: MIT */
/* Explicit absence of optional original XGrammar; never a surrogate matcher. */
#include "grammar_backend.h"
#include <stdio.h>
static lie_status missing(lie_error *e) {if(e)snprintf(e->message,sizeof(e->message),"Structured output requires the optional original XGrammar backend");return LIE_UNSUPPORTED;}
lie_status lie_xgrammar_compiler_create(const char *s,size_t n,uint32_t v,void **out,lie_error *e) {(void)s;(void)n;(void)v;(void)out;return missing(e);}
lie_status lie_xgrammar_compile(void *p,lie_grammar_kind k,const char *s,size_t n,void **out,uint64_t *z,lie_error *e) {(void)p;(void)k;(void)s;(void)n;(void)out;(void)z;return missing(e);}
lie_status lie_xgrammar_validate(void *p,lie_grammar_kind k,const char *s,size_t n,lie_error *e) {(void)p;(void)k;(void)s;(void)n;return missing(e);}
lie_status lie_xgrammar_cache(void *p,uint64_t *out,lie_error *e) {(void)p;(void)out;return missing(e);}
lie_status lie_xgrammar_stops(void *p,const int32_t *ids,uint32_t n,lie_error *e) {(void)p;(void)ids;(void)n;return missing(e);}
lie_status lie_xgrammar_compiler_close(void **p,lie_error *e) {(void)p;return missing(e);}
lie_status lie_xgrammar_terminated(void *p,uint32_t *out,lie_error *e) {(void)p;(void)out;return missing(e);}
lie_status lie_xgrammar_fill(void *p,int32_t *b,uint32_t r,uint32_t w,uint32_t at,lie_error *e) {(void)p;(void)b;(void)r;(void)w;(void)at;return missing(e);}
lie_status lie_xgrammar_accept(void *p,int32_t t,uint32_t *out,lie_error *e) {(void)p;(void)t;(void)out;return missing(e);}
lie_status lie_xgrammar_rollback(void *p,lie_error *e) {(void)p;return missing(e);}
lie_status lie_xgrammar_matcher_close(void **p,lie_error *e) {(void)p;return missing(e);}
