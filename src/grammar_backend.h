/* SPDX-License-Identifier: MIT */
/* Private exception-safe C ABI. Only this adapter sees original C++ types. */
#ifndef LIE_GRAMMAR_BACKEND_H
#define LIE_GRAMMAR_BACKEND_H
#include "lie/executor.h"
#include "lie/grammar_spec.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_xgrammar_compiler_create(const char *,size_t,uint32_t,void **,lie_error *);
lie_status lie_xgrammar_compile(void *,lie_grammar_kind,const char *,size_t,void **,uint64_t *,lie_error *);
lie_status lie_xgrammar_validate(void *,lie_grammar_kind,const char *,size_t,lie_error *);
lie_status lie_xgrammar_cache(void *,uint64_t *,lie_error *);
lie_status lie_xgrammar_compiler_close(void **,lie_error *);
lie_status lie_xgrammar_stops(void *,const int32_t *,uint32_t,lie_error *);
lie_status lie_xgrammar_terminated(void *,uint32_t *,lie_error *);
lie_status lie_xgrammar_fill(void *,int32_t *,uint32_t,uint32_t,uint32_t,lie_error *);
lie_status lie_xgrammar_accept(void *,int32_t,uint32_t *,lie_error *);
lie_status lie_xgrammar_rollback(void *,lie_error *);
lie_status lie_xgrammar_matcher_close(void **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
