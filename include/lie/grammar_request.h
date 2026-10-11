/* SPDX-License-Identifier: MIT */
#ifndef LIE_GRAMMAR_REQUEST_H
#define LIE_GRAMMAR_REQUEST_H
#include "lie/executor.h"
#include "lie/grammar_spec.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GRAMMAR_REQUEST_ABI 1u
typedef struct lie_grammar_request lie_grammar_request;
typedef struct {
    uint32_t abi_version,struct_bytes,maximum_nodes,maximum_depth;
    size_t maximum_body_bytes,maximum_spec_bytes,maximum_number_bytes;
    size_t metadata_budget_bytes,float_scratch_budget_bytes;
} lie_grammar_request_options;
typedef struct {
    uint32_t present,nodes,holds;
    size_t metadata_bytes,spec_bytes,float_scratch_peak_bytes;
    lie_grammar_kind kind;
    const char *field; /* original source field; static US English */
} lie_grammar_request_status;
/* Shared transport-independent counted JSON admission. Original TensorFold
 * request_spec precedence/readers and required-tool refusal; canonical text
 * uses original CPython3.12.3 binary64 parser/shortest repr and json separators.
 * Fixed arena + separately bounded original numerical scratch. No CUDA,
 * model weight read, XGrammar compiler, Python interpreter, queue or worker.
 * UTF8 is counted, including escaped U+0000. Lone surrogates are explicitly
 * unsupported at this ABI; no invalid UTF8 or lossy replacement is admitted.
 * Owner thread only. Input loan ends at parse return; spec loan lasts until
 * close. Missing constraint leaves present=0 without constructing a compiler.
 * Optional original compiler preflight is performed by the model core later.
 * Failure leaves output NULL. Finite ceilings never truncate schema/text. */
lie_status lie_grammar_request_plan(const lie_grammar_request_options *,size_t *,lie_error *);
lie_status lie_grammar_request_parse(const lie_grammar_request_options *,const char *,size_t,lie_grammar_request **,lie_error *);
lie_status lie_grammar_request_get(lie_grammar_request *,const lie_grammar_spec **,const char **,lie_error *);
lie_status lie_grammar_request_snapshot(lie_grammar_request *,lie_grammar_request_status *,lie_error *);
lie_status lie_grammar_request_hold(lie_grammar_request *,lie_error *);
lie_status lie_grammar_request_release(lie_grammar_request *,lie_error *);
lie_status lie_grammar_request_close(lie_grammar_request **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
