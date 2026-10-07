/* SPDX-License-Identifier: MIT */
#include "cuda_grammar_ops_internal.h"
lie_status lie_cuda_grammar_point_enqueue(const lie_cuda_grammar_point_args *a,lie_error *e) {
    lie_cuda_grammar_point_sizes z;lie_status r=lie_cuda_grammar_point_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_grammar_point_launch(a,&z,e):r;
}
lie_status lie_cuda_grammar_index_enqueue(const lie_cuda_grammar_index_args *a,lie_error *e) {
    lie_cuda_grammar_index_sizes z;lie_status r=lie_cuda_grammar_index_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_grammar_index_launch(a,&z,e):r;
}
