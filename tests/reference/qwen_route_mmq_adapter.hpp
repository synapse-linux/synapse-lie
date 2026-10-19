// SPDX-License-Identifier: MIT
// Actual private typed MMQ wrappers, compiled with a host-only call recorder.
namespace lie::route_mmq_adapter {
using hipStream_t=void*;
enum ggml_type {GGML_TYPE_Q5_1=7,GGML_TYPE_Q8_0=8,GGML_TYPE_Q2_K=10,GGML_TYPE_Q4_K=12,GGML_TYPE_Q5_K=13,GGML_TYPE_IQ2_XXS=16};
struct Call {lie_gpu_scratch *arena_owner;ggml_type type;const void *w,*x,*ids,*out,*pair,*pair_out;int m,k,tokens,experts,used,input_k;hipStream_t stream;lie_qwen_route_limits limits;};
inline Call call{};
template<ggml_type type> int qfn_mmq_moe_impl(lie_gpu_scratch *arena_owner,const char*,const void*w,const float*x,const int32_t*ids,float*out,int m,int k,int tokens,int experts,int used,hipStream_t stream,const void*pair=nullptr,float*pair_out=nullptr,int input_k=0,lie_qwen_route_limits limits={}){
 call={arena_owner,type,w,x,ids,out,pair,pair_out,m,k,tokens,experts,used,input_k,stream,limits};return 37;
}
int lie_qwen_mmq_q8_0_moe_raw(lie_gpu_scratch *arena_owner, const void* W, const float* X,
                                    const int32_t* ids, float* out, int M,
                                    int K, int n_tokens, int n_experts,
                                    int n_expert_used, hipStream_t stream, lie_qwen_route_limits limits) {
  return qfn_mmq_moe_impl<GGML_TYPE_Q8_0>(arena_owner,
      "qfn_mmq_q8_0_moe_raw", W, X, ids, out, M, K, n_tokens, n_experts,
      n_expert_used, stream, nullptr, nullptr, 0, limits);
}
int lie_qwen_mmq_q4_K_moe_raw(lie_gpu_scratch *arena_owner,
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream, lie_qwen_route_limits limits) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q4_K>(arena_owner, "qfn_mmq_q4_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr, 0, limits);
}
int lie_qwen_mmq_q5_1_moe_raw(lie_gpu_scratch *arena_owner,
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream, lie_qwen_route_limits limits) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q5_1>(arena_owner, "qfn_mmq_q5_1_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr, 0, limits);
}
int lie_qwen_mmq_q5_K_moe_raw(lie_gpu_scratch *arena_owner,
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream, lie_qwen_route_limits limits) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q5_K>(arena_owner, "qfn_mmq_q5_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr, 0, limits);
}
int lie_qwen_mmq_q4_K_moe_pair_unique(lie_gpu_scratch *arena_owner,
    const void * W_a, const void * W_b, const float * X, const int32_t * ids,
    float * out_a, float * out_b, int M, int K, int n_tokens, int n_experts,
    int n_expert_used, hipStream_t stream, lie_qwen_route_limits limits) {
    if (!W_b || !out_b) return -1;
    return qfn_mmq_moe_impl<GGML_TYPE_Q4_K>(arena_owner, "qfn_mmq_q4_K_moe_pair_unique",
        W_a, X, ids, out_a, M, K, n_tokens, n_experts, n_expert_used, stream,
        W_b, out_b, 0, limits);
}
int lie_qwen_mmq_q2_K_moe_raw(lie_gpu_scratch *arena_owner,
    const void* W, const float* X, const int32_t* ids, float* out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, int input_k, lie_qwen_route_limits limits) {
  return qfn_mmq_moe_impl<GGML_TYPE_Q2_K>(arena_owner,
      "qfn_mmq_q2_K_moe_raw", W, X, ids, out, M, K, n_tokens, n_experts,
      n_expert_used, stream, nullptr, nullptr, input_k, limits);
}
int lie_qwen_mmq_iq2_xxs_moe_raw(lie_gpu_scratch *arena_owner,
    const void* W, const float* X, const int32_t* ids, float* out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, const void* W_b, float* out_b, lie_qwen_route_limits limits) {
  return qfn_mmq_moe_impl<GGML_TYPE_IQ2_XXS>(arena_owner,
      "qfn_mmq_iq2_xxs_moe_raw", W, X, ids, out, M, K, n_tokens, n_experts,
      n_expert_used, stream, W_b, out_b, 0, limits);
}
}
