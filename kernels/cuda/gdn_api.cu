// SPDX-License-Identifier: MIT
#include "gdn_internal.cuh"
extern "C" lie_status lie_cuda_gdn_prepare(lie_cuda_gdn_launch *out,lie_error *e) {
    if (!out) return LIE_INVALID;
    int device=0,sms=0;cudaError_t r=cudaGetDevice(&device);
    if (r==cudaSuccess) r=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (r==cudaSuccess) *out={LIE_CUDA_GDN_ABI,sizeof(*out),static_cast<uint32_t>(sms),device};
    return gr(r,e);
}
extern "C" lie_status lie_cuda_gdn_device(const lie_cuda_gdn_args *a,lie_error *e) {
    int device=0;cudaError_t r=cudaGetDevice(&device);if (r!=cudaSuccess) return gr(r,e);
    if (device==a->launch.device) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"DeltaNet launch belongs to another CUDA device");
    return LIE_WRONG_OWNER;
}
// Last three qkv projection rows after accepting rows tokens; zero copies input.
// Out-of-place by contract, so candidate publication stays outside the kernels.
template<bool GUARDED> __global__ static void conv_tail(const __nv_bfloat16 *p,const __nv_bfloat16 *in,
                                __nv_bfloat16 *out,unsigned rows,unsigned c,unsigned pw,const unsigned *guard) {
    if constexpr(GUARDED) { if(*guard)return; }
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=3*c) return;
    unsigned src=rows+i/c,col=i%c;
    out[i]=src<3?in[src*c+col]:p[(size_t)(src-3)*pw+col];
}
static lie_status launch_tail(const lie_cuda_gdn_args *a,lie_cuda_span guard,unsigned pw,lie_error *e) {
    const unsigned c=(2*a->nk+a->nv)*128;
    auto launch=[&](auto kernel) { kernel<<<(3*c+255)/256,256,0,gs(a)>>>(gp<__nv_bfloat16>(a,LIE_GDN_PROJECTION),
        gp<__nv_bfloat16>(a,LIE_GDN_CONV_IN),gp<__nv_bfloat16>(a,LIE_GDN_CONV_OUT),a->rows,c,pw,(const unsigned*)guard.data); };
    if(guard.data)launch(conv_tail<true>);else launch(conv_tail<false>);
    return gr(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_gdn_tail(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_tail(a,guard,(2*a->nk+2*a->nv)*128+2*a->nv,e);
}
#ifdef LIE_SPARK_GDN_TYPED_PREFILL
extern "C" lie_status lie_cuda_gdn_tail_typed_prefill(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_tail(a,guard,16384u,e);
}
#endif
