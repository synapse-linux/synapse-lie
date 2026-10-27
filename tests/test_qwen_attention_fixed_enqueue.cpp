// SPDX-License-Identifier: MIT
// Compile the exact production recipe against borrowed-buffer witnesses.
// CPU stubs observe calls; they are not model inference or GPU qualification.
#include "lie/qwen_attention.h"
#include "lie/hip_qwen_f16_projection.h"
#include "lie/kernel_plan.h"
#include <cstdint>
#include <cstdlib>
using __half=std::uint16_t;
struct Tensor {const void* data;const float* f32()const{return static_cast<const float*>(data);}};
static float gamma[2],q[2],gate[2];
static __half input[2],keys[2],values[2];
static std::uint32_t position=17;
static lie_qwen_device_rope rope{};
static unsigned native_calls=0,fixed_calls=0;
static bool successful=true,binding_ok=true;
static lie_qwen_attention_projection_output expected{};
static const void* expected_weights=&gamma[1];
static void* expected_stream=&position;
static std::uint32_t expected_rows=2048;
static bool observe(const void* w,const void* x,
    const lie_qwen_attention_projection_output* o,std::uint32_t n,void* stream) {
    binding_ok&=w==expected_weights&&x==input&&n==expected_rows&&stream==expected_stream&&
        o&&o->q_gamma==expected.q_gamma&&o->k_gamma==expected.k_gamma&&
        o->query==expected.query&&o->gate==expected.gate&&o->keys==expected.keys&&
        o->values==expected.values&&o->position==expected.position&&
        o->theta==expected.theta&&o->eps==expected.eps&&o->rope==expected.rope;
    return successful;
}
extern "C" bool lie_hip_qwen_f16_attention_fixed_surface(const void* w,const void* x,
    const lie_qwen_attention_projection_output* o,std::uint32_t n,void* stream) {
    ++fixed_calls;return observe(w,x,o,n,stream);
}
static bool AttentionF16Gemm(const void* w,const __half* x,const float* qg,
    const float* kg,float* query,float* g,__half* k,__half* v,std::uint32_t n,
    const std::uint32_t* pos,float theta,float eps,void* stream,
    const lie_qwen_device_rope* r) {
    ++native_calls;
    const lie_qwen_attention_projection_output o{qg,kg,query,g,k,v,pos,theta,eps,r};
    return observe(w,x,&o,n,stream);
}
static bool invoke(std::uint32_t n_tokens,bool ordinary_indexer_prefill) {
    const struct {Tensor attn_qkv,attn_q_norm,attn_k_norm;} l{
        {expected_weights},{gamma},{gamma+1}};
    const struct {void* x_half;float* q;float* attn_gate;} s_{input,q,gate};
    const struct {__half* k_cache;__half* v_cache;const lie_qwen_device_rope* rope;}
        s{keys,values,&rope};
    const struct {float rope_theta,rms_eps;} c{10000.0f,0.000001f};
    const auto* pos=&position;void* stream_=expected_stream;
    const lie_qwen_fused_qkv_request fused_request{
        {LIE_GGUF_Q8_0,2560,13312,n_tokens,true,2560},8192,24,2,256,64,false};
    (void)fused_request;(void)ordinary_indexer_prefill;
    bool prepared=false;
#include "attention_enqueue.inc"
    return prepared;
}
int main(int argc,char** argv) {
    if(argc!=5)return 7;
    const bool want_fixed=argv[1][0]=='1';successful=argv[2][0]=='1';
    expected_rows=static_cast<std::uint32_t>(std::strtoul(argv[3],nullptr,10));
    expected={gamma,gamma+1,q,gate,keys,values,&position,10000.0f,0.000001f,&rope};
    const bool result=invoke(expected_rows,argv[4][0]=='1');
    return result==successful&&binding_ok&&fixed_calls==unsigned(want_fixed)&&
        native_calls==unsigned(!want_fixed)?0:1;
}
