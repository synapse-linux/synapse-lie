// SPDX-License-Identifier: MIT AND Apache-2.0
// Exact helper definitions extracted from qsa_score.cu; keep arithmetic and
// aligned4/vector access unchanged. Include inside the caller namespace.
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float full_div(float x,float y) { return lie_triton_f32::divide(x,y); }
using bf16=__nv_bfloat16;
// Four/eight BF16 channels per existing pool/score lane. The C span contract
// remains aligned4, including borrowed views; no wider caller alignment is
// imposed and no access reaches beyond its validated logical channel extent.
__device__ __forceinline__ uint2 load4(const bf16 *p) {
    if(!((uintptr_t)p&7u))return *(const uint2*)p;
    const unsigned *v=(const unsigned*)p;return make_uint2(v[0],v[1]);
}
__device__ __forceinline__ uint4 load8(const bf16 *p) {
    if(!((uintptr_t)p&15u))return *(const uint4*)p;
    const unsigned *v=(const unsigned*)p;return make_uint4(v[0],v[1],v[2],v[3]);
}
__device__ __forceinline__ float component(uint2 v,unsigned i) {
    unsigned word=i<2?v.x:v.y;
    return __bfloat162float(__ushort_as_bfloat16((unsigned short)(word>>((i&1u)*16))));
}
__device__ __forceinline__ unsigned short component_bits(uint4 v,unsigned i) {
    unsigned word=i<2?v.x:i<4?v.y:i<6?v.z:v.w;
    return (unsigned short)(word>>((i&1u)*16));
}
__device__ __forceinline__ bool finite_bits(unsigned short bits) {
    return (bits&0x7f80u)!=0x7f80u;
}
__device__ __forceinline__ float score_fma(unsigned short key,unsigned short query,float sum) {
#if __CUDA_ARCH__ >= 800
    float out;
    asm volatile("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(out) : "h"(key),"h"(query),"f"(sum));
    return out;
#else
    return __fmaf_rn(__bfloat162float(__ushort_as_bfloat16(key)),
                    __bfloat162float(__ushort_as_bfloat16(query)),sum);
#endif
}
