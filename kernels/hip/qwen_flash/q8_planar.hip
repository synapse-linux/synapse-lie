// SPDX-License-Identifier: MIT
// Gufo f783fedb Q8 dot order, owned native DPP reduction and lossless SoA load.
// Provenance: third_party/gufo/qwen-q8-planar-vocabulary.json.
#include "lie/hip_qwen_q8_planar.h"
#include "vector_math.hpp"
#include "q8_native_math.hpp"
namespace lie::qwen_hip::planar {
using namespace vector_math;
__launch_bounds__(256) static __global__ void PackQ8PlanarKernel(
    const block_q8_0 *__restrict__ source,int *__restrict__ codes,
    unsigned short *__restrict__ scales,uint32_t blocks) {
    const uint32_t b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=blocks)return;
    // Bit copy: do not canonicalize NaN, subnormal or signed-zero scales.
    __builtin_memcpy(scales+b,&source[b].d,2);
#pragma unroll
    for(int word=0;word<8;++word)codes[b*8+word]=get_int_b2(source[b].qs,word);
}
__launch_bounds__(32,1) static __global__ void Q8PlanarVocabularyKernel(
    const int *__restrict__ codes,const unsigned short *__restrict__ scales,
    const block_q8_1 *__restrict__ input,float *__restrict__ output,uint32_t k) {
    constexpr int vdr=VDR_Q8_0_Q8_1_MMVQ;
    constexpr int blocks_per_iter=vdr*32/QI8_0;
    const int lane=threadIdx.x,blocks_per_row=k/QK8_0;
    const int row_offset=blockIdx.x*blocks_per_row;
    const int kqs=vdr*(lane%(QI8_0/vdr));
    float sum=0;
    for(int kb=lane/(QI8_0/vdr);kb<blocks_per_row;kb+=blocks_per_iter) {
        int v[vdr],u[vdr];
#pragma unroll
        for(int i=0;i<vdr;++i) {
            v[i]=codes[(row_offset+kb)*8+kqs+i];
            u[i]=get_int_b4(input[kb].qs,kqs+i);
        }
        // Same helper, ten K groups/lane, scale product and accumulation order
        // as the current native parent; only the weight load layout differs.
        sum+=vec_dot_q8_0_q8_1_impl<float,vdr>(v,u,
          __ushort_as_half(scales[row_offset+kb]),__low2half(input[kb].ds));
    }
    sum=::lie::qwen_hip::vector::native_q8::warp_reduce_sum<32>(sum);
    if(lane==0)output[blockIdx.x]=sum;
}
static bool span(const void *p,size_t n,size_t alignment) {
    const auto a=reinterpret_cast<uintptr_t>(p);
    return p&&n&&a%alignment==0&&a<=UINTPTR_MAX-n;
}
static bool disjoint(const void *a,size_t an,const void *b,size_t bn) {
    const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
    return x+an<=y||y+bn<=x;
}
}
extern "C" int lie_hip_qwen_q8_planar_pack(const void *source,size_t source_bytes,
    void *mirror,size_t mirror_bytes,const lie_qwen_q8_planar_plan *p,void *queue) {
    using namespace lie::qwen_hip::planar;
    if(!lie_qwen_q8_planar_plan_valid(p)||source_bytes<p->source_bytes||mirror_bytes<p->mirror_bytes||
       !span(source,source_bytes,2)||!span(mirror,mirror_bytes,4)||
       !disjoint(source,source_bytes,mirror,mirror_bytes))return -1;
    auto *scales=reinterpret_cast<unsigned short *>(static_cast<unsigned char *>(mirror)+p->scales_offset);
    PackQ8PlanarKernel<<<p->pack_grid,256,0,static_cast<hipStream_t>(queue)>>>(
      static_cast<const block_q8_0 *>(source),static_cast<int *>(mirror),scales,p->blocks);
    return hipGetLastError()==hipSuccess?0:-3;
}
extern "C" int lie_hip_qwen_q8_planar_vocabulary(const void *mirror,size_t mirror_bytes,
    const void *input,size_t input_bytes,float *output,size_t output_bytes,
    const lie_qwen_dense_request *r,const lie_qwen_q8_planar_plan *p,void *queue) {
    using namespace lie::qwen_hip::planar;
    if(!lie_qwen_q8_planar_vocabulary_eligible(r,p)||
       mirror_bytes<p->mirror_bytes||input_bytes<size_t(p->input_stride)*36||
       output_bytes<size_t(p->m)*sizeof(float)||!span(mirror,mirror_bytes,4)||
       !span(input,input_bytes,4)||!span(output,output_bytes,4)||
       !disjoint(mirror,mirror_bytes,input,input_bytes)||
       !disjoint(mirror,mirror_bytes,output,output_bytes)||
       !disjoint(input,input_bytes,output,output_bytes))return -1;
    const auto *scales=reinterpret_cast<const unsigned short *>(static_cast<const unsigned char *>(mirror)+p->scales_offset);
    Q8PlanarVocabularyKernel<<<p->vector_grid,32,0,static_cast<hipStream_t>(queue)>>>(
      static_cast<const int *>(mirror),scales,static_cast<const block_q8_1 *>(input),
      output,p->k);
    return hipGetLastError()==hipSuccess?0:-3;
}
