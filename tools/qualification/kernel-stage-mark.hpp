// SPDX-License-Identifier: MIT
// Compiler anchors only;no extra CTA barrier or store-completion fence.
template<unsigned Marks,bool RowOnly=false,bool ExplicitGrid=false>
__device__ __forceinline__ void KernelStageMark(uint64_t *stamps,unsigned mark,
                                               size_t grid_x=0) {
  // Compiler anchors, not extra CTA barriers or device memory fences. The
  // samples delimit issued work; they do not drain outstanding memory stores.
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("" ::: "memory");
  const auto tick=static_cast<uint64_t>(wall_clock64());
  if((threadIdx.x&31)==0) {
    size_t block=blockIdx.x;
    if constexpr(!RowOnly) {
      if constexpr(ExplicitGrid)block+=static_cast<size_t>(blockIdx.y)*grid_x;
      else block+=static_cast<size_t>(blockIdx.y)*gridDim.x;
    }
    const size_t wave=block*8+threadIdx.x/32;
    reinterpret_cast<volatile uint64_t *>(stamps)[wave*Marks+mark]=tick;
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}
