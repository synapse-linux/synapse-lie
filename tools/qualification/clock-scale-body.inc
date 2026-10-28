// SPDX-License-Identifier: MIT
// Shared bounded calibration work; independent affine CPU oracle.
  uint32_t value=0x12345000u+threadIdx.x;
  __builtin_amdgcn_sched_barrier(0);
  const auto begin=static_cast<uint64_t>(wall_clock64());
  asm volatile("" ::: "memory");
  for(uint32_t i=0;i<iterations;++i) {
    value=value*1664525u+1013904223u;
    // Retain serial integer work; the CPU oracle uses affine composition
    // instead of this loop. No volatile loads or device memory are in it.
    asm volatile("" : "+v"(value));
  }
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("" : : "v"(value) : "memory");
  const auto end=static_cast<uint64_t>(wall_clock64());
  samples[threadIdx.x*3]=begin;
  samples[threadIdx.x*3+1]=end;
  samples[threadIdx.x*3+2]=value;
