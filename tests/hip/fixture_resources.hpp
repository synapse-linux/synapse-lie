// SPDX-License-Identifier: MIT
#ifndef LIE_HIP_FIXTURE_RESOURCES_HPP
#define LIE_HIP_FIXTURE_RESOURCES_HPP
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
namespace lie::hip_fixture {
inline bool cleanup_failed=false;
inline void check(hipError_t code) {
  if(code!=hipSuccess)throw std::runtime_error(hipGetErrorString(code));
}
inline void cleanup(hipError_t code) noexcept {
  if(code!=hipSuccess){cleanup_failed=true;std::fprintf(stderr,"HIP cleanup failed: %s\n",hipGetErrorString(code));}
}
struct Buffer {
  void* data=nullptr;
  explicit Buffer(std::size_t bytes){check(hipMalloc(&data,bytes));}
  ~Buffer(){if(data)cleanup(hipFree(data));}
  Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Stream {
  hipStream_t value=nullptr;
  Stream(){check(hipStreamCreate(&value));}
  ~Stream(){cleanup(hipStreamDestroy(value));}
};
struct Graph {
  hipGraph_t value=nullptr;hipGraphExec_t exec=nullptr;
  ~Graph(){if(exec)cleanup(hipGraphExecDestroy(exec));if(value)cleanup(hipGraphDestroy(value));}
};
}
#endif
