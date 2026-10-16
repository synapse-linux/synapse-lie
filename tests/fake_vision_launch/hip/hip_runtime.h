// SPDX-License-Identifier: MIT
// CPU-only enqueue recorder. No GPU runtime or numerical implementation.
#pragma once
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>
using hipStream_t = void *;
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}
};
namespace fake_vision_launch {
struct Launch {
    std::string kernel;
    dim3 grid, block;
    unsigned shared;
    hipStream_t stream;
    std::vector<std::uintptr_t> arguments;
};
inline std::vector<Launch> calls;
template<class T> std::uintptr_t bits(T value) {
    if constexpr(std::is_pointer_v<T>) return reinterpret_cast<std::uintptr_t>(value);
    else return static_cast<std::uintptr_t>(value);
}
template<class... Args> void capture(const char *name,dim3 grid,dim3 block,
    unsigned shared,hipStream_t stream,Args... args) {
    calls.push_back({name,grid,block,shared,stream,{bits(args)...}});
}
}
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
    fake_vision_launch::capture(#kernel, grid, block, shared, stream, __VA_ARGS__)
