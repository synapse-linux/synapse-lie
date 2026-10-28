// SPDX-License-Identifier: MIT
extern "C" bool lie_qualify_hc_moe_clock(
    uint64_t* samples,size_t words,uint32_t iterations,void* stream){
 if(!samples||(uintptr_t)samples%8||words!=96||
    (iterations!=65536&&iterations!=1048576))return false;
 hipLaunchKernelGGL(lie::qwen_hip::hc::HcMoeClockScaleKernel,dim3(1),dim3(32),0,
   static_cast<hipStream_t>(stream),samples,iterations);
 return hipGetLastError()==hipSuccess;
}
