// SPDX-License-Identifier: MIT
// Actual private entry;shared C17 borrowed validation before enqueue.
extern "C" bool lie_qualify_hc_down_reuse(
 const lie_qwen_hc_down_chain_bindings *b,unsigned variant,void *stream) {
 lie_hcd_reuse_plan p{};
 if(!lie_hcd_reuse_plan_make(b,variant,&p))return false;
 using namespace lie::qwen_hip::hc_down;
 const auto launch=[&](auto kernel){
  hipLaunchKernelGGL(kernel,dim3(p.grid_x,p.grid_y),dim3(p.threads),0,
    static_cast<hipStream_t>(stream),
    static_cast<const std::uint16_t*>(b->weights),
    static_cast<const std::uint16_t*>(b->input),b->activated,
    static_cast<__half*>(b->half));
 };
 switch(variant){
 case LIE_HCD_SELECTED:launch(HcDownFixedSurfaceKernel);break;
 case LIE_HCD_MATCHED_BK128:launch(HcDownReuseKernel<64,32,16,16,128>);break;
 case LIE_HCD_REUSE_160X64:launch(HcDownReuseKernel<160,64,80,16,128>);break;
 default:return false;
 }
 return hipGetLastError()==hipSuccess;
}
