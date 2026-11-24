// SPDX-License-Identifier: MIT
// Shared original C17 shape/address owner; actual entry is CPU-intercepted.
extern "C" bool lie_qualify_output_fixed(const void *w,const void *x,float *y,
    uint32_t n,uint32_t m,uint32_t k,unsigned variant,void *stream) {
    using namespace lie::qwen_hip::f16_projection;
    lie_qwen_f16_projection_plan p{};
    if(variant>2||(variant!=0&&n!=2048)||
       !lie_output_q8_binding_plan(w,x,y,n,m,k,&p))return false;
    if(variant==0) {
        hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,2,8,1>),
            dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
            w,static_cast<const __half*>(x),y,size_t(n),size_t(m),size_t(k),
            static_cast<const __half*>(nullptr),static_cast<__half*>(nullptr),
            static_cast<void*>(nullptr),static_cast<const float*>(nullptr),
            static_cast<float*>(nullptr),AttentionProjectionOutput{});
    } else {
        const auto kernel=variant==1?OutputFixedShapeKernel<>:OutputFullTileKernel<>;
        hipLaunchKernelGGL(kernel,dim3(p.grid_x,p.grid_y),dim3(p.threads),0,
            static_cast<hipStream_t>(stream),w,static_cast<const __half*>(x),y);
    }
    return hipGetLastError()==hipSuccess;
}
