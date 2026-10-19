// SPDX-License-Identifier: MIT
// Borrowed HIP enqueue leaves; original vision arithmetic lives in kernels.hpp.
#include "lie/hip_qwen_vision_kernels.h"
#include <qwen_vision/kernels.hpp>
#include <hip/hip_runtime.h>
using namespace lie::qwen_hip::vision;
namespace {
dim3 Grid(const lie_gpu_launch_grid &p){return dim3(p.x,p.y,p.z);}
dim3 Block(const lie_gpu_launch_grid &p){return dim3(p.threads);}

}
extern "C" bool lie_hip_qwen_vision_patchify(const uint8_t *pixels,void *patches,
    uint32_t width,uint32_t grid_width,uint32_t count,void *stream) {
    lie_gpu_launch_grid p{};
    if(!pixels||!patches||!lie_qwen_vision_image_grid(count,grid_width)||(uint64_t)grid_width*16!=width||
       !lie_qwen_vision_flat_launch(count,LIE_QWEN_VISION_PATCH_DIM,&p))return false;
    hipLaunchKernelGGL(Patchify,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        pixels,static_cast<Bf16*>(patches),width,grid_width,count);return true;
}
extern "C" bool lie_hip_qwen_vision_patch_position(float *hidden,const float *bias,
    const float *positions,uint32_t grid_height,uint32_t grid_width,uint32_t count,void *stream) {
    lie_gpu_launch_grid p{};
    if(!hidden||!bias||!positions||!lie_qwen_vision_image_grid(count,grid_width)||count/grid_width!=grid_height||
       !lie_qwen_vision_flat_launch(count,LIE_QWEN_VISION_HIDDEN,&p))return false;
    hipLaunchKernelGGL(PatchPosition,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        hidden,bias,positions,grid_height,grid_width,count);return true;
}
extern "C" bool lie_hip_qwen_vision_layer_norm(const float *input,void *output,
    const float *weight,const float *bias,uint32_t rows,uint32_t width,void *stream) {
    lie_gpu_launch_grid p{};
    if(!input||!output||!weight||!bias||!lie_qwen_vision_norm_launch(rows,width,&p))return false;
    hipLaunchKernelGGL(LayerNorm,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        input,static_cast<Bf16*>(output),weight,bias,width);return true;
}
extern "C" bool lie_hip_qwen_vision_bias_residual(float *hidden,const float *projection,
    const float *bias,uint32_t size,uint32_t width,void *stream) {
    lie_gpu_launch_grid p{};
    if(!hidden||!projection||!bias||!width||!lie_qwen_vision_flat_launch(size,1,&p))return false;
    hipLaunchKernelGGL(BiasResidual,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        hidden,projection,bias,size,width);return true;
}
extern "C" bool lie_hip_qwen_vision_activate(const float *input,const float *bias,void *output,
    uint32_t size,uint32_t width,bool approximate,void *stream) {
    lie_gpu_launch_grid p{};
    if(!input||!bias||!output||!width||!lie_qwen_vision_flat_launch(size,1,&p))return false;
    hipLaunchKernelGGL(Activate,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        input,bias,static_cast<Bf16*>(output),size,width,approximate);return true;
}
extern "C" bool lie_hip_qwen_vision_qkv_rope(const float *input,const float *bias,
    void *q,void *k,void *v,uint32_t count,uint32_t grid_width,void *stream) {
    lie_gpu_launch_grid p{};
    if(!input||!bias||!q||!k||!v||!lie_qwen_vision_image_grid(count,grid_width)||
       !lie_qwen_vision_flat_launch(count,LIE_QWEN_VISION_HIDDEN,&p))return false;
    hipLaunchKernelGGL(QkvRope,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        input,bias,static_cast<Bf16*>(q),static_cast<Bf16*>(k),static_cast<Bf16*>(v),count,grid_width);return true;
}
extern "C" bool lie_hip_qwen_vision_softmax(const float *scores,void *probabilities,
    uint32_t length,uint32_t rows,void *stream) {
    lie_qwen_vision_softmax_plan p{};
    if(!scores||!probabilities||!lie_qwen_vision_softmax_launch(length,rows,&p))return false;
    auto *output=static_cast<Bf16*>(probabilities);
    switch(p.values) {
    case 4:hipLaunchKernelGGL(Softmax<4>,Grid(p.grid),Block(p.grid),0,static_cast<hipStream_t>(stream),scores,output,length);break;
    case 8:hipLaunchKernelGGL(Softmax<8>,Grid(p.grid),Block(p.grid),0,static_cast<hipStream_t>(stream),scores,output,length);break;
    case 16:hipLaunchKernelGGL(Softmax<16>,Grid(p.grid),Block(p.grid),0,static_cast<hipStream_t>(stream),scores,output,length);break;
    case 32:hipLaunchKernelGGL(Softmax<32>,Grid(p.grid),Block(p.grid),0,static_cast<hipStream_t>(stream),scores,output,length);break;
    default:hipLaunchKernelGGL(Softmax<0>,Grid(p.grid),Block(p.grid),0,static_cast<hipStream_t>(stream),scores,output,length);break;
    }
    return true;
}
extern "C" bool lie_hip_qwen_vision_attention_rows(const float *input,void *output,
    uint32_t begin,uint32_t rows,void *stream) {
    lie_gpu_launch_grid p{};
    if(!input||!output||(uint64_t)begin+rows>UINT32_MAX/LIE_QWEN_VISION_HIDDEN||
       !lie_qwen_vision_flat_launch(rows,LIE_QWEN_VISION_HIDDEN,&p))return false;
    hipLaunchKernelGGL(AttentionRows,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        input,static_cast<Bf16*>(output),begin,rows);return true;
}
extern "C" bool lie_hip_qwen_vision_finish(float *output,const float *bias,
    uint32_t size,uint32_t width,void *stream) {
    lie_gpu_launch_grid p{};
    if(!output||!bias||!width||!lie_qwen_vision_flat_launch(size,1,&p))return false;
    hipLaunchKernelGGL(Finish,Grid(p),Block(p),0,static_cast<hipStream_t>(stream),
        output,bias,size,width);return true;
}
