/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_launch.h"
#include <stddef.h>
#include <stdint.h>
bool lie_qwen_vision_image_grid(uint32_t count,uint32_t grid_width) {
    return grid_width>=2 && !(grid_width&1u) && count && !(count%grid_width) &&
        count/grid_width>=2 && !((count/grid_width)&1u) && count<=65536;
}
bool lie_qwen_vision_flat_launch(uint32_t count,uint32_t width,lie_gpu_launch_grid *out) {
    const uint64_t size=(uint64_t)count*width;
    if(!out||!count||!width||size>UINT32_MAX-(LIE_QWEN_VISION_THREADS-1u))return false;
    *out=(lie_gpu_launch_grid){(uint32_t)((size+255u)/256u),1,1,256};return true;
}
bool lie_qwen_vision_norm_launch(uint32_t rows,uint32_t width,lie_gpu_launch_grid *out) {
    if(!out||!rows||!width||(uint64_t)rows*width>UINT32_MAX)return false;
    *out=(lie_gpu_launch_grid){rows,1,1,256};return true;
}
bool lie_qwen_vision_softmax_launch(uint32_t length,uint32_t rows,
    lie_qwen_vision_softmax_plan *out) {
    if(!out||!length||!rows||rows>length||
       (uint64_t)rows*LIE_QWEN_VISION_KERNEL_HEADS>UINT32_MAX/length)return false;
    const uint32_t values=length<=1024?4:length<=2048?8:length<=4096?16:length<=8192?32:0;
    *out=(lie_qwen_vision_softmax_plan){
        {LIE_QWEN_VISION_KERNEL_HEADS*rows,1,1,256},values};return true;
}
