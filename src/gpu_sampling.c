/* SPDX-License-Identifier: MIT */
/* Launch policy derived from independently fetched Gufo a38917ab (MIT).
 * GPU arithmetic/reduction bodies remain unchanged in the owned HIP module. */
#include "lie/gpu_sampling.h"
#include <math.h>
#include <string.h>
static bool vocab_ok(size_t n){return n&&n<=UINT32_MAX&&n<=SIZE_MAX/sizeof(float);}
static uint32_t blocks(size_t n){return (uint32_t)(1+(n-1)/256);}
static bool unit(double x){return isfinite(x)&&x>=0&&x<1;}
bool lie_gpu_sampling_argmax_plan_make(size_t rows,size_t vocabulary,
    size_t scratch_floats,lie_gpu_sampling_plan *out) {
    if(!out)return false;
    lie_gpu_sampling_plan p={0};
    if(!rows||!vocabulary){*out=p;return true;}
    if(!vocab_ok(vocabulary)||rows>UINT32_MAX||
       rows>SIZE_MAX/sizeof(float)/vocabulary||scratch_floats>SIZE_MAX/sizeof(float))return false;
    p.route=LIE_GPU_SAMPLE_ARGMAX;
    p.partials=1+(vocabulary-1)/4096;
    p.tiled_argmax=p.partials>1&&rows<=scratch_floats/(2*p.partials);
    if(p.tiled_argmax){
        p.first=(lie_gpu_launch_grid){(uint32_t)p.partials,(uint32_t)rows,1,256};
        p.finish=(lie_gpu_launch_grid){(uint32_t)rows,1,1,256};
        p.scratch_indices_offset=rows*p.partials;
    }else p.first=(lie_gpu_launch_grid){(uint32_t)rows,1,1,256};
    *out=p;return true;
}
bool lie_gpu_sampling_sort_plan_make(size_t vocabulary,lie_gpu_sampling_plan *out){
    if(!out||!vocab_ok(vocabulary))return false;
    lie_gpu_sampling_plan p={.route=LIE_GPU_SAMPLE_SORTED,
        .prepare={blocks(vocabulary),1,1,256},.prepare_logits=true,.needs_ordering=true};
    *out=p;return true;
}
bool lie_gpu_sampling_plan_make(size_t vocabulary,
    const lie_gpu_sampling_parameters *a,size_t count,size_t capacity,
    bool speculative,size_t drafts,float probability,double accept,double residual,
    lie_gpu_sampling_plan *out) {
    if(!out||!a||!vocab_ok(vocabulary)||count>capacity||
       count>SIZE_MAX/sizeof(lie_sampling_penalty)||count>UINT32_MAX)return false;
    if(speculative){
        if(!unit(accept)||!unit(residual)||!drafts||drafts>capacity||drafts>UINT32_MAX||
           drafts>SIZE_MAX/sizeof(uint32_t)||drafts>SIZE_MAX/sizeof(float)||
           !isfinite(probability)||probability<=0||a->temperature<=0||
           (a->top_k==1&&a->min_keep<=1))return false;
    }else if(!unit(a->uniform))return false;
    lie_gpu_sampling_plan p={0};
    p.apply_penalties=count>0;
    p.needs_ordering=a->top_k>0||a->top_p<1.0f||(a->min_p>0&&a->min_keep>1);
    p.prepare_logits=p.apply_penalties||p.needs_ordering;
    if(p.prepare_logits)p.prepare=(lie_gpu_launch_grid){blocks(vocabulary),1,1,256};
    if(count)p.penalties=(lie_gpu_launch_grid){blocks(count),1,1,256};
    p.first=(lie_gpu_launch_grid){1,1,1,256};
    if(!speculative&&(a->temperature<=0||(a->top_k==1&&a->min_keep<=1)))
        p.route=LIE_GPU_SAMPLE_ARGMAX;
    else if(p.needs_ordering)p.route=LIE_GPU_SAMPLE_SORTED;
    else if(speculative&&vocabulary>=16384&&vocabulary<=256*4096u){
        p.route=LIE_GPU_SAMPLE_SEGMENTED;p.first=(lie_gpu_launch_grid){256,1,1,128};
        p.finish=(lie_gpu_launch_grid){1,1,1,256};
        p.shared_bytes=((vocabulary+255)/256)*sizeof(float);
    }else p.route=LIE_GPU_SAMPLE_LINEAR;
    if(speculative)p.scatter=(lie_gpu_launch_grid){blocks(drafts),1,1,256};
    *out=p;return true;
}
bool lie_gpu_sampling_workspace_bytes(size_t vocabulary,size_t capacity,
    size_t sort_bytes,size_t *out){
    if(!out)return false;
    if(!vocabulary){*out=0;return true;}
    const size_t each=sizeof(lie_sampling_penalty)+sizeof(uint32_t)+sizeof(float);
    if(vocabulary>SIZE_MAX/(2*(sizeof(float)+sizeof(uint32_t)))||capacity>SIZE_MAX/each)return false;
    size_t a=2*vocabulary*(sizeof(float)+sizeof(uint32_t)),b=capacity*each;
    if(a>SIZE_MAX-b)return false;
    a+=b;
    if(a>SIZE_MAX-sizeof(uint32_t))return false;
    a+=sizeof(uint32_t);
    if(a>SIZE_MAX-sort_bytes)return false;
    *out=a+sort_bytes;return true;
}
