/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen_bf16_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}

static lie_status dense_dispatch(const lie_cuda_qwen4exp_tensor_view *weight,
    uint32_t m,uint32_t input_stride,lie_cuda_span x,lie_cuda_span output,
    uint32_t output_f32,void *stream,const lie_cuda_span *guard,
    lie_cuda_span partials,uint32_t mode,lie_error *e,uint32_t enqueue) {
    if(!weight || !weight->encoded.data || (weight->rank!=1 && weight->rank!=2) || !m || !stream ||
       mode>LIE_CUDA_QMM_PREFILL || output_f32>1 || ((partials.data==NULL)!=(partials.bytes==0u)) || !weight->dimensions[0] ||
       (weight->rank==2 && !weight->dimensions[1]) ||
       weight->dimensions[0]>UINT32_MAX ||
       (weight->rank==2 && weight->dimensions[1]>UINT32_MAX))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp dense projection descriptor");
    const uint32_t k=(uint32_t)weight->dimensions[0];
    const uint32_t n=weight->rank==1?1u:(uint32_t)weight->dimensions[1];
    if(weight->type==LIE_GGUF_Q8_0) {
        const lie_cuda_q8_0_mm_args args={
            .abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(args),
            .m=m,.n=n,.k=k,.input_stride=input_stride,.output_f32=output_f32,.mode=mode,
            .stream=stream,.x=x,.weights=weight->encoded,.output=output,
            .partials=partials
        };
        lie_cuda_q8_0_mm_sizes sizes;
        if(guard) {
            lie_status s=lie_cuda_q8_0_mm_guard_validate(&args,*guard,&sizes,e);
            return s!=LIE_OK||!enqueue?s:lie_cuda_q8_0_mm_guarded_enqueue(&args,*guard,e);
        }
        lie_status s=lie_cuda_q8_0_mm_validate(&args,&sizes,e);
        return s!=LIE_OK || !enqueue?s:lie_cuda_q8_0_mm_enqueue(&args,e);
    }
    if(guard)return fail(e,LIE_UNSUPPORTED,
        "Guarded Qwen4Exp dense projection currently requires original Q8_0 weights");
    if(weight->type==LIE_GGUF_BF16) {
        lie_cuda_qwen_bf16_mm_args args={
            .abi_version=LIE_CUDA_QWEN_BF16_MM_ABI,.struct_bytes=sizeof(args),
            .m=m,.n=n,.k=k,.input_stride=input_stride,.split_k=1,
            .output_f32=output_f32,.stream=stream,.x=x,
            .weights=weight->encoded,.output=output
        };
        lie_cuda_qwen_bf16_mm_sizes sizes;
        if(partials.data) {
            args.split_k=0u;
            lie_status s=lie_cuda_qwen_bf16_mm_plan(&args,&sizes,e);
            if(s!=LIE_OK)return s;
            args.split_k=sizes.split_k;
            if(sizes.partial_bytes)args.partials=partials;
        }
        lie_status s=lie_cuda_qwen_bf16_mm_validate(&args,&sizes,e);
        return s!=LIE_OK || !enqueue?s:lie_cuda_qwen_bf16_mm_enqueue(&args,e);
    }
    if(weight->type==LIE_GGUF_F16 || weight->type==LIE_GGUF_F32) {
        const lie_cuda_qwen4exp_scalar_mm_args args={
            .abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,.struct_bytes=sizeof(args),
            .m=m,.n=n,.k=k,.input_stride=input_stride,.weight_type=weight->type,
            .output_f32=output_f32,.stream=stream,.x=x,
            .weights=weight->encoded,.output=output,.partials=partials
        };
        lie_cuda_qwen4exp_scalar_mm_sizes sizes;
        lie_status s=lie_cuda_qwen4exp_scalar_mm_validate(&args,&sizes,e);
        return s!=LIE_OK || !enqueue?s:lie_cuda_qwen4exp_scalar_mm_enqueue(&args,e);
    }
    return fail(e,LIE_UNSUPPORTED,
        "Qwen4Exp dense projection source type has no CUDA operator");
}

lie_status lie_cuda_qwen4exp_dense_mm_enqueue(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,NULL,
        (lie_cuda_span){0},m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,1);
}

lie_status lie_cuda_qwen4exp_dense_mm_validate(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,NULL,
        (lie_cuda_span){0},m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,0);
}

lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,NULL,
        partials,m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,1);
}

lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,NULL,
        partials,m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,0);
}

lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span guard,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,&guard,
        (lie_cuda_span){0},m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,1);
}

lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span guard,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,&guard,
        (lie_cuda_span){0},m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,0);
}

lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span guard,lie_cuda_span partials,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,&guard,
        partials,m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,1);
}

lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span guard,lie_cuda_span partials,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,&guard,
        partials,m>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,e,0);
}

lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,NULL,
        partials,mode,e,1);
}

lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,NULL,
        partials,mode,e,0);
}

lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span guard,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,&guard,
        partials,mode,e,1);
}

lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span guard,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    return dense_dispatch(weight,m,input_stride,x,output,output_f32,stream,&guard,
        partials,mode,e,0);
}
