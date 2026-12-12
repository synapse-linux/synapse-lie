/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_ds4_q4_decode.h"
#include "lie/cuda_qwen_bf16_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/cuda_modelopt_prefill8w.h"
#include "lie/cuda_ds4_dense_prefill.h"
#include "lie/gguf.h"
#ifdef LIE_SPARK_HC_N4_COHORT_DIAGNOSTIC
#include "lie/kernel_plan.h"
#include <stdlib.h>
#endif
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
#include "cuda_native_f32_decode.h"
#include "cuda_native_f32_exact_internal.h"
#endif
#ifdef LIE_SPARK_Q8_GDN_PREFILL
#include "cuda_q8_gdn_prefill.h"
#endif
#if LIE_SPARK_Q8_QSA_PREFILL || LIE_SPARK_Q8_QSA_OUTPUT_PREFILL
#include "cuda_spark_q8_qsa_prefill.h"
#endif
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
#include "cuda_hc_f16_subset_internal.h"
#include "cuda_hc_f16_subset_prefill_internal.h"
#endif
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}

uint32_t lie_cuda_qwen4exp_dense_q8_decode_profile(void) {
#ifdef LIE_Q8_K64_DECODE
    return 64u;
#else
    return 32u;
#endif
}
uint32_t lie_cuda_qwen4exp_ds4_dense_prefill_enabled(void) {
#ifdef LIE_DS4_CUBLAS_PREFILL_CANDIDATE
    return 1u;
#else
    return 0u;
#endif
}
static lie_status recorded(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t m,uint32_t n,uint32_t k,uint32_t mode,uint32_t path,
    uint32_t reason,uint32_t rows,uint32_t split,uint32_t f32,lie_status s) {
    if(s==LIE_OK) {
        const uint32_t key[10]={mode,w->type,m,n,k,path,reason,rows,split,f32};
        lie_qwen4exp_profile_record(w->profile,key);
    }
    return s;
}

static int original_fp8_prefill_source(const lie_cuda_qwen4exp_tensor_view *weight,
    uint32_t k,uint32_t n) {
    const lie_qwen4exp_tensor *source=weight?weight->source:NULL;
    const lie_gguf_tensor_info *info=source?source->info:NULL;
    return weight&&weight->owner&&weight->fp8_prefill_budget_bytes&&info&&
        weight->type==LIE_GGUF_Q8_0&&weight->rank==2u&&k%64u==0u&&n>=128u&&
        info->type==LIE_GGUF_Q8_0&&info->rank==2u&&
        info->dimensions[0]==k&&
        info->dimensions[0]<=UINT32_MAX&&info->dimensions[1]<=UINT32_MAX;
}

static lie_status dense_dispatch_policy(const lie_cuda_qwen4exp_tensor_view *weight,
    uint32_t m,uint32_t input_stride,lie_cuda_span x,lie_cuda_span output,
    uint32_t output_f32,void *stream,const lie_cuda_span *guard,
    lie_cuda_span partials,uint32_t mode,lie_error *e,uint32_t enqueue,
    uint32_t q8_k64_decode) {
    if(!weight || !weight->encoded.data || (weight->rank!=1 && weight->rank!=2) || !m || !stream ||
       mode>LIE_CUDA_QMM_PREFILL || output_f32>1 || ((partials.data==NULL)!=(partials.bytes==0u)) || !weight->dimensions[0] ||
       (weight->rank==2 && !weight->dimensions[1]) ||
       weight->dimensions[0]>UINT32_MAX ||
       (weight->rank==2 && weight->dimensions[1]>UINT32_MAX))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp dense projection descriptor");
    const uint32_t k=(uint32_t)weight->dimensions[0];
    const uint32_t n=weight->rank==1?1u:(uint32_t)weight->dimensions[1];
    uint32_t use_q8_k64=q8_k64_decode;
#ifdef LIE_Q8_K64_DECODE
    if(mode==LIE_CUDA_QMM_DECODE&&weight->type==LIE_GGUF_Q8_0)use_q8_k64=1u;
#endif
    if(use_q8_k64&&(mode!=LIE_CUDA_QMM_DECODE||weight->type!=LIE_GGUF_Q8_0))
        return fail(e,LIE_UNSUPPORTED,
            "Explicit K64 decode requires original Q8_0 weights and decode phase");
#ifdef LIE_DS4_CUBLAS_PREFILL_CANDIDATE
    /* Source dense_mm dispatch: T>=32 uses bounded cuBLAS projections. This
     * is a prefill alternative to W8A8, never a change to the decode policy.
     * Guarded Q8 computes in private scratch and publishes only if valid. */
    /* Generic no-loan validation checks operand geometry before workspace
     * binding. Select cuBLAS only for a bound validation or an actual enqueue;
     * enqueue without admitted scratch must still fail, never fall back. */
    if((enqueue||partials.data)&&mode==LIE_CUDA_QMM_PREFILL&&m>=32u&&weight->owner&&
       (!guard||weight->type==LIE_GGUF_Q8_0)&&
       (weight->type==LIE_GGUF_F16||weight->type==LIE_GGUF_Q8_0||
        weight->type==LIE_GGUF_F32||weight->type==LIE_GGUF_BF16)) {
        void *handle=NULL;
        lie_status s=lie_cuda_qwen4exp_weights_dense_prefill_handle(weight->owner,&handle,e);
        if(s!=LIE_OK)return s;
        if(!handle)return fail(e,LIE_BACKEND_FAILED,"Selected DS4 prefill handle was not prepared");
        lie_cuda_ds4_dense_args args={.abi_version=LIE_CUDA_DS4_DENSE_ABI,
            .struct_bytes=sizeof(args),.m=m,.n=n,.k=k,.input_stride=input_stride,
            .weight_type=weight->type,.output_f32=output_f32,
            .stream=stream,.handle=handle,.x=x,.weights=weight->encoded,
            .output=output,.scratch=partials,.guard=guard?*guard:(lie_cuda_span){0}};
        lie_cuda_ds4_dense_sizes sizes;
        s=lie_cuda_ds4_dense_validate(&args,&sizes,e);
        if(s!=LIE_OK||!enqueue)return s;
        s=lie_cuda_ds4_dense_enqueue(&args,e);
        return recorded(weight,m,n,k,mode,
            sizes.kind==LIE_DS4_DENSE_F16_COMPONENTS?LIE_Q4_PATH_F16_DS4_BLAS:
            sizes.kind==LIE_DS4_DENSE_Q8_COMPONENTS?LIE_Q4_PATH_Q8_DS4_BLAS:LIE_Q4_PATH_F32_DS4_BLAS,
            weight->type==LIE_GGUF_Q8_0?LIE_Q4_FP8_DISABLED:LIE_Q4_FP8_NON_Q8,
            0u,1u,output_f32,s);
    }
#endif
    if(weight->type==LIE_GGUF_Q4_0) {
        if(m<=8u) {
            const lie_cuda_ds4_q4_decode_args a={
                .abi_version=LIE_CUDA_DS4_Q4_DECODE_ABI,.struct_bytes=sizeof(a),
                .m=m,.n=n,.k=k,.input_stride=input_stride,.output_f32=output_f32,
                .stream=stream,.x=x,.weights=weight->encoded,.output=output,
                .guard=guard?*guard:(lie_cuda_span){0}};
            lie_cuda_ds4_q4_decode_sizes z;
            lie_status s=lie_cuda_ds4_q4_decode_validate(&a,&z,e);
            if(s!=LIE_OK||!enqueue)return s;
            s=lie_cuda_ds4_q4_decode_enqueue(&a,e);
            return recorded(weight,m,n,k,mode,LIE_Q4_PATH_Q4_DS4,
                LIE_Q4_FP8_NON_Q8,m,1u,output_f32,s);
        }
        if(m<32u||mode!=LIE_CUDA_QMM_PREFILL)
            return fail(e,LIE_UNSUPPORTED,"Q4_0 projection requires up to eight rows or prefill rows >=32");
        lie_cuda_ds4_dense_args a={.abi_version=LIE_CUDA_DS4_DENSE_ABI,
            .struct_bytes=sizeof(a),.m=m,.n=n,.k=k,.input_stride=input_stride,
            .weight_type=LIE_GGUF_Q4_0,.output_f32=output_f32,.stream=stream,
            .x=x,.weights=weight->encoded,.output=output,
            .scratch=partials,.guard=guard?*guard:(lie_cuda_span){0}};
        lie_cuda_ds4_dense_sizes z;
        lie_status s=lie_cuda_ds4_dense_validate_operands(&a,&z,e);
        if(s!=LIE_OK||(!enqueue&&!partials.data))return s;
        s=lie_cuda_qwen4exp_weights_dense_prefill_handle(weight->owner,&a.handle,e);
        if(s!=LIE_OK)return s;
        if(!a.handle)return fail(e,LIE_BACKEND_FAILED,"Q4_0 prefill handle was not admitted");
        s=lie_cuda_ds4_dense_validate(&a,&z,e);
        if(s!=LIE_OK||!enqueue)return s;
        s=lie_cuda_ds4_dense_enqueue(&a,e);
        return recorded(weight,m,n,k,mode,LIE_Q4_PATH_Q4_DS4_BLAS,
            LIE_Q4_FP8_NON_Q8,0u,1u,output_f32,s);
    }
    if(weight->type==LIE_GGUF_Q8_0) {
        uint32_t reason=mode==LIE_CUDA_QMM_DECODE?LIE_Q4_FP8_DECODE:
            !weight->fp8_prefill_budget_bytes?LIE_Q4_FP8_DISABLED:
            guard?LIE_Q4_FP8_GUARDED:
            !original_fp8_prefill_source(weight,k,n)?LIE_Q4_FP8_GEOMETRY:
            LIE_Q4_FP8_SCRATCH;
        /* TensorFold's W8A8 path is an explicit, budgeted prefill candidate.
         * It stages a derivative from the original Q8_0 bytes, uses the
         * phase-local partial loan for int8 activations/scales, and never
         * changes the decode or guarded fallback. */
        if(enqueue&&!guard&&mode==LIE_CUDA_QMM_PREFILL&&
           original_fp8_prefill_source(weight,k,n)&&partials.data) {
            const uint64_t x8_bytes=(uint64_t)m*k;
            const uint64_t scale_bytes=(uint64_t)m*sizeof(float);
            if(x8_bytes<=UINT64_MAX-scale_bytes&&
               x8_bytes+scale_bytes<=partials.bytes&&x8_bytes<=SIZE_MAX) {
                lie_cuda_qwen4exp_fp8_prefill_view fp8={0};
                lie_status staged=lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(
                    weight,stream,&fp8,e);
                if(staged==LIE_OK) {
                    lie_cuda_span x8={partials.data,x8_bytes};
                    lie_cuda_span row_scale={(unsigned char *)partials.data+
                        (size_t)x8_bytes,scale_bytes};
                    lie_status s=lie_cuda_qwen4exp_dense_q8_fp8_prefill_enqueue(weight,m,
                        input_stride,fp8.npad,0u,x,x8,row_scale,fp8.fp8_weights,
                        fp8.group_scales,output,output_f32,stream,e);
                    return recorded(weight,m,n,k,mode,LIE_Q4_PATH_FP8,
                        LIE_Q4_FP8_SELECTED,128u,1u,output_f32,s);
                }
                if(staged!=LIE_RESOURCE_LIMIT&&staged!=LIE_UNSUPPORTED)return staged;
                reason=staged==LIE_RESOURCE_LIMIT?LIE_Q4_FP8_BUDGET:LIE_Q4_FP8_UNSUPPORTED;
                if(e)e->message[0]='\0';
            }
        }
        const lie_cuda_q8_0_mm_args args={
            .abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(args),
            .m=m,.n=n,.k=k,.input_stride=input_stride,.output_f32=output_f32,.mode=mode,
            .stream=stream,.x=x,.weights=weight->encoded,.output=output,
            .partials=partials,
            .packed_codes=mode==LIE_CUDA_QMM_DECODE&&!use_q8_k64?
                weight->packed_q8_codes:(lie_cuda_span){0},
            .packed_scales=mode==LIE_CUDA_QMM_DECODE&&!use_q8_k64?
                weight->packed_q8_scales:(lie_cuda_span){0}
        };
        lie_cuda_q8_0_mm_sizes sizes;
        lie_status s=guard?lie_cuda_q8_0_mm_guard_validate(&args,*guard,&sizes,e):
            lie_cuda_q8_0_mm_validate(&args,&sizes,e);
        if(s!=LIE_OK||!enqueue)return s;
#if LIE_SPARK_Q8_QSA_PREFILL || LIE_SPARK_Q8_QSA_OUTPUT_PREFILL
        const bool qsa_enabled=guard?LIE_SPARK_Q8_QSA_OUTPUT_PREFILL:LIE_SPARK_Q8_QSA_PREFILL;
        const lie_cuda_span codes=weight->packed_q8_codes,scales=weight->packed_q8_scales;
        const lie_cuda_span fault=guard?*guard:(lie_cuda_span){0};
        if(qsa_enabled&&lie_spark_q8_qsa_prefill_selected(&args,codes,scales,fault,lie_cuda_q8_0_pack_layout())) {
            s=lie_spark_q8_qsa_prefill_enqueue(&args,codes,scales,fault,e);
            if(s!=LIE_UNSUPPORTED)return recorded(weight,m,n,k,mode,
                LIE_Q4_PATH_Q8_QSA_PREFILL,LIE_Q4_FP8_DISABLED,128u,1u,output_f32,s);
        }
#endif
        if(guard) {
            s=use_q8_k64?
                lie_cuda_q8_0_mm_k64_decode_guarded_enqueue(&args,*guard,e):
                lie_cuda_q8_0_mm_guarded_enqueue(&args,*guard,e);
        } else {
#ifdef LIE_SPARK_Q8_GDN_PREFILL
            if(mode==LIE_CUDA_QMM_PREFILL&&m==LIE_Q8_GDN_PREFILL_M&&
               lie_cuda_q8_gdn_prefill_shape(n,k)&&input_stride==k&&!output_f32&&
               !((uintptr_t)x.data%16u)&&!((uintptr_t)output.data%16u)) {
                s=lie_cuda_qwen4exp_weights_gdn_prefill(weight->owner,&args,e);
                if(s!=LIE_UNSUPPORTED)return recorded(weight,m,n,k,mode,
                    LIE_Q4_PATH_Q8_GDN_PREFILL,LIE_Q4_FP8_DISABLED,0u,1u,output_f32,s);
            }
#endif
            s=use_q8_k64?lie_cuda_q8_0_mm_k64_decode_enqueue(&args,e):
                lie_cuda_q8_0_mm_enqueue(&args,e);
        }
        uint32_t split=sizes.split_k,rows=sizes.rows_per_cta;
        if(use_q8_k64&&n>=64u) {
            uint64_t bytes=0;uint32_t planned=0;
            if(lie_cuda_q8_0_mm_k64_decode_partial_bytes(m,n,k,&bytes,&planned,NULL)==LIE_OK)
                split=partials.data?planned:(planned>4u?4u:planned);
            rows=partials.data?(m<=16u?16u:m<=32u?32u:64u):16u;
        }
        const uint32_t ds4=use_q8_k64?0u:lie_cuda_q8_0_mm_ds4_decode_selected(&args);
        if(ds4) {rows=m<=2u?m:m<=4u?4u:8u;split=1u;}
        uint32_t path=ds4==8u?LIE_Q4_PATH_Q8_DS4_SPLIT8:
            ds4==4u?LIE_Q4_PATH_Q8_DS4:n<64u?LIE_Q4_PATH_Q8_SCALAR:
            mode==LIE_CUDA_QMM_PREFILL?LIE_Q4_PATH_Q8_PREFILL:
            args.packed_codes.data?LIE_Q4_PATH_Q8_PACKED_K32:
            (use_q8_k64||(!args.packed_codes.data&&!partials.data&&sizes.split_k>1u))?
                LIE_Q4_PATH_Q8_K64:LIE_Q4_PATH_Q8_K32;
#ifdef LIE_DS4_PACKED_Q8_CANDIDATE
        if(ds4&&args.packed_codes.data)
            path=ds4==8u?LIE_Q4_PATH_Q8_DS4_PACKED_SPLIT8:LIE_Q4_PATH_Q8_DS4_PACKED;
#endif
        return recorded(weight,m,n,k,mode,path,reason,rows,split,output_f32,s);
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
        if(s!=LIE_OK||!enqueue)return s;
        s=lie_cuda_qwen_bf16_mm_enqueue(&args,e);
        return recorded(weight,m,n,k,mode,LIE_Q4_PATH_BF16,LIE_Q4_FP8_NON_Q8,
            0u,args.split_k,output_f32,s);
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
        if(s!=LIE_OK||!enqueue)return s;
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
        /* Router logits and joined GDN rates have distinct output contracts.
         * Only the two measured single-row decode cases use the exact view. */
        if(mode==LIE_CUDA_QMM_DECODE&&lie_native_f32_decode_shape(&args)&&
           ((n==512u&&output_f32==1u)||(n==96u&&output_f32==0u))&&
           weight->owner&&weight->source) {
            lie_cuda_span compact={0};
            s=lie_cuda_qwen4exp_weights_native_f32_exact(weight,&compact,e);
            if(s!=LIE_OK)return s;
            if(compact.data) {
                s=lie_cuda_native_f32_exact_enqueue(&args,compact,e);
                return recorded(weight,m,n,k,mode,LIE_Q4_PATH_NATIVE_F32_EXACT_BF16_DECODE,
                    LIE_Q4_FP8_NON_Q8,1u,1u,output_f32,s);
            }
        }
#endif
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
        if(mode==LIE_CUDA_QMM_PREFILL&&lie_hc_f16_subset_prefill_shape(&args,&sizes)&&
           weight->owner&&weight->source) {
            uint32_t certified=0;
            s=lie_cuda_qwen4exp_weights_hc_f16_subset(weight,&certified,e);
            if(s!=LIE_OK)return s;
            if(certified) {
                s=lie_cuda_hc_f16_subset_prefill_enqueue(&args,e);
                return recorded(weight,m,n,k,mode,LIE_Q4_PATH_HC_F16_SUBSET_PREFILL,
                    LIE_Q4_FP8_NON_Q8,128u,2u,output_f32,s);
            }
        }
#endif
#ifdef LIE_SPARK_HC_INJECT_INPUT_REUSE
        if(mode==LIE_CUDA_QMM_PREFILL&&m==2048u&&n==4u&&k==10240u&&
           weight->type==LIE_GGUF_F16&&output_f32==1u) {
            s=lie_cuda_qwen4exp_scalar_mm_n4_input_reuse_enqueue(&args,e);
            return recorded(weight,m,n,k,mode,LIE_Q4_PATH_F16_HC_INPUT_REUSE_PREFILL,
                LIE_Q4_FP8_NON_Q8,4u,1u,output_f32,s);
        }
#endif
#ifdef LIE_DS4_NATIVE_TF32_CANDIDATE
        if(mode==LIE_CUDA_QMM_PREFILL) {
            s=lie_cuda_qwen4exp_scalar_mm_ds4_prefill_enqueue(&args,e);
            return recorded(weight,m,n,k,mode,weight->type==LIE_GGUF_F16?
                LIE_Q4_PATH_F16_DS4_TC:LIE_Q4_PATH_F32_DS4_TC,
                LIE_Q4_FP8_NON_Q8,16u,1u,output_f32,s);
        }
#endif
#ifdef LIE_SPARK_HC_N4_COHORT_DIAGNOSTIC
        if(mode==LIE_CUDA_QMM_DECODE&&m>=2u&&m<=8u&&n==4u&&k==10240u&&
           weight->type==LIE_GGUF_F16&&output_f32==1u&&
           lie_kernel_variant_enabled(false,getenv("LIE_DIAG_SPARK_HC_N4_COHORT"))) {
            s=lie_cuda_qwen4exp_scalar_mm_n4_rowcta_decode_enqueue(&args,e);
            return recorded(weight,m,n,k,mode,LIE_Q4_PATH_F16_HC_COHORT_DECODE,
                LIE_Q4_FP8_NON_Q8,1u,1u,output_f32,s);
        }
#endif
        const int ds4_native=mode==LIE_CUDA_QMM_DECODE&&m<=8u&&n>4u;
        s=ds4_native?lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(&args,e):
            mode==LIE_CUDA_QMM_DECODE&&m==1u&&n==4u&&k==10240u&&
            weight->type==LIE_GGUF_F16&&output_f32?
            lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue(&args,e):
            lie_cuda_qwen4exp_scalar_mm_enqueue(&args,e);
        return recorded(weight,m,n,k,mode,ds4_native?
            (weight->type==LIE_GGUF_F16?LIE_Q4_PATH_F16_DS4:LIE_Q4_PATH_F32_DS4):
            weight->type==LIE_GGUF_F16?LIE_Q4_PATH_F16:LIE_Q4_PATH_F32,LIE_Q4_FP8_NON_Q8,
            ds4_native?(m<=2u?m:m<=4u?4u:8u):sizes.block_m,
            ds4_native?1u:sizes.split_k,output_f32,s);
    }
    return fail(e,LIE_UNSUPPORTED,
        "Qwen4Exp dense projection source type has no CUDA operator");
}

static lie_status dense_dispatch(const lie_cuda_qwen4exp_tensor_view *weight,
    uint32_t m,uint32_t input_stride,lie_cuda_span x,lie_cuda_span output,
    uint32_t output_f32,void *stream,const lie_cuda_span *guard,
    lie_cuda_span partials,uint32_t mode,lie_error *e,uint32_t enqueue) {
    return dense_dispatch_policy(weight,m,input_stride,x,output,output_f32,stream,
        guard,partials,mode,e,enqueue,0u);
}

lie_status lie_cuda_qwen4exp_dense_mm_k64_decode_enqueue_with_partials(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span partials,lie_error *e) {
    return dense_dispatch_policy(weight,m,input_stride,x,output,output_f32,stream,
        NULL,partials,LIE_CUDA_QMM_DECODE,e,1u,1u);
}

lie_status lie_cuda_qwen4exp_dense_mm_k64_decode_guarded_enqueue_with_partials(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t output_f32,void *stream,
    lie_cuda_span upstream_status,lie_cuda_span partials,lie_error *e) {
    return dense_dispatch_policy(weight,m,input_stride,x,output,output_f32,stream,
        &upstream_status,partials,LIE_CUDA_QMM_DECODE,e,1u,1u);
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

static lie_status q8_fp8_prefill_policy(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    uint32_t npad,uint32_t tile,lie_cuda_span x,lie_cuda_span x8,
    lie_cuda_span row_scale,lie_cuda_span fp8_weights,lie_cuda_span group_scales,
    lie_cuda_span output,uint32_t output_f32,void *stream,lie_error *e,
    uint32_t enqueue) {
    if(!weight || !weight->encoded.data || weight->type!=LIE_GGUF_Q8_0 ||
       weight->rank!=2u || weight->dimensions[0]>UINT32_MAX ||
       weight->dimensions[1]>UINT32_MAX)
        return fail(e,LIE_UNSUPPORTED,
            "W8A8 prefill requires an original rank-two Q8_0 matrix");
    const uint32_t k=(uint32_t)weight->dimensions[0];
    const uint32_t n=(uint32_t)weight->dimensions[1];
    const uint64_t blocks=k/32u;
    if(!k || !n || input_stride<k || output_f32>1u ||
       (blocks && (uint64_t)n>UINT64_MAX/34u/blocks) ||
       (uint64_t)n*blocks*34u>weight->encoded.bytes)
        return fail(e,LIE_INVALID,"Invalid Q8_0 W8A8 prefill weight or input extent");
    const lie_cuda_modelopt_quantize8_args quant={
        .abi_version=1u,.struct_bytes=sizeof(quant),.m=m,.k=k,
        .input_stride=input_stride,.stream=stream,.input=x,.x8=x8,
        .row_scale=row_scale};
    const lie_cuda_modelopt_prefill8w_args mm={
        .abi_version=1u,.struct_bytes=sizeof(mm),.m=m,.n=n,.k=k,
        .npad=npad,.group=64u,.tile=tile,.l64=0u,.f32=output_f32,
        .stream=stream,.x8=x8,.row_scale=row_scale,.weight=fp8_weights,
        .group_scale=group_scales,.output=output};
    lie_cuda_modelopt_quantize8_sizes qz;
    lie_status s=lie_cuda_modelopt_quantize8_validate(&quant,&qz,e);
    if(s!=LIE_OK)return s;
    lie_cuda_modelopt_prefill8w_sizes mz;
    s=lie_cuda_modelopt_prefill8w_validate(&mm,&mz,e);
    if(s!=LIE_OK)return s;
    if(!enqueue)return LIE_OK;
    s=lie_cuda_modelopt_quantize8_enqueue(&quant,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_modelopt_prefill8w_enqueue(&mm,e);
}

lie_status lie_cuda_qwen4exp_dense_q8_fp8_prefill_validate(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    uint32_t npad,uint32_t tile,lie_cuda_span x,lie_cuda_span x8,
    lie_cuda_span row_scale,lie_cuda_span fp8_weights,lie_cuda_span group_scales,
    lie_cuda_span output,uint32_t output_f32,void *stream,lie_error *e) {
    return q8_fp8_prefill_policy(weight,m,input_stride,npad,tile,x,x8,row_scale,
        fp8_weights,group_scales,output,output_f32,stream,e,0u);
}

lie_status lie_cuda_qwen4exp_dense_q8_fp8_prefill_enqueue(
    const lie_cuda_qwen4exp_tensor_view *weight,uint32_t m,uint32_t input_stride,
    uint32_t npad,uint32_t tile,lie_cuda_span x,lie_cuda_span x8,
    lie_cuda_span row_scale,lie_cuda_span fp8_weights,lie_cuda_span group_scales,
    lie_cuda_span output,uint32_t output_f32,void *stream,lie_error *e) {
    return q8_fp8_prefill_policy(weight,m,input_stride,npad,tile,x,x8,row_scale,
        fp8_weights,group_scales,output,output_f32,stream,e,1u);
}
