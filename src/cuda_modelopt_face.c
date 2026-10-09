/* SPDX-License-Identifier: MIT */
/* C17 operation order for pinned linear.py::Concat and weights.py::face. */
#include "lie/cuda_modelopt_face.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
lie_status lie_cuda_modelopt_mx_fold_validate(const lie_cuda_modelopt_mx_fold_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->stream || !a->scale_bytes || a->scale_bytes>(uint64_t)INT_MAX*256 ||
       !span(a->scale,a->scale_bytes,16) || !span(a->scratch,4,4) ||
       overlap(a->scale,a->scale_bytes,a->scratch,4))
        return fail(e,"Invalid MXFP8 prompt exponent predicate spans or stream");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_column_copy_validate(const lie_cuda_modelopt_column_copy_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->m || !a->total_n || !a->run_n || a->m>1048576 ||
       a->total_n>1048576 || a->run_n>a->total_n ||
       a->column>a->total_n-a->run_n || !a->stream ||
       (uint64_t)a->m*a->run_n>UINT32_MAX*256ull)
        return fail(e,"Invalid ModelOpt column copy geometry or stream");
    uint64_t source=(uint64_t)a->m*a->run_n*2;
    uint64_t output=((uint64_t)(a->m-1)*a->total_n+a->column+a->run_n)*2;
    if(!span(a->source,source,2) || !span(a->output,output,2) ||
       overlap(a->source,source,a->output,output))
        return fail(e,"Invalid ModelOpt column copy GPU spans");
    return LIE_OK;
}
static lie_status run_plan(const lie_cuda_modelopt_face_args *a,
                           const lie_cuda_qwen_modelopt_face_run *run,
                           lie_cuda_span output,lie_cuda_span partials,
                           uint64_t *part,lie_error *e) {
    if(a->prefill_fp8 &&
       (run->kind==LIE_QWEN_DENSE_MXFP8 || run->kind==LIE_QWEN_DENSE_FP8_BLOCK)) {
        lie_cuda_modelopt_prefill8w_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
            .m=a->m,.n=run->rows,.k=run->columns,.npad=run->padded_rows,
            .group=run->kind==LIE_QWEN_DENSE_MXFP8?32:64,
            .l64=run->kind==LIE_QWEN_DENSE_MXFP8,.stream=a->stream,
            .x8=a->fp8_x,.row_scale=a->fp8_row_scale,
            .weight=run->weight,.group_scale=run->prefill_groups,
            .output=output};
        lie_cuda_modelopt_prefill8w_sizes z;
        lie_status s=lie_cuda_modelopt_prefill8w_plan(&mm,&z,e);
        if(s==LIE_OK)*part=0;
        return s;
    }
    if(run->kind==LIE_QWEN_DENSE_PLAIN) {
        lie_cuda_qwen_bf16_mm_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
            .m=a->m,.n=run->rows,.k=run->columns,.input_stride=a->x_stride,
            .stream=a->stream,.x=a->x,.weights=run->weight,
            .output=output,.partials=partials};
        lie_cuda_qwen_bf16_mm_sizes z;
        lie_status s=lie_cuda_qwen_bf16_mm_plan(&mm,&z,e);if(s!=LIE_OK)return s;
        *part=z.partial_bytes;return LIE_OK;
    }
    if(run->kind==LIE_QWEN_DENSE_MXFP8 || run->kind==LIE_QWEN_DENSE_FP8_BLOCK) {
        if(a->prefill && run->kind==LIE_QWEN_DENSE_MXFP8) {
            if(!run->mx_prompt_fold || run->mx_prompt_fold>2)
                return fail(e,"MXFP8 first-prompt exponent predicate has not been resolved");
            if(run->mx_prompt_fold==1) {
                lie_cuda_nvfp4_prompt_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
                    .mode=LIE_CUDA_PROMPT_MXFP8,.tile=4,.m=a->m,.n=run->rows,
                    .k=run->columns,.npad=run->padded_rows,.x_stride=a->x_stride,
                    .scale=1.0,.stream=a->stream,.x=a->x,.weight=run->weight,
                    .block_scale=run->scale,.output=output};
                lie_cuda_nvfp4_prompt_sizes z;
                lie_status s=lie_cuda_nvfp4_prompt_plan(&mm,&z,e);if(s!=LIE_OK)return s;
                *part=0;return LIE_OK;
            }
        }
        lie_cuda_nvfp4_qmmf_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
            .mode=run->kind==LIE_QWEN_DENSE_MXFP8?LIE_CUDA_QMMF_MXFP8:LIE_CUDA_QMMF_FP8G,
            .m=a->m,.n=run->rows,.k=run->columns,.npad=run->padded_rows,
            .x_stride=a->x_stride,.compute_major=a->compute_major,
            .scale=1.0,.stream=a->stream,.x=a->x,.weight=run->weight,
            .block_scale=run->scale,.output=output,.partials=partials};
        lie_cuda_nvfp4_qmmf_sizes z;
        lie_status s=lie_cuda_nvfp4_qmmf_plan(&mm,&z,e);if(s!=LIE_OK)return s;
        *part=z.partial_bytes;return LIE_OK;
    }
    return fail(e,"Unknown ModelOpt shared face run kind");
}
lie_status lie_cuda_modelopt_face_plan(const lie_cuda_modelopt_face_args *a,
                                       lie_cuda_modelopt_face_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_MODELOPT_FACE_ABI || a->struct_bytes!=sizeof(*a) ||
       !a->face || !a->m || a->m>1048576 ||
       !a->face->count || a->face->count>LIE_QWEN_DENSE_FACE_PART_LIMIT ||
       !a->face->rows || a->face->rows>1048576 ||
       !a->face->columns || a->face->columns>1048576 ||
       a->x_stride<a->face->columns || a->x_stride>1048576 ||
       a->compute_major<8 || a->prefill>1 || a->prefill_fp8>1 ||
       a->face->force_lane>1 || (a->face->force_lane && a->prefill_fp8) ||
       (a->prefill_fp8 && !a->prefill))
        return fail(e,"Invalid ModelOpt shared face geometry");
    uint64_t row=0,max_rows=0,max_part=0;
    uint32_t needs_fp8=0;
    for(uint32_t i=0;i<a->face->count;++i) {
        const lie_cuda_qwen_modelopt_face_run *r=&a->face->run[i];
        if(!r->rows || r->columns!=a->face->columns || r->row_offset!=row ||
           r->rows>a->face->rows-row ||
           (r->kind==LIE_QWEN_DENSE_PLAIN && r->padded_rows!=r->rows))
            return fail(e,"ModelOpt face run order or shape differs from binding");
        row+=r->rows;if(max_rows<r->rows)max_rows=r->rows;
        needs_fp8|=a->prefill_fp8 && r->kind!=LIE_QWEN_DENSE_PLAIN;
        uint64_t part=0;
        lie_status s=run_plan(a,r,(lie_cuda_span){0},(lie_cuda_span){0},&part,e);
        if(s!=LIE_OK)return s;
        if(max_part<part)max_part=part;
    }
    if(row!=a->face->rows)return fail(e,"ModelOpt shared face runs omit rows");
    uint64_t x=((uint64_t)(a->m-1)*a->x_stride+a->face->columns)*2;
    uint64_t output=(uint64_t)a->m*a->face->rows*2;
    uint64_t temp=a->face->count>1?(uint64_t)a->m*max_rows*2:0;
    if(x>SIZE_MAX || output>SIZE_MAX || temp>SIZE_MAX || max_part>SIZE_MAX)
        return fail(e,"ModelOpt shared face exceeds address space");
    const uint64_t x8=needs_fp8?(uint64_t)a->m*a->face->columns:0;
    const uint64_t row_scale=needs_fp8?(uint64_t)a->m*4:0;
    if(x8>SIZE_MAX || row_scale>SIZE_MAX)
        return fail(e,"ModelOpt FP8 prompt work exceeds address space");
    *out=(lie_cuda_modelopt_face_sizes){x,output,temp,max_part,x8,row_scale};return LIE_OK;
}
lie_status lie_cuda_modelopt_face_validate(const lie_cuda_modelopt_face_args *a,
                                           lie_cuda_modelopt_face_sizes *out,lie_error *e) {
    lie_cuda_modelopt_face_sizes z;
    lie_status s=lie_cuda_modelopt_face_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->x,z.x_bytes,2) ||
       !span(a->output,z.output_bytes,2) ||
       (z.temporary_bytes && !span(a->temporary,z.temporary_bytes,2)) ||
       (z.partial_bytes && !span(a->partials,z.partial_bytes,4)) ||
       (z.fp8_x_bytes && !span(a->fp8_x,z.fp8_x_bytes,16)) ||
       (z.fp8_row_scale_bytes && !span(a->fp8_row_scale,z.fp8_row_scale_bytes,4)))
        return fail(e,"Invalid ModelOpt shared face GPU spans or stream");
    if(overlap(a->x,z.x_bytes,a->output,z.output_bytes) ||
       overlap(a->x,z.x_bytes,a->temporary,z.temporary_bytes) ||
       overlap(a->x,z.x_bytes,a->partials,z.partial_bytes) ||
       overlap(a->output,z.output_bytes,a->temporary,z.temporary_bytes) ||
       overlap(a->output,z.output_bytes,a->partials,z.partial_bytes) ||
       overlap(a->temporary,z.temporary_bytes,a->partials,z.partial_bytes) ||
       overlap(a->fp8_x,z.fp8_x_bytes,a->x,z.x_bytes) ||
       overlap(a->fp8_x,z.fp8_x_bytes,a->output,z.output_bytes) ||
       overlap(a->fp8_x,z.fp8_x_bytes,a->temporary,z.temporary_bytes) ||
       overlap(a->fp8_x,z.fp8_x_bytes,a->partials,z.partial_bytes) ||
       overlap(a->fp8_row_scale,z.fp8_row_scale_bytes,a->x,z.x_bytes) ||
       overlap(a->fp8_row_scale,z.fp8_row_scale_bytes,a->output,z.output_bytes) ||
       overlap(a->fp8_row_scale,z.fp8_row_scale_bytes,a->temporary,z.temporary_bytes) ||
       overlap(a->fp8_row_scale,z.fp8_row_scale_bytes,a->partials,z.partial_bytes) ||
       overlap(a->fp8_x,z.fp8_x_bytes,a->fp8_row_scale,z.fp8_row_scale_bytes))
        return fail(e,"ModelOpt shared face workspaces overlap");
    for(uint32_t i=0;i<a->face->count;++i) {
        const lie_cuda_qwen_modelopt_face_run *r=&a->face->run[i];
        uint64_t wbytes=(uint64_t)r->padded_rows*r->columns*
            (r->kind==LIE_QWEN_DENSE_PLAIN?2:1);
        uint64_t sbytes=r->kind==LIE_QWEN_DENSE_MXFP8?
            (uint64_t)r->padded_rows*r->columns/32:
            r->kind==LIE_QWEN_DENSE_FP8_BLOCK?
            (uint64_t)r->padded_rows*r->columns/64*4:0;
        if(!span(r->weight,wbytes,r->kind==LIE_QWEN_DENSE_PLAIN?2:16) ||
           (sbytes && !span(r->scale,sbytes,16)) ||
           overlap(r->weight,wbytes,a->output,z.output_bytes) ||
           overlap(r->weight,wbytes,a->temporary,z.temporary_bytes) ||
           overlap(r->weight,wbytes,a->partials,z.partial_bytes) ||
           (sbytes && (overlap(r->scale,sbytes,a->output,z.output_bytes) ||
               overlap(r->scale,sbytes,a->temporary,z.temporary_bytes) ||
               overlap(r->scale,sbytes,a->partials,z.partial_bytes))))
            return fail(e,"Invalid ModelOpt shared face weight loans");
        if(a->prefill_fp8 && r->kind!=LIE_QWEN_DENSE_PLAIN) {
            lie_cuda_modelopt_prefill8w_args mm={.abi_version=1,
                .struct_bytes=sizeof(mm),.m=a->m,.n=r->rows,.k=r->columns,
                .npad=r->padded_rows,
                .group=r->kind==LIE_QWEN_DENSE_MXFP8?32:64,
                .l64=r->kind==LIE_QWEN_DENSE_MXFP8,.stream=a->stream,
                .x8=a->fp8_x,.row_scale=a->fp8_row_scale,
                .weight=r->weight,.group_scale=r->prefill_groups,
                .output=a->face->count==1?a->output:a->temporary};
            lie_cuda_modelopt_prefill8w_sizes mm_sizes;
            s=lie_cuda_modelopt_prefill8w_validate(&mm,&mm_sizes,e);
            if(s!=LIE_OK)return s;
        }
    }
    *out=z;return LIE_OK;
}
static lie_status run_enqueue(const lie_cuda_modelopt_face_args *a,
                              const lie_cuda_qwen_modelopt_face_run *run,
                              lie_cuda_span output,lie_error *e) {
    uint64_t part=0;lie_status s=run_plan(a,run,output,a->partials,&part,e);
    if(s!=LIE_OK)return s;
    lie_cuda_span partials=part?a->partials:(lie_cuda_span){0};
    if(run->kind==LIE_QWEN_DENSE_PLAIN) {
        lie_cuda_qwen_bf16_mm_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
            .m=a->m,.n=run->rows,.k=run->columns,.input_stride=a->x_stride,
            .stream=a->stream,.x=a->x,.weights=run->weight,
            .output=output,.partials=partials};
        return lie_cuda_qwen_bf16_mm_enqueue(&mm,e);
    }
    if(a->prefill_fp8) {
        lie_cuda_modelopt_prefill8w_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
            .m=a->m,.n=run->rows,.k=run->columns,.npad=run->padded_rows,
            .group=run->kind==LIE_QWEN_DENSE_MXFP8?32:64,
            .l64=run->kind==LIE_QWEN_DENSE_MXFP8,.stream=a->stream,
            .x8=a->fp8_x,.row_scale=a->fp8_row_scale,
            .weight=run->weight,.group_scale=run->prefill_groups,
            .output=output};
        return lie_cuda_modelopt_prefill8w_enqueue(&mm,e);
    }
    if(a->prefill && run->kind==LIE_QWEN_DENSE_MXFP8 && run->mx_prompt_fold==1) {
        lie_cuda_nvfp4_prompt_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
            .mode=LIE_CUDA_PROMPT_MXFP8,.tile=4,.m=a->m,.n=run->rows,
            .k=run->columns,.npad=run->padded_rows,.x_stride=a->x_stride,
            .scale=1.0,.stream=a->stream,.x=a->x,.weight=run->weight,
            .block_scale=run->scale,.output=output};
        return lie_cuda_nvfp4_prompt_enqueue(&mm,e);
    }
    lie_cuda_nvfp4_qmmf_args mm={.abi_version=1,.struct_bytes=sizeof(mm),
        .mode=run->kind==LIE_QWEN_DENSE_MXFP8?LIE_CUDA_QMMF_MXFP8:LIE_CUDA_QMMF_FP8G,
        .m=a->m,.n=run->rows,.k=run->columns,.npad=run->padded_rows,
        .x_stride=a->x_stride,.compute_major=a->compute_major,
        .scale=1.0,.stream=a->stream,.x=a->x,.weight=run->weight,
        .block_scale=run->scale,.output=output,.partials=partials};
    return lie_cuda_nvfp4_qmmf_enqueue(&mm,e);
}
lie_status lie_cuda_modelopt_face_enqueue(const lie_cuda_modelopt_face_args *a,lie_error *e) {
    lie_cuda_modelopt_face_sizes z;
    lie_status s=lie_cuda_modelopt_face_validate(a,&z,e);if(s!=LIE_OK)return s;
    if(z.fp8_x_bytes) {
        lie_cuda_modelopt_quantize8_args quant={.abi_version=1,
            .struct_bytes=sizeof(quant),.m=a->m,.k=a->face->columns,
            .input_stride=a->x_stride,.stream=a->stream,.input=a->x,
            .x8=a->fp8_x,.row_scale=a->fp8_row_scale};
        s=lie_cuda_modelopt_quantize8_enqueue(&quant,e);if(s!=LIE_OK)return s;
    }
    for(uint32_t i=0;i<a->face->count;++i) {
        const lie_cuda_qwen_modelopt_face_run *r=&a->face->run[i];
        lie_cuda_span dst=a->face->count==1?a->output:a->temporary;
        s=run_enqueue(a,r,dst,e);if(s!=LIE_OK)return s;
        if(a->face->count>1) {
            lie_cuda_modelopt_column_copy_args copy={.abi_version=1,.struct_bytes=sizeof(copy),
                .m=a->m,.total_n=a->face->rows,.run_n=r->rows,.column=r->row_offset,
                .stream=a->stream,.source=a->temporary,.output=a->output};
            s=lie_cuda_modelopt_column_copy_enqueue(&copy,e);if(s!=LIE_OK)return s;
        }
    }
    return LIE_OK;
}
