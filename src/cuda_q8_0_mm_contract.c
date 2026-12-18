/* SPDX-License-Identifier: MIT */
#include "lie/cuda_q8_0_mm.h"
#include "cuda_spark_prefill_policy.h"
#include <limits.h>
#include <stdio.h>

uint32_t lie_cuda_q8_0_paired_stage_enabled(void) {
#ifdef LIE_Q8_PAIRED_STAGE_CANDIDATE
    return 1u;
#else
    return 0u;
#endif
}

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span_valid(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && bytes<=s.bytes && bytes<=SIZE_MAX &&
           bytes<=UINTPTR_MAX-p;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<y?y-x<an:x-y<bn);
}
uint32_t lie_cuda_q8_0_mm_ds4_decode_warps(const lie_cuda_q8_0_mm_args *a) {
    if(!a||a->mode!=LIE_CUDA_QMM_DECODE||!a->m||a->m>8u||
       !a->n||!a->k||a->k%32u||!a->x.data||(uintptr_t)a->x.data%8u||
       a->input_stride<a->k||(a->m>1u&&a->input_stride%4u))return 0u;
    return a->n<=1024u&&a->k>=4096u?8u:4u;
}
uint32_t lie_cuda_q8_0_mm_ds4_decode_selected(const lie_cuda_q8_0_mm_args *a) {
#ifdef LIE_DS4_PACKED_Q8_CANDIDATE
    if(a&&a->packed_codes.data&&a->packed_scales.data)
        return lie_cuda_q8_0_mm_ds4_decode_warps(a);
#endif
    /* DS4 dense_mm: narrow HC inject also uses eight-warp Q8 reduction.
     * The original F16 checkpoint never reached this Q8 shape; HC retyping
     * must not fall back to the serial-K scalar kernel. Prefill stays separate. */
    if(a&&a->n==4u&&a->k==10240u)
        return lie_cuda_q8_0_mm_ds4_decode_warps(a);
    /* Keep the same reduction for singleton and cohort GDN output. The
     * batched DS4 leaf uses a separate accumulator for each active row. */
    if(a&&a->n==2560u&&a->k==6144u&&
       (a->m==1u||(!a->output_f32&&a->input_stride==a->k)))
        return lie_cuda_q8_0_mm_ds4_decode_warps(a);
    if(!a||a->m!=1u||a->n!=320u||a->k!=10240u)return 0u;
    return lie_cuda_q8_0_mm_ds4_decode_warps(a);
}
lie_cuda_q8_pack_layout lie_cuda_q8_0_pack_layout(void) {
#ifdef LIE_Q8_SOURCE_TILE_CANDIDATE
    return LIE_CUDA_Q8_PACK_SOURCE_TILE;
#else
    return LIE_CUDA_Q8_PACK_GROUP_MAJOR;
#endif
}
lie_status lie_cuda_q8_0_pack_plan(uint32_t n,uint32_t k,
    lie_cuda_q8_0_pack_sizes *out,lie_error *e) {
    if(!out||n<64u||n>INT_MAX||!k||k>2097120u||k%32u)
        return invalid(e,"Invalid Q8_0 packed decode shape");
    const uint64_t padded=((uint64_t)n+63u)&~UINT64_C(63);
    const uint64_t groups=k/32u;
    if(padded>UINT32_MAX||padded>SIZE_MAX/k||
       groups>SIZE_MAX/(padded*2u))
        return invalid(e,"Q8_0 packed decode extent overflows");
    *out=(lie_cuda_q8_0_pack_sizes){(uint32_t)padded,padded*k,padded*groups*2u};
    return LIE_OK;
}

/* TensorFold qmm.py / retained cuda_qmm_contract.c: the decode target counts
 * column tiles, independent of batch rows, with at least eight K32 groups
 * per slice and the original output-projection override. */
static uint32_t cross_cta_split(uint32_t n,uint32_t k) {
    if(n<64u)return 1u;
    const uint64_t column_tiles=((uint64_t)n+63u)/64u;
    const uint32_t groups=k/32u;
    uint32_t split=1u;
    while(split<32u&&column_tiles*split<160u&&
          groups%(split*2u)==0u&&groups/(split*2u)>=8u)
        split*=2u;
    if(n==2560u&&k==6144u)split=8u;
    return split;
}

lie_status lie_cuda_q8_0_mm_partial_bytes(uint32_t m,uint32_t n,uint32_t k,
    uint64_t *bytes,uint32_t *split_k,lie_error *e) {
    if(!m||!n||!k||m>262140u||n>INT_MAX||k>INT_MAX||k%32u||!bytes||!split_k)
        return invalid(e,"Invalid Q8_0 partial-scratch shape");
    const uint32_t split=cross_cta_split(n,k);
    const uint64_t elements=(uint64_t)m*n;
    if(split>1u&&elements>UINT64_MAX/(4u*split))
        return invalid(e,"Q8_0 partial-scratch extent overflows");
    *split_k=split;
    *bytes=split>1u?elements*split*4u:0u;
    return LIE_OK;
}

lie_status lie_cuda_q8_0_mm_k64_decode_partial_bytes(uint32_t m,uint32_t n,
    uint32_t k,uint64_t *bytes,uint32_t *split_k,lie_error *e) {
    if(!m||!n||!k||m>262140u||n>INT_MAX||k>INT_MAX||k%32u||!bytes||!split_k)
        return invalid(e,"Invalid Q8_0 K64 candidate scratch shape");
    const uint32_t output_tiles=(n+63u)/64u;
    const uint32_t k64_groups=k/64u;
    uint32_t split=1u;
    while(n>=64u&&k%64u==0u&&split<8u&&(uint64_t)output_tiles*split<192u&&
          k64_groups%(split*2u)==0u&&k64_groups/(split*2u)>=8u)
        split*=2u;
    const uint64_t elements=(uint64_t)m*n;
    if(split>1u&&elements>UINT64_MAX/(4u*split))
        return invalid(e,"Q8_0 K64 candidate partial extent overflows");
    uint64_t candidate_bytes=split>1u?elements*split*4u:0u;
    uint64_t source_bytes=0u;uint32_t source_split=0u;
    lie_status source=lie_cuda_q8_0_mm_partial_bytes(m,n,k,
        &source_bytes,&source_split,e);
    if(source!=LIE_OK)return source;
    *split_k=split;
    /* The legacy validator is still part of the public enqueue ABI. Reserve
     * enough for both its K32 loan check and this K64 launch; K64 writes only
     * its own split prefix. */
    *bytes=candidate_bytes>source_bytes?candidate_bytes:source_bytes;
    (void)source_split;
    return LIE_OK;
}

lie_status lie_cuda_q8_0_mm_plan(const lie_cuda_q8_0_mm_args *a,
                                  lie_cuda_q8_0_mm_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_Q8_0_MM_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->m || !a->n || !a->k ||
       a->m>262140u || a->n>INT_MAX || a->k>INT_MAX ||
       a->input_stride<a->k || a->input_stride>INT_MAX || a->k%32 ||
       a->output_f32>1 || a->mode>LIE_CUDA_QMM_PREFILL)
        return invalid(e,"Invalid Q8_0 matmul ABI, dimensions, stride or format");
    const uint64_t blocks=a->k/32u;
    if(blocks>UINT64_MAX/34u)return invalid(e,"Q8_0 row extent overflows");
    const uint64_t row_bytes=blocks*34u;
    if(a->n>UINT64_MAX/row_bytes)return invalid(e,"Q8_0 weight extent overflows");
    const uint64_t weight_bytes=(uint64_t)a->n*row_bytes;
    if(a->packed_codes.data||a->packed_codes.bytes||
       a->packed_scales.data||a->packed_scales.bytes) {
        lie_cuda_q8_0_pack_sizes packed;
        if(a->mode!=LIE_CUDA_QMM_DECODE||
           lie_cuda_q8_0_pack_plan(a->n,a->k,&packed,e)!=LIE_OK||
           !span_valid(a->packed_codes,packed.code_bytes,16u)||
           !span_valid(a->packed_scales,packed.scale_bytes,16u))
            return invalid(e,"Invalid Q8_0 packed decode planes");
    }
    const uint64_t last_input=(uint64_t)(a->m-1u)*a->input_stride+a->k;
    const uint64_t elements=(uint64_t)a->m*a->n;
    if(last_input>UINT64_MAX/2u || elements>UINT64_MAX/(a->output_f32?4u:2u))
        return invalid(e,"Q8_0 matmul operand extent overflows");
    const uint64_t input_bytes=last_input*2u;
    const uint64_t output_bytes=elements*(a->output_f32?4u:2u);
    if(weight_bytes>SIZE_MAX || input_bytes>SIZE_MAX || output_bytes>SIZE_MAX)
        return invalid(e,"Q8_0 matmul exceeds addressable memory");
    const int tensorcore=a->n>=64u;
    uint32_t split_k=1u;
    const int has_partials=a->partials.data||a->partials.bytes;
    uint64_t partials_bytes=0;
    if(has_partials) {
        if(!a->partials.data||!a->partials.bytes)
            return invalid(e,"Q8_0 partial scratch must provide both pointer and capacity");
        if(a->mode==LIE_CUDA_QMM_DECODE) {
            lie_status ps=lie_cuda_q8_0_mm_partial_bytes(a->m,a->n,a->k,
                &partials_bytes,&split_k,e);
            if(ps!=LIE_OK)return ps;
        }
    } else if(a->mode==LIE_CUDA_QMM_DECODE&&tensorcore&&
              !a->packed_codes.data&&a->m<=128u&&a->k%64u==0u) {
        const uint32_t tiles=(a->n+63u)/64u,blocks=a->k/64u;
        const uint64_t row_tiles=((uint64_t)a->m+15u)/16u;
        while(split_k<4u&&row_tiles*(uint64_t)tiles*split_k<160u&&
              blocks%(split_k*2u)==0u&&blocks/(split_k*2u)>=1u)
            split_k*=2u;
    }
    const int wide_prefill=a->mode==LIE_CUDA_QMM_PREFILL&&a->n>=128u&&a->k%64u==0u;
    const int source_decode=a->mode==LIE_CUDA_QMM_DECODE&&tensorcore&&
        (has_partials||a->packed_codes.data);
    const uint32_t rows_per_cta=source_decode?(a->m<=16u?16u:a->m<=32u?32u:64u):
        tensorcore?(wide_prefill||a->m>128u?128u:16u):
        (a->m>=16u?16u:4u);
    const uint32_t columns_per_cta=wide_prefill?128u:
        tensorcore?(source_decode?64u:64u/split_k):4u;
    *out=(lie_cuda_q8_0_mm_sizes){
        .input_bytes=input_bytes,.weight_bytes=weight_bytes,.output_bytes=output_bytes,
        .partials_bytes=partials_bytes,.split_k=split_k,
        .rows_per_cta=rows_per_cta,
        .grid_m=(a->m+rows_per_cta-1u)/rows_per_cta,
        .grid_n=(a->n+columns_per_cta-1u)/columns_per_cta
    };
    return LIE_OK;
}

lie_status lie_cuda_q8_0_mm_validate(const lie_cuda_q8_0_mm_args *a,
                                      lie_cuda_q8_0_mm_sizes *out,lie_error *e) {
    lie_cuda_q8_0_mm_sizes s;
    lie_status status=lie_cuda_q8_0_mm_plan(a,&s,e);
    if(status!=LIE_OK)return status;
    if(!a->stream || !span_valid(a->x,s.input_bytes,2) ||
       !span_valid(a->weights,s.weight_bytes,2) ||
       !span_valid(a->output,s.output_bytes,a->output_f32?4u:2u) ||
       (s.partials_bytes&&!span_valid(a->partials,s.partials_bytes,4)))
        return invalid(e,"Invalid Q8_0 matmul stream or buffer loan");
    if(overlaps(a->x,s.input_bytes,a->weights,s.weight_bytes) ||
       overlaps(a->output,s.output_bytes,a->x,s.input_bytes) ||
       overlaps(a->output,s.output_bytes,a->weights,s.weight_bytes) ||
       (a->packed_codes.data&&(
        overlaps(a->packed_codes,a->packed_codes.bytes,a->weights,s.weight_bytes)||
        overlaps(a->packed_scales,a->packed_scales.bytes,a->weights,s.weight_bytes)||
        overlaps(a->packed_codes,a->packed_codes.bytes,a->packed_scales,a->packed_scales.bytes)||
        overlaps(a->packed_codes,a->packed_codes.bytes,a->x,s.input_bytes)||
        overlaps(a->packed_scales,a->packed_scales.bytes,a->x,s.input_bytes)||
        overlaps(a->packed_codes,a->packed_codes.bytes,a->output,s.output_bytes)||
        overlaps(a->packed_scales,a->packed_scales.bytes,a->output,s.output_bytes))) ||
       (s.partials_bytes&&(overlaps(a->partials,s.partials_bytes,a->x,s.input_bytes)||
        overlaps(a->partials,s.partials_bytes,a->weights,s.weight_bytes)||
        overlaps(a->partials,s.partials_bytes,a->output,s.output_bytes)||
        (a->packed_codes.data&&(
         overlaps(a->partials,s.partials_bytes,a->packed_codes,a->packed_codes.bytes)||
         overlaps(a->partials,s.partials_bytes,a->packed_scales,a->packed_scales.bytes))))))
        return invalid(e,"Q8_0 matmul buffers overlap");
    *out=s;
    return LIE_OK;
}

lie_status lie_cuda_q8_0_mm_guard_validate(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,lie_cuda_q8_0_mm_sizes *out,lie_error *e) {
    lie_cuda_q8_0_mm_sizes s;
    lie_status status=lie_cuda_q8_0_mm_validate(a,&s,e);
    if(status!=LIE_OK)return status;
    if(!span_valid(guard,4,4)||overlaps(guard,4,a->x,s.input_bytes)||
       overlaps(guard,4,a->weights,s.weight_bytes)||
       overlaps(guard,4,a->output,s.output_bytes)||
       (s.partials_bytes&&overlaps(guard,4,a->partials,s.partials_bytes))||
       (a->packed_codes.data&&(
        overlaps(guard,4,a->packed_codes,a->packed_codes.bytes)||
        overlaps(guard,4,a->packed_scales,a->packed_scales.bytes))))
        return invalid(e,"Invalid Q8_0 upstream status span");
    if(out)*out=s;
    return LIE_OK;
}
