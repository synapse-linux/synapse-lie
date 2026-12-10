/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_moe.h"
#include "cuda_qwen4exp_moe_internal.h"
#include "cuda_qwen4exp_moe_profile_internal.h"
#if LIE_SPARK_Q8_SHARED_DOWN_PREFILL
#include "cuda_spark_q8_qsa_prefill.h"
#endif

static lie_status record_moe(const lie_cuda_qwen4exp_moe_args *a,lie_status s) {
    lie_qwen4exp_dispatch_profile *p=a->gate_experts.profile;
    if(s==LIE_OK&&p) {
        const unsigned grouped=!lie_qwen4exp_moe_q4_profile(a) &&
            (a->mode==LIE_CUDA_QMM_PREFILL||a->decode_launch.abi_version);
        lie_qwen4exp_profile_count *n=&p->moe[a->mode][grouped][!!a->shared_expert_fused];
        lie_qwen4exp_profile_increment(p->capturing?&n->captured:&n->direct);
        if(a->packed_gate_up.data) {
            lie_qwen4exp_profile_count *packed=a->mode==LIE_CUDA_QMM_PREFILL?
                &p->packed_gate_up_prefill:&p->packed_gate_up_decode;
            lie_qwen4exp_profile_increment(p->capturing?&packed->captured:&packed->direct);
        }
        if(a->packed_down.data) {
            lie_qwen4exp_profile_count *packed=a->mode==LIE_CUDA_QMM_PREFILL?
                &p->packed_down_prefill:&p->packed_down_decode;
            lie_qwen4exp_profile_increment(p->capturing?&packed->captured:&packed->direct);
        }
    }
    return s;
}

static lie_status shared_down_enqueue(const lie_cuda_qwen4exp_moe_args *a,
    uint32_t dense_mode, uint32_t output_f32, lie_error *e) {
#if LIE_SPARK_Q8_SHARED_DOWN_PREFILL
    const lie_cuda_qwen4exp_tensor_view *weight = &a->shared_down;
    if (dense_mode == LIE_CUDA_QMM_PREFILL && a->rows == LIE_SPARK_QSA_M &&
        weight->type == LIE_GGUF_Q8_0 && weight->owner && weight->source) {
        const lie_cuda_q8_0_mm_args args = {
            .abi_version = LIE_CUDA_Q8_0_MM_ABI, .struct_bytes = sizeof(args),
            .m = a->rows, .n = LIE_SPARK_SHARED_DOWN_N, .k = LIE_SPARK_SHARED_DOWN_K,
            .input_stride = LIE_SPARK_SHARED_DOWN_K, .mode = dense_mode,
            .output_f32 = output_f32, .stream = a->stream, .x = a->shared_activations,
            .weights = weight->encoded, .output = a->shared_down_output
        };
        /* MoE validation established the original fixed geometry. Reuse its
         * exact resident planes, preserving the existing down-output loan.
         * A missing pack selects the existing raw path before any launch. */
        const lie_status s = lie_spark_q8_shared_down_prefill_enqueue(&args,
            weight->packed_q8_codes, weight->packed_q8_scales, a->status, e);
        if (s != LIE_UNSUPPORTED) {
            if (s == LIE_OK) {
                const uint32_t key[] = {dense_mode, LIE_GGUF_Q8_0, args.m, args.n, args.k,
                    LIE_Q4_PATH_SHARED_Q8_DOWN_PREFILL, LIE_Q4_FP8_DISABLED, LIE_SPARK_QSA_TILE, 1u, output_f32};
                lie_qwen4exp_profile_record(weight->profile, key);
            }
            return s;
        }
    }
#endif
    return lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->shared_down,
        a->rows,640u,a->shared_activations,a->shared_down_output,output_f32,a->stream,
        a->q8_partials,dense_mode,e);
}

lie_status lie_cuda_qwen4exp_moe_enqueue(
    const lie_cuda_qwen4exp_moe_args *a, lie_error *e) {
    lie_cuda_qwen4exp_moe_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_moe_validate(a, &sizes, e);
    if (st != LIE_OK) return st;

    const int q4 = lie_qwen4exp_moe_q4_profile(a);
    const uint32_t dense_mode = q4 ? LIE_CUDA_QMM_DECODE : a->mode;
    const uint32_t output_f32 = a->mode == LIE_CUDA_QMM_DECODE;
    lie_cuda_qwen4exp_router_args router = {
        .abi_version = LIE_CUDA_QWEN4EXP_ROUTER_ABI,
        .struct_bytes = sizeof(router), .rows = a->rows, .hidden = 2560u,
        .stream = a->stream, .router = a->router, .shared_router = a->shared_router,
        .x = a->x, .router_logits = a->router_logits,
        .shared_logit = a->shared_logit, .logits = a->logits,
        .expert_ids = a->expert_ids, .weights = a->route_weights,
        .mode=dense_mode,.q8_partials=a->q8_partials
    };
    st = lie_cuda_qwen4exp_router_enqueue(&router, e);
    if (st != LIE_OK) return st;

    const uint32_t grouped_prefill = !q4 && a->mode==LIE_CUDA_QMM_PREFILL;
    const uint32_t grouped_decode = !q4 && !grouped_prefill && a->decode_launch.abi_version;
    lie_cuda_expert_plan route_plan = {0};
    if (grouped_prefill || grouped_decode) {
        route_plan = (lie_cuda_expert_plan){
            .abi_version = LIE_CUDA_EXPERT_ABI,
            .struct_bytes = sizeof(route_plan),
            .rows = a->rows,
            .slots = 11u,
            .experts = 513u,
            .prefill = grouped_prefill,
            .stream = a->stream,
            .picks = a->expert_ids,
            .members = a->route_members,
            .items = a->route_items,
            .counts = a->route_counts,
            .rank = a->route_rank,
            .hist = a->route_hist,
            .route_tile = 0u
        };
        st = lie_cuda_experts_route_enqueue(&route_plan, e);
        if (st != LIE_OK) return st;
    }

    if (q4) {
        const lie_cuda_qwen4exp_q4_experts_args routed = lie_qwen4exp_moe_q4_experts(a);
        st = lie_cuda_qwen4exp_q4_experts_enqueue(&routed, e);
    } else {
        lie_cuda_qwen4exp_gate_up_args gate_up = {
            .abi_version = LIE_CUDA_QWEN4EXP_GATE_UP_ABI,
            .struct_bytes = sizeof(gate_up), .rows = a->rows, .output_rows = 640u,
            .physical_k = 2560u, .input_stride = a->input_stride,
            .experts = 512u, .top_k = 11u, .shared_expert_id = 512u,
            .grouped_prefill = grouped_prefill, .grouped_decode = grouped_decode,
            .swiglu_limit = a->swiglu_limit, .stream = a->stream, .x = a->x,
            .expert_ids = a->expert_ids, .output = a->routed_activations,
            .status = a->status, .route_plan = route_plan, .decode_launch=a->decode_launch,
            .shared_gate_weights=a->shared_expert_fused?a->shared_gate.encoded:(lie_cuda_span){0},
            .shared_up_weights=a->shared_expert_fused?a->shared_up.encoded:(lie_cuda_span){0},
            .packed_gate_up=a->packed_gate_up, .packed_gate_up_kind=a->packed_gate_up_kind
        };
        st = lie_cuda_qwen4exp_gate_up_enqueue_views(
            &a->gate_experts, &a->up_experts, &gate_up, e);
    }
    if (st != LIE_OK) return st;

    if(lie_qwen4exp_moe_shared_pair(a)) {
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
        st=lie_cuda_qwen4exp_weights_shared_pair_enqueue(a,e);
        if(st!=LIE_OK)return st;
#else
        return LIE_UNSUPPORTED;
#endif
    } else if(!a->shared_expert_fused) {
        st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->shared_gate,
            a->rows,a->input_stride,a->x,a->shared_gate_logits,1u,a->stream,
            a->q8_partials,dense_mode,e);
        if (st != LIE_OK) return st;

        st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->shared_up,
            a->rows,a->input_stride,a->x,a->shared_up_logits,1u,a->stream,
            a->q8_partials,dense_mode,e);
        if (st != LIE_OK) return st;
        st = lie_cuda_qwen4exp_moe_swiglu_enqueue(a->shared_gate_logits,
            a->shared_up_logits, a->shared_activations, a->rows, 640u,
            a->swiglu_limit, a->stream, e);
        if (st != LIE_OK) return st;

    }
    if (!q4) {
        lie_cuda_qwen4exp_expert_args down = {
            .abi_version = LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
            .struct_bytes = sizeof(down), .rows = a->rows, .output_rows = 2560u,
            .physical_k = 768u, .logical_k = 640u, .input_stride = 640u,
            .experts = 512u, .top_k = 11u, .shared_expert_id = 512u,
            .input_per_route = 1u, .output_bf16 = grouped_prefill,
            .grouped_prefill = grouped_prefill, .grouped_decode = grouped_decode, .stream = a->stream,
            .x = a->routed_activations, .expert_ids = a->expert_ids,
            .output = a->expert_outputs, .status = a->status,
            .route_plan = route_plan, .decode_launch=a->decode_launch,
            .shared_weights=a->shared_expert_fused?a->shared_down.encoded:(lie_cuda_span){0},
            .packed_weights=a->packed_down
        };
        st = lie_cuda_qwen4exp_expert_enqueue_view_sticky(&a->down_experts, &down, e);
        if (st != LIE_OK) return st;
    }
    if(a->shared_expert_fused)return record_moe(a,LIE_OK);
    st = shared_down_enqueue(a,dense_mode,output_f32,e);
    if (st != LIE_OK) return st;
    st=lie_cuda_qwen4exp_moe_pack_shared_enqueue(a->shared_down_output,
        a->expert_outputs, a->rows, output_f32, a->stream, e);
    return record_moe(a,st);
}
