/* SPDX-License-Identifier: MIT */
/* Private linker probe. One record per host MoE call, never a count of
 * device executions (a captured graph can run without re-entering C). */
#include "cuda_qwen4exp_q4_experts_internal.h"
#include "lie/cuda_qwen4exp_moe.h"
#include "lie/cuda_qwen4exp_linear.h"
#include <stdio.h>

typedef lie_cuda_qwen4exp_q4_experts_args expert_args;
typedef lie_cuda_qwen4exp_moe_args moe_args;

typedef struct {
    const moe_args *args;
    const char *path;
    int gate, down;
    int shared[3];
    unsigned routed;
} dispatch;

/* One call on the worker stack. Only observe nested launches that belong
 * to this particular MoE. Other dense projections use the same bridge. */
static _Thread_local dispatch *active;

lie_status __real_lie_cuda_qwen4exp_moe_enqueue(const moe_args *, lie_error *);
lie_status __wrap_lie_cuda_qwen4exp_moe_enqueue(const moe_args *a, lie_error *e) {
    dispatch *previous = active;
    dispatch sample = {a, "missing", -1, -1, {-1,-1,-1}, 0};
    active = &sample;
    lie_status rc = __real_lie_cuda_qwen4exp_moe_enqueue(a,e);
    active = previous;
    if (rc != LIE_OK || previous || !a || a->gate_experts.type != LIE_GGUF_Q4_K ||
        a->up_experts.type != LIE_GGUF_Q4_K || a->down_experts.type != LIE_GGUF_MXFP4 ||
        a->router.type != LIE_GGUF_F32 || a->shared_router.type != LIE_GGUF_F32) {
        fputs("G01_Q4 invalid\n", stderr);
    } else {
        fprintf(stderr,"G01_Q4 %u %u %s %d %d %u %d %d %d\n",
                a->mode, a->rows, sample.path, sample.gate, sample.down, sample.routed,
                sample.shared[0], sample.shared[1], sample.shared[2]);
    }
    return rc;
}

static void record(const expert_args *a, const char *path, int gate, int down) {
    if (!active || active->args->rows != a->rows ||
        a->output_f32 != (active->args->mode == LIE_CUDA_QMM_DECODE)) {
        fputs("G01_Q4 orphan\n", stderr);
        return;
    }
    active->routed++;
    if (path) active->path = path;
    if (gate >= 0) active->gate = gate;
    if (down >= 0) active->down = down;
}

lie_status __wrap_lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(
    const expert_args *a, const lie_cuda_expert_plan *p, uint32_t n,
    lie_cuda_q4_gate_up_variant variant, lie_error *e) {
    extern lie_status __real_lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(
        const expert_args *, const lie_cuda_expert_plan *, uint32_t, lie_cuda_q4_gate_up_variant, lie_error *);
    record(a, "grouped", (int)variant, -1);
    return __real_lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(a,p,n,variant,e);
}

lie_status __wrap_lie_cuda_qwen4exp_q4_down_grouped_kernel(
    const expert_args *a, const lie_cuda_expert_plan *p, uint32_t n,
    lie_cuda_q4_down_variant variant, lie_error *e) {
    extern lie_status __real_lie_cuda_qwen4exp_q4_down_grouped_kernel(
        const expert_args *, const lie_cuda_expert_plan *, uint32_t, lie_cuda_q4_down_variant, lie_error *);
    record(a, NULL, -1, (int)variant);
    return __real_lie_cuda_qwen4exp_q4_down_grouped_kernel(a,p,n,variant,e);
}

lie_status __wrap_lie_cuda_qwen4exp_q4_gate_up_kernel(const expert_args *a, bool words, lie_error *e) {
    extern lie_status __real_lie_cuda_qwen4exp_q4_gate_up_kernel(const expert_args *, bool, lie_error *);
    record(a, "direct", words, -1);
    return __real_lie_cuda_qwen4exp_q4_gate_up_kernel(a,words,e);
}

lie_status __wrap_lie_cuda_qwen4exp_q4_down_kernel(const expert_args *a, lie_error *e) {
    extern lie_status __real_lie_cuda_qwen4exp_q4_down_kernel(const expert_args *, lie_error *);
    record(a, NULL, -1, 0);
    return __real_lie_cuda_qwen4exp_q4_down_kernel(a,e);
}

lie_status __wrap_lie_cuda_qwen4exp_q4_decode_c1_kernels(const expert_args *a, lie_error *e) {
    extern lie_status __real_lie_cuda_qwen4exp_q4_decode_c1_kernels(const expert_args *, lie_error *);
    record(a, "singleton", 0, 0);
    return __real_lie_cuda_qwen4exp_q4_decode_c1_kernels(a,e);
}

lie_status __wrap_lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w, uint32_t rows, uint32_t stride,
    lie_cuda_span x, lie_cuda_span out, uint32_t f32, void *stream,
    lie_cuda_span partials, uint32_t mode, lie_error *e) {
    extern lie_status __real_lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
        const lie_cuda_qwen4exp_tensor_view *, uint32_t, uint32_t, lie_cuda_span,
        lie_cuda_span, uint32_t, void *, lie_cuda_span, uint32_t, lie_error *);
    if (active) {
        const moe_args *a = active->args;
        const lie_cuda_qwen4exp_tensor_view *weights[] = {&a->shared_gate, &a->shared_up, &a->shared_down};
        for (unsigned i = 0; i < 3; ++i) {
            if (w != weights[i]) continue;
            if (w->type != LIE_GGUF_Q8_0 || active->shared[i] != -1 || a->rows != rows)
                fputs("G01_Q4 invalid shared projection\n", stderr);
            active->shared[i] = (int)mode;
        }
    }
    return __real_lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
        w,rows,stride,x,out,f32,stream,partials,mode,e);
}
