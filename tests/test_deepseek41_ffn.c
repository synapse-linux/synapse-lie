/* SPDX-License-Identifier: MIT */
#include "deepseek41_ffn_internal.h"
#include <assert.h>
#include <stdio.h>

typedef enum { HC, ROUTE, SHARED_GATE, SHARED_UP, SWIGLU, SHARED_DOWN, ROUTED, EXPAND, ROUTED_WINDOW } stage;
typedef struct {
    const lie_deepseek41_ffn_buffers *b;
    uint32_t rows, calls, fail_at;
    stage order[8];
} recorder;

static bool record(recorder *r, stage item) {
    assert(r->calls < sizeof(r->order) / sizeof(*r->order));
    r->order[r->calls++] = item;
    return r->calls != r->fail_at;
}

bool lie_hip_deepseek41_hc_prepare(const lie_deepseek41_hc_prepare_request *p,
    const lie_deepseek41_hc_prepare_buffers *b, void *stream) {
    recorder *r = stream;
    assert(b == &r->b->hc && p->rows == r->rows && p->previous == LIE_DEEPSEEK41_HC_SPLIT);
    return record(r, HC);
}

bool lie_hip_deepseek41_router(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *p, const lie_deepseek41_router_buffers *b, void *stream) {
    recorder *r = stream;
    lie_deepseek41_router_plan bound;
    assert(p->rows == r->rows && b->collapsed.data == r->b->hc.collapsed.data);
    assert(b->selected.data == r->b->router.selected.data && lie_deepseek41_router_bind(catalog, p, b, &bound));
    return record(r, ROUTE);
}

bool lie_hip_deepseek41_dense(const lie_deepseek41_dense_request *p,
    const lie_deepseek41_dense_buffers *b, void *stream) {
    recorder *r = stream;
    lie_deepseek41_dense_plan bound;
    assert(p->rows == r->rows && p->round_bf16 && p->type == LIE_GGUF_Q8_0);
    assert(lie_deepseek41_dense_bind(p, b, &bound));
    if (b->weights.data == r->b->shared_down.data) {
        assert(b->input.data == r->b->shared_middle.data && b->output.data == r->b->shared_output.data);
        return record(r, SHARED_DOWN);
    }
    assert(b->input.data == r->b->router.normalized.data);
    if (b->weights.data == r->b->shared_gate.data) {
        assert(b->output.data == r->b->shared_gate_result.data);
        return record(r, SHARED_GATE);
    }
    assert(b->weights.data == r->b->shared_up.data && b->output.data == r->b->shared_up_result.data);
    return record(r, SHARED_UP);
}

bool lie_hip_deepseek41_ffn_swiglu(lie_gpu_launch_grid grid, uint32_t rows,
    const lie_deepseek41_ffn_buffers *b, void *stream) {
    recorder *r = stream;
    assert(b == r->b && rows == r->rows && grid.x * grid.threads == rows * LIE_DEEPSEEK41_EXPERT_WIDTH);
    return record(r, SWIGLU);
}

bool lie_hip_deepseek41_routed(uint32_t rows, const lie_deepseek41_routed_buffers *b, void *stream) {
    recorder *r = stream;
    lie_deepseek41_routed_plan bound;
    assert(rows == r->rows && lie_deepseek41_routed_bind(rows, b, &bound));
    assert(b->slots.data == r->b->routed.slots.data && b->normalized.data == r->b->router.normalized.data);
    assert(b->weights.data == r->b->router.weights.data && b->output.data == r->b->routed.output.data);
    return record(r, ROUTED);
}

bool lie_hip_deepseek41_routed_window(uint32_t rows, uint32_t first, uint32_t count,
    const lie_deepseek41_routed_buffers *b, void *stream) {
    recorder *r = stream;
    lie_deepseek41_routed_plan bound;
    assert(rows == r->rows && lie_deepseek41_routed_window_bind(rows, first, count, b, &bound));
    assert(b->slots.data == r->b->routed.slots.data && b->normalized.data == r->b->router.normalized.data);
    assert(b->lane_carry.data == r->b->routed.lane_carry.data && b->output.data == r->b->routed.output.data);
    return record(r, ROUTED_WINDOW);
}

bool lie_hip_deepseek41_hc_expand(const lie_deepseek41_hc_expand_request *p,
    const lie_deepseek41_hc_expand_buffers *b, void *stream) {
    recorder *r = stream;
    lie_gpu_launch_grid grid;
    assert(p->rows == r->rows && p->add && p->round_sum && lie_deepseek41_hc_expand_bind(p, b, &grid));
    assert(b->block.data == r->b->routed.output.data && b->add.data == r->b->shared_output.data);
    assert(b->split.data == r->b->hc.split.data && b->output.data == r->b->output_residual.data);
    return record(r, EXPAND);
}

static void tensor(lie_deepseek41_tensor *slot, lie_gguf_tensor_info *dest,
    uint32_t type, uint32_t columns, uint32_t rows) {
    uint32_t block, bytes;
    assert(lie_gguf_type_geometry(type, &block, &bytes, NULL) == LIE_OK);
    *dest = (lie_gguf_tensor_info){
        .type = type, .rank = rows ? 2u : 1u, .dimensions = {columns, rows},
        .data_bytes = (uint64_t)(columns / block) * bytes * (rows ? rows : 1u)
    };
    slot->info = dest;
}

static void fixture(lie_deepseek41_gguf_catalog *c, lie_gguf_tensor_info tensors[9]) {
    *c = (lie_deepseek41_gguf_catalog){
        .abi_version = LIE_DEEPSEEK41_GGUF_ABI, .struct_bytes = sizeof(*c),
        .config = {
            .hidden = 5120, .expert_width = 2304, .experts = 384, .experts_per_token = 6,
            .routed_scaling = 1.5, .norm_topk_prob = 1, .shared_experts = 1,
            .hyper_connections = 4, .sinkhorn_iterations = 20, .swiglu_limit = 10.0
        }
    };
    lie_deepseek41_layer_tensors *l = &c->layers[0];
    tensor(&l->hc_ffn_fn, &tensors[0], LIE_GGUF_F16, 20480u, 24u);
    tensor(&l->hc_ffn_scale, &tensors[1], LIE_GGUF_F32, 3u, 0u);
    tensor(&l->hc_ffn_base, &tensors[2], LIE_GGUF_F32, 24u, 0u);
    tensor(&l->ffn_norm, &tensors[3], LIE_GGUF_F32, 5120u, 0u);
    tensor(&l->ffn_gate_inp, &tensors[4], LIE_GGUF_F32, 5120u, 384u);
    tensor(&l->ffn_exp_probs_b, &tensors[5], LIE_GGUF_F32, 384u, 0u);
    tensor(&l->ffn_gate_shexp, &tensors[6], LIE_GGUF_Q8_0, 5120u, 2304u);
    tensor(&l->ffn_up_shexp, &tensors[7], LIE_GGUF_Q8_0, 5120u, 2304u);
    tensor(&l->ffn_down_shexp, &tensors[8], LIE_GGUF_Q8_0, 2304u, 5120u);
}

static lie_deepseek41_device_span span(uintptr_t *cursor, size_t bytes) {
    lie_deepseek41_device_span s = {(void *)*cursor, bytes};
    *cursor += (bytes + 63u) & ~(size_t)63u;
    return s;
}

static lie_deepseek41_ffn_buffers buffers(uint32_t rows, uint32_t capacity, const lie_gguf_tensor_info tensors[9]) {
    uintptr_t p = 0x100000u;
    const size_t flat = (size_t)rows * 5120u * sizeof(float), residual = 4u * flat;
    const size_t split = (size_t)rows * 24u * sizeof(float), middle = (size_t)rows * 2304u * sizeof(float);
    lie_deepseek41_routed_plan route;
    assert(capacity ? lie_deepseek41_routed_window_storage(rows, capacity, &route)
                    : lie_deepseek41_routed_plan_make(rows, &route));
    return (lie_deepseek41_ffn_buffers){
        .hc = {
            .residual = span(&p, residual), .prior = span(&p, split), .flat_norm = span(&p, residual),
            .mix = span(&p, split), .split = span(&p, split), .collapsed = span(&p, flat),
            .weights = {span(&p, tensors[0].data_bytes), span(&p, tensors[1].data_bytes), span(&p, tensors[2].data_bytes)}
        },
        .router = {
            .norm_weight = span(&p, tensors[3].data_bytes), .gate = span(&p, tensors[4].data_bytes),
            .bias = span(&p, tensors[5].data_bytes), .normalized = span(&p, flat),
            .logits = span(&p, rows * tensors[5].data_bytes),
            .selected = span(&p, (size_t)rows * 6u * sizeof(int32_t)), .weights = span(&p, route.weight_bytes)
        },
        .shared_gate = span(&p, tensors[6].data_bytes), .shared_up = span(&p, tensors[7].data_bytes),
        .shared_down = span(&p, tensors[8].data_bytes),
        .shared_gate_result = span(&p, middle), .shared_up_result = span(&p, middle),
        .shared_middle = span(&p, middle), .shared_output = span(&p, flat),
        .routed = {
            .slots = span(&p, route.slot_bytes), .input_q8 = span(&p, route.input_q8_bytes),
            .middle = span(&p, route.middle_bytes), .output = span(&p, route.output_bytes),
            .lane_carry = route.carry_bytes ? span(&p, route.carry_bytes) : (lie_deepseek41_device_span){0}
        },
        .routed_capacity = capacity,
        .output_residual = span(&p, residual)
    };
}

static void test_layer(uint32_t rows) {
    lie_deepseek41_gguf_catalog c;
    lie_gguf_tensor_info tensors[9];
    fixture(&c, tensors);
    lie_deepseek41_ffn_buffers b = buffers(rows, 0u, tensors);
    const lie_deepseek41_router_request request = {.rows = rows};
    recorder r = {.b = &b, .rows = rows};
    assert(lie_hip_deepseek41_ffn_prepare(&c, &request, &b, &r));
    assert(lie_hip_deepseek41_ffn_shared(&c, &request, &b, &r));
    assert(lie_hip_deepseek41_ffn_routed(&c, &request, &b, &r));
    assert(lie_hip_deepseek41_ffn_expand(&c, &request, &b, &r));
    assert(r.calls == 8u);
    for (uint32_t i = 0; i < r.calls; ++i)
        assert(r.order[i] == (stage)i);

    r.calls = 0u;
    r.fail_at = 2u;
    assert(!lie_hip_deepseek41_ffn_shared(&c, &request, &b, &r) && r.calls == 2u && r.order[1] == SHARED_UP);

    r.calls = 0u;
    b.shared_middle = b.routed.middle;
    assert(!lie_hip_deepseek41_ffn_prepare(&c, &request, &b, &r) && r.calls == 0u);
    b = buffers(rows, 0u, tensors);
    b.routed.slots.bytes -= 1u;
    assert(!lie_hip_deepseek41_ffn_routed(&c, &request, &b, &r) && r.calls == 0u);
    b = buffers(rows, 0u, tensors);
    b.output_residual = b.hc.prior;
    assert(!lie_hip_deepseek41_ffn_expand(&c, &request, &b, &r) && r.calls == 0u);

    b = buffers(rows, 4u, tensors);
    r.fail_at = 0u;
    assert(lie_hip_deepseek41_ffn_prepare(&c, &request, &b, &r) && r.calls == 2u);
    assert(!lie_hip_deepseek41_ffn_routed(&c, &request, &b, &r) && r.calls == 2u);
    assert(!lie_hip_deepseek41_ffn_routed_window(&c, &request, &b, 0u, 5u, &r) && r.calls == 2u);
    assert(lie_hip_deepseek41_ffn_routed_window(&c, &request, &b, 0u, 4u, &r) && r.order[2] == ROUTED_WINDOW);
    assert(lie_hip_deepseek41_ffn_routed_window(&c, &request, &b, 4u, 2u, &r) && r.order[3] == ROUTED_WINDOW);
    b.routed.lane_carry = b.hc.split;
    assert(!lie_hip_deepseek41_ffn_routed_window(&c, &request, &b, 4u, 2u, &r) && r.calls == 4u);
}

static void original_header(const char *path) {
    lie_gguf_file *file = NULL;
    lie_error error = {0};
    lie_deepseek41_gguf_catalog c;
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    assert(lie_deepseek41_gguf_catalog_read(file, &c, &error) == LIE_OK);
    for (uint32_t layer = 0; layer < LIE_DEEPSEEK41_LAYERS; ++layer) {
        const lie_deepseek41_router_request request = {.layer = layer, .rows = 1u};
        lie_deepseek41_ffn_weight_view weights;
        assert(lie_deepseek41_ffn_weights_view(&c, &request, &weights));
    }
    lie_gguf_close(&file);
    printf("Original header: checked 120 Q8_0 shared expert tensors and full fixed FFN weights in all 40 layers.\n");
}

int main(int argc, char **argv) {
    assert(argc <= 2);
    test_layer(1u);
    test_layer(7u);
    if (argc == 2)
        original_header(argv[1]);
    return 0;
}
