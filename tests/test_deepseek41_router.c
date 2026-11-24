/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_router.h"
#include <assert.h>
#include <stdio.h>

static lie_gguf_tensor_info weight(uint32_t width, uint32_t rows) {
    return (lie_gguf_tensor_info){
        .type = LIE_GGUF_F32, .rank = rows ? 2u : 1u,
        .dimensions = {width, rows}, .data_bytes = (uint64_t)width * (rows ? rows : 1u) * sizeof(float)
    };
}

static lie_deepseek41_device_span span(uintptr_t address, size_t bytes) {
    return (lie_deepseek41_device_span){(void *)address, bytes};
}

static void synthetic(void) {
    const uint32_t width = LIE_DEEPSEEK41_HIDDEN, experts = LIE_DEEPSEEK41_EXPERTS;
    lie_gguf_tensor_info norm = weight(width, 0), gate = weight(width, experts);
    lie_gguf_tensor_info text = weight(experts, 0), visual = weight(experts, 0);
    lie_deepseek41_gguf_catalog catalog = {
        .abi_version = LIE_DEEPSEEK41_GGUF_ABI, .struct_bytes = sizeof(catalog),
        .config = {
            .hidden = width, .experts = experts, .experts_per_token = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN,
            .routed_scaling = LIE_DEEPSEEK41_ROUTED_SCALE, .norm_topk_prob = 1
        },
        .layers[39] = {
            .ffn_norm.info = &norm, .ffn_gate_inp.info = &gate,
            .ffn_exp_probs_b.info = &text, .ffn_exp_probs_vl.info = &visual
        }
    };
    lie_deepseek41_router_request r = {.layer = 39, .rows = 5};
    lie_deepseek41_router_weight_view v;
    assert(lie_deepseek41_router_weights_view(&catalog, &r, &v) && v.bias == &text);
    r.visual_bias = true;
    assert(lie_deepseek41_router_weights_view(&catalog, &r, &v) && v.bias == &visual);
    visual.type = LIE_GGUF_F16;
    assert(!lie_deepseek41_router_weights_view(&catalog, &r, &v) && v.bias == &visual);
    r.visual_bias = false;
    const size_t act = 5u * width * sizeof(float);
    const lie_deepseek41_router_buffers valid = {
        .collapsed = span(0x1000000u, act),
        .norm_weight = span(0x1100000u, norm.data_bytes),
        .gate = span(0x1200000u, gate.data_bytes),
        .bias = span(0x2000000u, text.data_bytes),
        .normalized = span(0x2100000u, act),
        .logits = span(0x2200000u, 5u * experts * sizeof(float)),
        .selected = span(0x2300000u, 5u * 6u * sizeof(int32_t)),
        .weights = span(0x2400000u, 5u * 6u * sizeof(float))
    };
    lie_deepseek41_router_plan p;
    assert(lie_deepseek41_router_bind(&catalog, &r, &valid, &p));
    assert(p.normalize.round_bf16 && !p.project.round_bf16 && p.project.outputs == experts);
    assert(p.select.x == 2u && p.select.threads == 128u);
    lie_deepseek41_router_buffers invalid = valid;
    invalid.selected.bytes -= 1u;
    assert(!lie_deepseek41_router_bind(&catalog, &r, &invalid, &p) && p.select.x == 2u);
    invalid = valid;
    invalid.weights.data = invalid.logits.data;
    assert(!lie_deepseek41_router_bind(&catalog, &r, &invalid, &p));
    r.rows = UINT32_MAX;
    assert(!lie_deepseek41_router_bind(&catalog, &r, &valid, &p));
}

static void original_header(const char *path) {
    lie_gguf_file *file = NULL;
    lie_error error = {0};
    lie_deepseek41_gguf_catalog catalog;
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    assert(lie_deepseek41_gguf_catalog_read(file, &catalog, &error) == LIE_OK);
    uint32_t visual = 0;
    for (uint32_t layer = 0; layer < LIE_DEEPSEEK41_LAYERS; ++layer) {
        lie_deepseek41_router_request r = {.layer = layer, .rows = 1};
        lie_deepseek41_router_weight_view v;
        assert(lie_deepseek41_router_weights_view(&catalog, &r, &v));
        r.visual_bias = true;
        if (catalog.layers[layer].ffn_exp_probs_vl.info) {
            assert(lie_deepseek41_router_weights_view(&catalog, &r, &v));
            ++visual;
        } else {
            assert(!lie_deepseek41_router_weights_view(&catalog, &r, &v));
        }
    }
    lie_gguf_close(&file);
    printf("Original header: %u text router weight triples and %u visual biases admitted.\n",
           LIE_DEEPSEEK41_LAYERS, visual);
}

int main(int argc, char **argv) {
    assert(argc <= 2);
    synthetic();
    if (argc == 2)
        original_header(argv[1]);
    return 0;
}
