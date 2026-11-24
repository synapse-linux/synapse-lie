/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_token_io.h"
#include <assert.h>
#include <stdio.h>

typedef struct {
    const lie_deepseek41_readout_buffers *buffers;
    uint32_t calls, fail_at, rows, stride;
} recorder;

bool lie_hip_deepseek41_hc_collapse(const lie_deepseek41_hc_prepare_request *p,
    const lie_deepseek41_hc_collapse_buffers *b, void *stream) {
    recorder *r = stream;
    lie_deepseek41_hc_collapse_plan geometry;
    assert(r->calls == 0 && p->rows == r->rows && b == &r->buffers->hc);
    assert(lie_deepseek41_hc_collapse_bind(p, b, &geometry) && geometry.prior_stride == r->stride);
    return ++r->calls != r->fail_at;
}

bool lie_hip_deepseek41_rms(const lie_deepseek41_rms_request *p,
    const lie_deepseek41_dense_buffers *b, void *stream) {
    recorder *r = stream;
    assert(r->calls == 1u && p->rows == r->rows && p->weighted && p->round_bf16);
    assert(b->input.data == r->buffers->hc.collapsed.data && b->weights.data == r->buffers->norm.data);
    assert(b->output.data == r->buffers->normalized.data);
    return ++r->calls != r->fail_at;
}

bool lie_hip_deepseek41_dense(const lie_deepseek41_dense_request *p,
    const lie_deepseek41_dense_buffers *b, void *stream) {
    recorder *r = stream;
    assert(r->calls == 2u && p->rows == r->rows && p->type == LIE_GGUF_Q8_0 && !p->round_bf16);
    assert(p->inputs == LIE_DEEPSEEK41_HIDDEN && p->outputs == LIE_DEEPSEEK41_VOCABULARY);
    assert(b->input.data == r->buffers->normalized.data && b->output.data == r->buffers->logits.data);
    assert(b->weights.data == r->buffers->head.data);
    return ++r->calls != r->fail_at;
}

static lie_deepseek41_device_span span(uintptr_t *cursor, size_t bytes) {
    const lie_deepseek41_device_span v = {(void *)*cursor, bytes};
    *cursor += (bytes + 63u) & ~(size_t)63u;
    return v;
}

static void fixture(lie_deepseek41_gguf_catalog *c, lie_gguf_tensor_info tensor[3]) {
    const uint32_t width = LIE_DEEPSEEK41_HIDDEN, vocab = LIE_DEEPSEEK41_VOCABULARY;
    tensor[0] = (lie_gguf_tensor_info){.type = LIE_GGUF_F16, .rank = 2u, .dimensions = {width, vocab},
                                    .data_bytes = (uint64_t)width * vocab * sizeof(uint16_t)};
    tensor[1] = (lie_gguf_tensor_info){.type = LIE_GGUF_F32, .rank = 1u, .dimensions = {width},
                                    .data_bytes = width * sizeof(float)};
    tensor[2] = (lie_gguf_tensor_info){.type = LIE_GGUF_Q8_0, .rank = 2u, .dimensions = {width, vocab},
                                    .data_bytes = (uint64_t)vocab * (width / 32u) * 34u};
    *c = (lie_deepseek41_gguf_catalog){
        .abi_version = LIE_DEEPSEEK41_GGUF_ABI, .struct_bytes = sizeof(*c),
        .config = {.hidden = width, .vocabulary = vocab, .hyper_connections = LIE_DEEPSEEK41_HC_CHANNELS},
        .token_embedding.info = &tensor[0], .output_norm.info = &tensor[1], .output.info = &tensor[2]
    };
}

static void test_embedding(const lie_deepseek41_gguf_catalog *c, size_t bytes) {
    uintptr_t cursor = 0x100000u;
    lie_deepseek41_embed_request r = {.rows = 7u};
    const size_t flat = r.rows * LIE_DEEPSEEK41_HIDDEN * sizeof(float);
    lie_deepseek41_embed_buffers b = {
        .tokens = span(&cursor, r.rows * sizeof(int32_t)), .embedding = span(&cursor, bytes),
        .residual = span(&cursor, flat * LIE_DEEPSEEK41_HC_CHANNELS)
    };
    lie_gpu_launch_grid grid;
    assert(lie_deepseek41_embed_bind(c, &r, &b, &grid));
    assert(grid.x * grid.threads == r.rows * LIE_DEEPSEEK41_HIDDEN);
    b.tokens.bytes -= 1;
    assert(!lie_deepseek41_embed_bind(c, &r, &b, &grid));
    r.visual = true;
    b.embedding = (lie_deepseek41_device_span){0};
    b.tokens = (lie_deepseek41_device_span){0};
    assert(!lie_deepseek41_embed_bind(c, &r, &b, &grid));
    b.visual_rows = span(&cursor, flat);
    assert(lie_deepseek41_embed_bind(c, &r, &b, &grid));
    b.visual_rows.data = b.residual.data;
    assert(!lie_deepseek41_embed_bind(c, &r, &b, &grid));
}

static void test_readout(const lie_deepseek41_gguf_catalog *c, const lie_gguf_tensor_info tensor[3],
    uint32_t rows, lie_deepseek41_hc_previous pre) {
    uintptr_t cursor = 0x100000u;
    const uint32_t stride = pre == LIE_DEEPSEEK41_HC_PRE_ONLY ? 4u : 24u;
    const size_t flat = rows * LIE_DEEPSEEK41_HIDDEN * sizeof(float);
    const lie_deepseek41_readout_request p = {rows, pre};
    lie_deepseek41_readout_buffers b = {
        .hc = {span(&cursor, 4u * flat), span(&cursor, rows * stride * sizeof(float)), span(&cursor, flat)},
        .norm = span(&cursor, tensor[1].data_bytes), .head = span(&cursor, tensor[2].data_bytes),
        .normalized = span(&cursor, flat), .logits = span(&cursor, rows * LIE_DEEPSEEK41_VOCABULARY * sizeof(float))
    };
    recorder r = {.buffers = &b, .rows = rows, .stride = stride};
    assert(lie_hip_deepseek41_readout(c, &p, &b, &r) && r.calls == 3u);
    r.calls = 0u;
    r.fail_at = 2u;
    assert(!lie_hip_deepseek41_readout(c, &p, &b, &r) && r.calls == 2u);
    r.calls = 0u;
    b.hc.prior.bytes -= 1;
    assert(!lie_hip_deepseek41_readout(c, &p, &b, &r) && r.calls == 0u);
    b.hc.prior.bytes += 1;
    b.logits.data = b.hc.residual.data;
    assert(!lie_hip_deepseek41_readout(c, &p, &b, &r) && r.calls == 0u);
}

static void original_header(const char *path) {
    lie_gguf_file *f = NULL;
    lie_error error = {0};
    lie_deepseek41_gguf_catalog c;
    assert(lie_gguf_open(path, &f, &error) == LIE_OK);
    assert(lie_deepseek41_gguf_catalog_read(f, &c, &error) == LIE_OK);
    lie_deepseek41_token_weight_view actual;
    assert(lie_deepseek41_token_weights_view(&c, &actual));
    printf("Original header: F16 embedding %llu bytes, F32 norm %llu bytes, Q8_0 head %llu bytes.\n",
           (unsigned long long)actual.embedding->data_bytes, (unsigned long long)actual.norm->data_bytes,
           (unsigned long long)actual.head->data_bytes);
    lie_gguf_close(&f);
}

int main(int argc, char **argv) {
    assert(argc <= 2);
    lie_deepseek41_gguf_catalog c;
    lie_gguf_tensor_info tensor[3];
    fixture(&c, tensor);
    test_embedding(&c, tensor[0].data_bytes);
    test_readout(&c, tensor, 1u, LIE_DEEPSEEK41_HC_PRE_ONLY);
    test_readout(&c, tensor, 7u, LIE_DEEPSEEK41_HC_SPLIT);
    if (argc == 2)
        original_header(argv[1]);
    return 0;
}
