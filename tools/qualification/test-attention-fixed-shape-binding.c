/* SPDX-License-Identifier: MIT */
/* Synthetic host addresses only: never initialize HIP or read a model. */
#include "attention-fixed-shape-binding.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>

static unsigned accepted, rejected, graph_rejected, byte_rejected, guarded_cases;
static lie_aq_view view(unsigned index, size_t bytes) {
    lie_aq_view v = {(const void *)(uintptr_t)(UINT64_C(0x100000000) +
        (uint64_t)index * UINT64_C(0x40000000)), bytes};
    return v;
}
static void rope_pointers(lie_aq_binding *b) {
    b->rope_value.positions =
        (const int32_t *)b->views[LIE_AQ_ROPE_POSITIONS].data;
    b->rope_value.lie_frequencies =
        (const float *)b->views[LIE_AQ_ROPE_FREQUENCIES].data;
}
static lie_aq_binding binding(uint32_t rows, uint32_t position, unsigned mode) {
#ifdef __cplusplus
    lie_aq_binding b = {};
#else
    lie_aq_binding b = {0};
#endif
    b.rows = rows; b.position_value = position; b.kv_rows = rows + position;
    b.theta = 1000000.0f; b.eps = 0.000001f;
    b.rope_value = lie_qwen_device_rope_default();
    b.views[LIE_AQ_WEIGHTS] = view(0, (size_t)13312 * 80 * 34);
    b.views[LIE_AQ_INPUT] = view(1, (size_t)rows * 2560 * 2);
    b.views[LIE_AQ_Q_GAMMA] = view(2, 256 * sizeof(float));
    b.views[LIE_AQ_K_GAMMA] = view(3, 256 * sizeof(float));
    b.views[LIE_AQ_QUERY] = view(4, (size_t)rows * 6144 * sizeof(float));
    b.views[LIE_AQ_GATE] = view(5, (size_t)rows * 6144 * sizeof(float));
    b.views[LIE_AQ_KEYS] = view(6, (size_t)b.kv_rows * 512 * 2);
    b.views[LIE_AQ_VALUES] = view(7, (size_t)b.kv_rows * 512 * 2);
    b.views[LIE_AQ_POSITION] = view(8, sizeof(uint32_t));
    if (mode) {
        b.views[LIE_AQ_ROPE] = view(9, sizeof(lie_qwen_device_rope));
        b.rope_value.delta = -7;
    }
    if (mode >= 2) {
        b.rope_value.prefix_length = position + rows / 2;
        b.views[LIE_AQ_ROPE_POSITIONS] =
            view(10, (size_t)b.rope_value.prefix_length * 3 * sizeof(int32_t));
        b.views[LIE_AQ_ROPE_FREQUENCIES] = view(11, 32 * sizeof(float));
        b.rope_value.lie_attention = 0.875f;
        b.rope_value.lie_rotary_dim = mode == 2 ? 64 : 32;
        rope_pointers(&b);
    }
    return b;
}
static void reject(const lie_aq_binding *b) {
    assert(!lie_aq_valid(b)); ++rejected;
}
static void payload(const lie_aq_binding *b, unsigned char args[12][72],
                    const void *pointers[12]) {
    memset(args, 0, 12 * 72);
    for (unsigned i=0; i<12; ++i) pointers[i] = args[i];
    memcpy(args[0], &b->views[LIE_AQ_WEIGHTS].data, 8);
    memcpy(args[1], &b->views[LIE_AQ_INPUT].data, 8);
    const size_t rows = b->rows, m = 13312, k = 2560;
    memcpy(args[3], &rows, 8); memcpy(args[4], &m, 8); memcpy(args[5], &k, 8);
    /* Independent literal ABI placement; do not call the production encoder. */
    const unsigned fields[] = {LIE_AQ_Q_GAMMA,LIE_AQ_K_GAMMA,LIE_AQ_QUERY,
        LIE_AQ_GATE,LIE_AQ_KEYS,LIE_AQ_VALUES,LIE_AQ_POSITION};
    for (unsigned i=0; i<7; ++i) memcpy(args[11]+8*i,&b->views[fields[i]].data,8);
    memcpy(args[11]+56, &b->theta, 4); memcpy(args[11]+60, &b->eps, 4);
    memcpy(args[11]+64, &b->views[LIE_AQ_ROPE].data, 8);
}
int main(void) {
    assert(sizeof(void *) == 8 && sizeof(size_t) == 8);
    assert(sizeof(lie_qwen_attention_projection_output) == 72);
    assert(offsetof(lie_qwen_attention_projection_output, position) == 48);
    assert(offsetof(lie_qwen_attention_projection_output, theta) == 56);
    assert(offsetof(lie_qwen_attention_projection_output, eps) == 60);
    assert(offsetof(lie_qwen_attention_projection_output, rope) == 64);
    for (uint32_t rows=1024; rows<=8192; ++rows) {
        for (unsigned mode=0; mode<4; ++mode) {
            lie_aq_binding b = binding(rows, 7, mode), saved = b;
            assert(lie_aq_valid(&b)); ++accepted;
            assert(!memcmp(&saved, &b, sizeof(b)));
        }
    }
    const uint32_t rows[] = {1024,1025,1151,1152,2047,2048,2049,4095,4096,4097,8191,8192};
    const uint32_t positions[] = {0,3,4093,131071,262144};
    for (unsigned i=0; i<sizeof(rows)/sizeof(rows[0]); ++i)
        for (unsigned j=0; j<sizeof(positions)/sizeof(positions[0]); ++j)
            for (unsigned mode=0; mode<4; ++mode) {
                lie_aq_binding b = binding(rows[i], positions[j], mode);
                assert(lie_aq_valid(&b)); ++accepted;
            }
    /* Exact full-fixture metadata: logical capacity plus three untouched
     * canary rows in each borrowed physical span, including the maximum end.
     * These are opaque CPU address identities, never allocated/device memory. */
    const uint32_t full_cases[][3] = {
        {1024,0,0},{1025,1,2},{2048,0,2},{2049,262144,2},
        {4096,4096,0},{6144,131072,2},{8192,262144,2}
    };
    for (unsigned i=0; i<sizeof(full_cases)/sizeof(full_cases[0]); ++i) {
        lie_aq_binding guarded = binding(full_cases[i][0],full_cases[i][1],full_cases[i][2]);
        const size_t padded = ((size_t)guarded.rows+127)/128*128+1;
        guarded.views[LIE_AQ_QUERY].bytes = padded*6144*sizeof(float);
        guarded.views[LIE_AQ_GATE].bytes = padded*6144*sizeof(float);
        guarded.views[LIE_AQ_KEYS].bytes = ((size_t)guarded.kv_rows+3)*512*2;
        guarded.views[LIE_AQ_VALUES].bytes = ((size_t)guarded.kv_rows+3)*512*2;
        assert(lie_aq_valid(&guarded)); ++accepted; ++guarded_cases;
        unsigned char bytes[12][72]; const void *args[12]; payload(&guarded,bytes,args);
        const uint32_t grid[] = {(guarded.rows+127)/128,52,1}, block[] = {256,1,1};
        assert(lie_aq_graph_node(&guarded,args,12,grid,block,0));
        if (guarded.kv_rows==LIE_AQ_MAX_KV_ROWS) {
            guarded.kv_rows+=3;
            reject(&guarded); /* Reproduce the old fixture-only failure. */
        }
    }
    const lie_aq_binding base = binding(2049, 13, 2);
    lie_aq_binding b;
    reject(NULL);
#define BAD(statement) do { b=base; statement; reject(&b); } while(0)
    BAD(b.rows=0); BAD(b.rows=1023); BAD(b.rows=8193); BAD(b.rows=UINT32_MAX);
    BAD(b.position_value=LIE_AQ_MAX_POSITION+1);
    BAD(b.kv_rows=b.position_value+b.rows-1);
    BAD(b.kv_rows=LIE_AQ_MAX_KV_ROWS+1);
    BAD(b.theta=0); BAD(b.theta=-1); BAD(b.theta=INFINITY); BAD(b.theta=NAN);
    BAD(b.eps=0); BAD(b.eps=-1); BAD(b.eps=INFINITY); BAD(b.eps=NAN);
    BAD(b.rope_value.prefix_length=b.kv_rows+1);
    BAD(b.rope_value.positions=NULL);
    BAD(b.rope_value.lie_frequencies=NULL);
    BAD(b.rope_value.lie_attention=0); BAD(b.rope_value.lie_attention=NAN);
    BAD(b.rope_value.prefix_length=0);
    BAD(b.views[LIE_AQ_ROPE].data=NULL);
    BAD(b.views[LIE_AQ_ROPE_POSITIONS].data=NULL);
    for (unsigned i=0; i<LIE_AQ_VIEWS; ++i) {
        BAD(b.views[i].bytes--);
        BAD(b.views[i].bytes=SIZE_MAX);
        BAD(b.views[i].data=(const void *)((uintptr_t)b.views[i].data+1);
            rope_pointers(&b));
        BAD(b.views[i].data=NULL);
        for (unsigned j=0; j<LIE_AQ_VIEWS; ++j) if (i!=j)
            BAD(b.views[i].data=b.views[j].data; rope_pointers(&b));
    }
    for (unsigned mode=0; mode<4; ++mode) {
        b = binding(2049,13,mode);
        unsigned char bytes[12][72]; const void *args[12];
        payload(&b,bytes,args);
        uint32_t grid[] = {17,52,1}, block[] = {256,1,1};
        assert(lie_aq_graph_node(&b,args,12,grid,block,0));
        for (unsigned i=0; i<12; ++i) for (unsigned byte=0; byte<(i==11?72u:8u); ++byte) {
            bytes[i][byte] ^= 1;
            assert(!lie_aq_graph_node(&b,args,12,grid,block,0));
            ++graph_rejected; ++byte_rejected;
            bytes[i][byte] ^= 1;
        }
        for (unsigned i=0; i<12; ++i) {
            const void *saved = args[i]; args[i]=NULL;
            assert(!lie_aq_graph_node(&b,args,12,grid,block,0)); ++graph_rejected;
            args[i]=saved;
        }
        for (size_t n=0; n<=13; ++n) if (n!=12) {
            assert(!lie_aq_graph_node(&b,args,n,grid,block,0)); ++graph_rejected;
        }
        for (unsigned dim=0; dim<3; ++dim) {
            ++grid[dim]; assert(!lie_aq_graph_node(&b,args,12,grid,block,0)); --grid[dim];
            ++block[dim]; assert(!lie_aq_graph_node(&b,args,12,grid,block,0)); --block[dim];
            graph_rejected+=2;
        }
        assert(!lie_aq_graph_node(&b,args,12,grid,block,16)); ++graph_rejected;
        assert(!lie_aq_graph_node(NULL,args,12,grid,block,0)); ++graph_rejected;
        assert(!lie_aq_graph_node(&b,NULL,12,grid,block,0)); ++graph_rejected;
        assert(!lie_aq_graph_node(&b,args,12,NULL,block,0)); ++graph_rejected;
        assert(!lie_aq_graph_node(&b,args,12,grid,NULL,0)); ++graph_rejected;
    }
#undef BAD
    printf("{\"passed\":true,\"synthetic_host_fixture\":true,\"GPU_used\":false,"
        "\"model_inference\":false,\"valid_bindings\":%u,\"binding_refusals\":%u,"
        "\"graph_refusals\":%u,\"argument_byte_refusals\":%u,\"full_guarded_cases\":%u}\n",
        accepted,rejected,graph_rejected,byte_rejected,guarded_cases);
    return 0;
}
