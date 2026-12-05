/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/gguf.h"
#include "lie/qwen_hc_up_tile12.h"
#include <assert.h>

int main(void) {
    _Alignas(64) uint8_t original[64] = {0};
    lie_gpu_weight_mirror_source source = {0};
    assert(lie_qwen_hc_up_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 10240, 320, 1, original, 1, &source));
    assert(source.source == original && source.source_bytes == 6553600 && source.mirror_bytes == 6594560);
    assert(source.generation == 1 && source.layout == LIE_HC_UP_TILE12_LAYOUT && source.alignment == 64);
    assert(!lie_qwen_hc_up_tile12_source(LIE_GGUF_F16, LIE_GGUF_F32, 10240, 320, 1, original, 2, &source));
    assert(!lie_qwen_hc_up_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 320, 10240, 1, original, 2, &source));
    assert(!lie_qwen_hc_up_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 10240, 320, 1, original + 1, 2, &source));
    assert(!lie_qwen_hc_up_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 10240, 320, 2, original, 2, &source));
    assert(!lie_qwen_hc_up_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 10240, 320, 1, original, 0, &source));
    assert(source.generation == 1);
}
