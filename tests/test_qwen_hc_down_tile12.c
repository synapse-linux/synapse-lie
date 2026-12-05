/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/gguf.h"
#include "lie/qwen_hc_down_tile12.h"
#include <assert.h>

int main(void) {
    lie_qwen_hc_down_tile12_mode mode;
    assert(lie_qwen_hc_down_tile12_mode_parse(NULL, &mode) && mode == LIE_HC_DOWN_TILE12_PREPARED_PACKED);
    assert(lie_qwen_hc_down_tile12_mode_parse("0", &mode) && mode == LIE_HC_DOWN_TILE12_DISABLED);
    assert(lie_qwen_hc_down_tile12_mode_parse("prepared-native", &mode) &&
           mode == LIE_HC_DOWN_TILE12_PREPARED_NATIVE);
    assert(lie_qwen_hc_down_tile12_mode_parse("1", &mode) && mode == LIE_HC_DOWN_TILE12_PREPARED_PACKED);
    assert(!lie_qwen_hc_down_tile12_mode_parse("packed", &mode) && mode == LIE_HC_DOWN_TILE12_PREPARED_PACKED);
    assert(lie_qwen_hc_down_tile12_model_eligible(1, false, false));
    assert(!lie_qwen_hc_down_tile12_model_eligible(8, false, false));
    assert(!lie_qwen_hc_down_tile12_model_eligible(1, true, false));
    assert(!lie_qwen_hc_down_tile12_model_eligible(1, false, true));
    assert(lie_qwen_hc_down_tile12_routed_profile(LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K) == 2);
    assert(lie_qwen_hc_down_tile12_routed_profile(LIE_GGUF_Q4_K, LIE_GGUF_Q4_K, LIE_GGUF_MXFP4) == 4);
    assert(!lie_qwen_hc_down_tile12_routed_profile(LIE_GGUF_IQ2_XXS, LIE_GGUF_Q4_K, LIE_GGUF_Q2_K));
    assert(!lie_qwen_hc_down_tile12_routed_profile(LIE_GGUF_Q4_K, LIE_GGUF_Q4_K, LIE_GGUF_Q4_K));

    _Alignas(64) uint8_t original[64];
    lie_gpu_weight_mirror_source source = {0};
    assert(lie_qwen_hc_down_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 320, 10240, 1, original, 1, &source));
    assert(source.source == original && source.source_bytes == 6553600 && source.mirror_bytes == 6657280);
    assert(source.generation == 1 && source.layout == LIE_HC_DOWN_TILE12_LAYOUT && source.alignment == 64);
    assert(!lie_qwen_hc_down_tile12_source(LIE_GGUF_F16, LIE_GGUF_F32, 320, 10240, 1, original, 2, &source));
    assert(!lie_qwen_hc_down_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 320, 10240, 1, original + 1, 2, &source));
    assert(!lie_qwen_hc_down_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 320, 10240, 2, original, 2, &source));
    assert(!lie_qwen_hc_down_tile12_source(LIE_GGUF_F16, LIE_GGUF_F16, 320, 10240, 1, original, 0, &source));
    assert(source.generation == 1);

    lie_qwen_dense_request request = {LIE_GGUF_F16, 10240, 320, 1, false, 10240};
    assert(lie_qwen_hc_down_tile12_eligible(&request, LIE_QWEN_DENSE_SMALL, true));
    assert(!lie_qwen_hc_down_tile12_eligible(&request, LIE_QWEN_DENSE_F16_BLASLT, true));
    assert(!lie_qwen_hc_down_tile12_eligible(&request, LIE_QWEN_DENSE_SMALL, false));
    request.prefill = true;
    assert(!lie_qwen_hc_down_tile12_eligible(&request, LIE_QWEN_DENSE_SMALL, true));
    request.prefill = false;
    request.rows = 2;
    assert(!lie_qwen_hc_down_tile12_eligible(&request, LIE_QWEN_DENSE_SMALL, true));
    request.rows = 1;
    request.k -= 32;
    assert(!lie_qwen_hc_down_tile12_eligible(&request, LIE_QWEN_DENSE_SMALL, true));
}
