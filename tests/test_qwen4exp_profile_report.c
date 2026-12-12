/* SPDX-License-Identifier: MIT */
#include "qwen4exp-profile.inc"
#include <assert.h>
#include <string.h>

uint32_t lie_cuda_qwen4exp_dense_q8_decode_profile(void) {
    return 32u;
}

int main(void) {
    lie_qwen4exp_dispatch_profile profile = {0};
    lie_cuda_qwen4exp_weights_state weights = {0};
    lie_qwen4exp_graph_profile graphs = {0};
    const uint32_t ids[] = {
        LIE_Q4_PATH_HC_COMPLETE_PREFILL,
        LIE_Q4_PATH_HC_F16_SUBSET_PREFILL,
        LIE_Q4_PATH_Q8_QSA_PREFILL,
        LIE_Q4_PATH_F16_HC_INPUT_REUSE_PREFILL,
        UINT32_MAX,
    };
    for (size_t i = 0; i < sizeof(ids) / sizeof(*ids); ++i) {
        const uint32_t key[] = {LIE_CUDA_QMM_PREFILL, 0, 2048, 320, 10240,
                                ids[i], ids[i] == UINT32_MAX ? UINT32_MAX : LIE_Q4_FP8_NON_Q8,
                                64, 1, 0};
        lie_qwen4exp_profile_record(&profile, key);
    }

    FILE *report = tmpfile();
    assert(report);
    assert(qwen4exp_profile_write(report, &profile, &weights, &graphs) == LIE_OK);
    assert(fseek(report, 0, SEEK_SET) == 0);
    char json[4096] = {0};
    size_t size = fread(json, 1, sizeof(json) - 1, report);
    assert(size && feof(report) && !ferror(report));
    assert(fclose(report) == 0);
    assert(strstr(json, "\"path\":\"hc_complete_prefill\""));
    assert(strstr(json, "\"path\":\"hc_f16_subset_prefill\""));
    assert(strstr(json, "\"path\":\"q8_qsa_prefill\""));
    assert(strstr(json, "\"path\":\"f16_hc_input_reuse_prefill\""));
    assert(strstr(json, "\"path\":\"unknown\",\"fp8_reason\":\"unknown\""));
    return 0;
}
