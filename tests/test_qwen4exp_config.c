/* SPDX-License-Identifier: MIT */
#include "qwen4exp_config_fixture.h"
#include <math.h>
#include <stdio.h>

static size_t checks;
static lie_qwen4exp_config parse(config_fixture *f) {
    lie_model_metadata view = config_view(f);
    lie_qwen4exp_config c;
    lie_error error;
    assert(lie_qwen4exp_config_read(&view, 1, &c, &error) == LIE_OK);
    assert(!error.message[0]); ++checks; return c;
}
static void refuse(config_fixture *f, const char *expected) {
    lie_model_metadata view = config_view(f);
    lie_qwen4exp_config c, original;
    lie_error error;
    memset(&c, 0xa5, sizeof(c)); memcpy(&original, &c, sizeof(c));
    assert(lie_qwen4exp_config_read(&view, 1, &c, &error) == LIE_INVALID);
    assert(!memcmp(&c, &original, sizeof(c)));
    assert(!strcmp(error.message, expected));
    assert(lie_qwen4exp_config_read(&view, 1, &c, NULL) == LIE_INVALID);
    assert(!memcmp(&c, &original, sizeof(c))); ++checks;
}

int main(void) {
    config_fixture f;
    for (int ple = 0; ple <= 1; ++ple) for (int predictor = 0; predictor <= 1; ++predictor) {
        config_fixture_init(&f, ple, predictor);
        lie_qwen4exp_config c = parse(&f);
        assert(c.hidden == 2560 && c.trunk_layers == 48 && c.predictor_layers == (uint32_t)predictor);
        assert(c.ple_present == (uint32_t)ple && c.ple_layer == (ple ? 2u : UINT32_MAX));
        assert(c.full_attention_layers == 12 && c.recurrent_layers == 36);
        assert(c.rms_epsilon == (double)(float)1e-6);
        assert(c.vocabulary == 0 && c.down_physical_width == 640 && c.down_logical_width == 640);
        for (uint32_t i = 0; i < 48; ++i) assert(lie_qwen4exp_config_is_linear(&c, i) == ((i + 1) % 4 != 0));
        assert(!lie_qwen4exp_config_is_linear(&c, 48));
        assert(c.ple_table_rows == 0); /* Generic metadata has no physical table descriptor. */
        if (ple) {
            assert(c.ple_heads == 16 && c.ple_rows == 1600048);
            assert(c.ple_layer_multipliers[0] == UINT64_C(0xffffffffff));
            memset(&f, 0, sizeof(f)); /* The completed descriptor owns its values. */
            assert(c.ple_head_offsets[15] == 1500045 && c.ple_head_vocab_sizes[15] == 100003);
        }
    }
    config_fixture_init(&f, 0, 0);
    *config_entry_at(&f, "qwen4exp.nextn_predict_layers") = config_value(LIE_METADATA_ABSENT);
    *config_entry_at(&f, "qwen4exp.attention.value_length") = config_value(LIE_METADATA_ABSENT);
    assert(parse(&f).attention_value_length == 256);
    config_set_u(&f, "qwen4exp.vocab_size", UINT64_MAX); /* Not a geometry admission key. */
    assert(parse(&f).vocabulary == 0);
    config_set_u(&f, "qwen4exp.context_length", INT32_MAX);
    assert(parse(&f).context_length == INT32_MAX);
    config_set_u(&f, "qwen4exp.context_length", (uint64_t)INT32_MAX + 1);
    refuse(&f, "qwen4exp metadata describes an unsupported shape");
    config_set_u(&f, "qwen4exp.context_length", UINT64_MAX);
    refuse(&f, "missing or invalid GGUF integer qwen4exp.context_length");
    config_fixture_init(&f, 1, 1);
    f.sections[0] = 0;
    config_set_u(&f, "qwen4exp.ssm.state_size", 0);
    refuse(&f, "invalid mRoPE axis dimension"); /* Keep the first error. */
    config_fixture_init(&f, 1, 1);
    config_set_f(&f, "qwen4exp.rope.freq_base", INFINITY);
    refuse(&f, "missing or invalid GGUF float qwen4exp.rope.freq_base");
    config_fixture_init(&f, 1, 1);
    f.vocabs[0] = UINT32_MAX; f.offsets[0] = 1;
    refuse(&f, "PLE head range does not fit a 32-bit row index");
    config_fixture_init(&f, 1, 1);
    f.layers[0] = 3;
    refuse(&f, "PLE layer must be a linear attention layer");
    lie_model_metadata view = config_view(&f); lie_qwen4exp_config c;
    assert(lie_qwen4exp_config_read(&view, 0, &c, NULL) == LIE_OK);
    config_fixture_init(&f, 1, 1);
    lie_metadata_value *v = config_entry_at(&f, "qwen4exp.ple.layer_multipliers");
    v->value.unsigned_array = NULL;
    refuse(&f, "invalid model metadata array view qwen4exp.ple.layer_multipliers");
    config_fixture_init(&f, 1, 1);
    int64_t signed_sections[4] = {11, 11, 10, -1};
    v = config_entry_at(&f, "qwen4exp.rope.dimension_sections");
    *v = config_value(LIE_METADATA_I64_ARRAY); v->value.signed_array = signed_sections; v->count = 4;
    refuse(&f, "negative GGUF array value qwen4exp.rope.dimension_sections");
    config_fixture_init(&f, 0, 0);
    v = config_entry_at(&f, "general.architecture");
    v->value.string = "qwen4exp\0other"; v->count = 14;
    refuse(&f, "GGUF architecture is not qwen4exp");
    view.abi_version = 0;
    memset(&c, 0, sizeof(c)); c.hidden = 123;
    assert(lie_qwen4exp_config_read(&view, 1, &c, NULL) == LIE_INVALID && c.hidden == 123);
    view = config_view(&f); view.find = NULL;
    assert(lie_qwen4exp_config_read(&view, 1, &c, NULL) == LIE_INVALID && c.hidden == 123);
    assert(lie_qwen4exp_config_read(NULL, 1, &c, NULL) == LIE_INVALID && c.hidden == 123);
    view = config_view(&f);
    assert(lie_qwen4exp_config_read(&view, 4, &c, NULL) == LIE_INVALID && c.hidden == 123);
    assert(lie_qwen4exp_config_read(&view, 1, NULL, NULL) == LIE_INVALID);
    assert(!lie_qwen4exp_config_is_linear(NULL, 0));
    config_fixture_q2(&f, 1); view = config_view(&f);
    assert(lie_qwen4exp_config_read(&view, LIE_QWEN4EXP_REQUIRE_TRUNK | LIE_QWEN4EXP_PADDED_Q2, &c, NULL) == LIE_OK);
    assert(c.down_logical_width == 640 && c.down_physical_width == 768 && c.rope_sections[0] == 11);
    refuse(&f, "missing GGUF array qwen4exp.rope.dimension_sections");
    config_set_string(&f, "ds4.qwen4.ngram.source_revision", "unknown");
    assert(lie_qwen4exp_config_read(&view, LIE_QWEN4EXP_REQUIRE_TRUNK | LIE_QWEN4EXP_PADDED_Q2, &c, NULL) == LIE_INVALID);
    printf("C17 Qwen metadata: %zu admission cases and borrowed-view/atomic-output controls passed (NOT INFERENCE).\n", checks);
    return 0;
}
