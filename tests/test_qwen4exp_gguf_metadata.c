/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen4exp_gguf.h"
#include "lie/qwen_gguf_catalog.h"
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    unsigned char bytes[8192];
    size_t length;
    uint32_t metadata_count;
} fixture;

static void put_bytes(fixture *f, const void *src, size_t bytes) {
    assert(bytes <= sizeof(f->bytes) - f->length);
    memcpy(f->bytes + f->length, src, bytes);
    f->length += bytes;
}

static void put_u32(fixture *f, uint32_t value) {
    unsigned char b[4] = {(unsigned char)value, (unsigned char)(value >> 8),
        (unsigned char)(value >> 16), (unsigned char)(value >> 24)};
    put_bytes(f, b, sizeof(b));
}

static void put_u64(fixture *f, uint64_t value) {
    unsigned char b[8];
    for (unsigned i = 0; i < 8; ++i) b[i] = (unsigned char)(value >> (8 * i));
    put_bytes(f, b, sizeof(b));
}

static void put_string(fixture *f, const char *value) {
    size_t bytes = strlen(value);
    put_u64(f, bytes);
    put_bytes(f, value, bytes);
}

static void metadata_key(fixture *f, const char *key, uint32_t type) {
    put_string(f, key);
    put_u32(f, type);
    ++f->metadata_count;
}

static void metadata_u32(fixture *f, const char *key, uint32_t value) {
    metadata_key(f, key, LIE_GGUF_UINT32);
    put_u32(f, value);
}

static void metadata_u64(fixture *f, const char *key, uint64_t value) {
    metadata_key(f, key, LIE_GGUF_UINT64);
    put_u64(f, value);
}

static void metadata_f32(fixture *f, const char *key, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    metadata_key(f, key, LIE_GGUF_FLOAT32);
    put_u32(f, bits);
}

static void metadata_string(fixture *f, const char *key, const char *value) {
    metadata_key(f, key, LIE_GGUF_STRING);
    put_string(f, value);
}

static void metadata_u32_array(fixture *f, const char *key,
                               const uint32_t *values, size_t count) {
    metadata_key(f, key, LIE_GGUF_ARRAY);
    put_u32(f, LIE_GGUF_UINT32);
    put_u64(f, count);
    for (size_t i = 0; i < count; ++i) put_u32(f, values[i]);
}

static void metadata_u64_array(fixture *f, const char *key,
                               const uint64_t *values, size_t count) {
    metadata_key(f, key, LIE_GGUF_ARRAY);
    put_u32(f, LIE_GGUF_UINT64);
    put_u64(f, count);
    for (size_t i = 0; i < count; ++i) put_u64(f, values[i]);
}

static void metadata_fixture(fixture *f, uint32_t context_length, int q4_profile) {
    memset(f, 0, sizeof(*f));
    f->length = 24;
    memcpy(f->bytes, "GGUF", 4);
    f->bytes[4] = 3;
    f->bytes[8] = 1; /* One minimal tensor descriptor. */

    metadata_string(f, "general.architecture", "qwen4exp");
    metadata_u32(f, "qwen4exp.block_count", 49);
    metadata_u32(f, "qwen4exp.nextn_predict_layers", 1);
    metadata_u32(f, "qwen4exp.embedding_length", 2560);
    metadata_u32(f, "qwen4exp.context_length", context_length);
    metadata_u32(f, "qwen4exp.vocab_size", 248046);
    metadata_f32(f, "qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6f);
    metadata_u32(f, "qwen4exp.hyper_connection.count", 4);
    metadata_u32(f, "qwen4exp.hyper_connection.low_rank", 320);
    metadata_u32(f, "qwen4exp.full_attention_interval", 4);
    metadata_u32(f, "qwen4exp.attention.head_count", 24);
    metadata_u32(f, "qwen4exp.attention.head_count_kv", 2);
    metadata_u32(f, "qwen4exp.attention.key_length", 256);
    metadata_u32(f, "qwen4exp.attention.value_length", 256);
    metadata_u32(f, "qwen4exp.rope.dimension_count", 64);
    metadata_f32(f, "qwen4exp.rope.freq_base", 10000000.0f);
    if (q4_profile) {
        metadata_string(f, "general.name", "Qwen3.8-Flash-Next Q40Routed (converted fast-pack)");
    } else {
        metadata_u32(f, "ds4.qwen4.down.logical_input", 640);
        metadata_u32(f, "ds4.qwen4.down.physical_input", 768);
    }
    metadata_string(f, "ds4.qwen4.ngram.source_repository",
                    "Qwen/Qwen3.8-Flash-Next");
    metadata_string(f, "ds4.qwen4.ngram.source_revision",
                    "de4b8e4d43b917e7706784d8bb445c9af86a3540");
    metadata_u32(f, "qwen4exp.attention.indexer.head_count", 4);
    metadata_u32(f, "qwen4exp.attention.indexer.key_length", 128);
    metadata_u32(f, "qwen4exp.attention.indexer.top_k", 2048);
    uint32_t ratios[49];
    for (uint32_t i = 0; i < 48; ++i) ratios[i] = (i + 1) % 4 == 0 ? 4 : 0;
    ratios[48] = 4;
    metadata_u32_array(f, "qwen4exp.attention.compress_ratios", ratios, 49);
    metadata_u32(f, "qwen4exp.ssm.conv_kernel", 4);
    metadata_u32(f, "qwen4exp.ssm.state_size", 128);
    metadata_u32(f, "qwen4exp.ssm.group_count", 16);
    metadata_u32(f, "qwen4exp.ssm.time_step_rank", 48);
    metadata_u32(f, "qwen4exp.ssm.inner_size", 6144);
    metadata_u32(f, "qwen4exp.expert_count", 512);
    metadata_u32(f, "qwen4exp.expert_used_count", 10);
    metadata_u32(f, "qwen4exp.expert_feed_forward_length", 640);
    metadata_u32(f, "qwen4exp.expert_shared_feed_forward_length", 640);
    uint32_t ple_layer[1] = {2};
    metadata_u32_array(f, "qwen4exp.ple.layers", ple_layer, 1);
    metadata_u32(f, "qwen4exp.ple.ngram_size", 3);
    metadata_u32(f, "qwen4exp.ple.heads_per_ngram", 8);
    metadata_u32(f, "qwen4exp.ple.conv_kernel", 4);
    metadata_u32(f, "qwen4exp.ple.eos_token_id", 248044);
    metadata_u32(f, "qwen4exp.embedding_length_per_layer_input", 160);
    uint64_t multipliers[3] = {UINT64_C(0xffffffffff), 123457, 7654321};
    metadata_u64_array(f, "qwen4exp.ple.layer_multipliers", multipliers, 3);
    uint64_t offsets[16], vocab_sizes[16];
    for (size_t i = 0; i < 15; ++i) {
        offsets[i] = i * 100003;
        vocab_sizes[i] = 100003;
    }
    offsets[15] = UINT64_C(319901443);
    vocab_sizes[15] = 100003;
    metadata_u64_array(f, "qwen4exp.ple.head_offsets", offsets, 16);
    metadata_u64_array(f, "qwen4exp.ple.head_vocab_sizes", vocab_sizes, 16);
    metadata_u64(f, "qwen4exp.ple.row_count", UINT64_C(320001536));
    metadata_u32(f, "qwen4exp.ple.row_dimension", 160);

    put_u64(f, 10); /* tensor name bytes */
    put_bytes(f, "meta.probe", 10);
    put_u32(f, 1); /* rank */
    put_u64(f, 1); /* dimensions */
    put_u32(f, LIE_GGUF_F32);
    put_u64(f, 0); /* offset relative to aligned data start */
    for (size_t i = 0; i < 8; ++i)
        f->bytes[16 + i] = (unsigned char)((uint64_t)f->metadata_count >> (8 * i));
    size_t data_offset = (f->length + 31u) & ~(size_t)31u;
    assert(data_offset + 4 <= sizeof(f->bytes));
    memset(f->bytes + f->length, 0, data_offset - f->length + 4);
    f->length = data_offset + 4;
}

static void write_all(int fd, const void *data, size_t bytes) {
    const unsigned char *p = data;
    while (bytes) {
        ssize_t n = write(fd, p, bytes);
        assert(n > 0);
        p += (size_t)n;
        bytes -= (size_t)n;
    }
}

static void run_fixture(uint32_t context_length, int expected_success) {
    fixture data;
    metadata_fixture(&data, context_length, 0);
    char path[] = "/tmp/lie-qwen4exp-metadata-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    write_all(fd, data.bytes, data.length);
    assert(close(fd) == 0);

    lie_gguf_file *file = NULL;
    lie_error error = {{0}};
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    lie_qwen4exp_gguf *trunk = NULL;
    assert(lie_qwen4exp_gguf_open(file, &trunk, &error) == LIE_INVALID);
    assert(trunk == NULL && strstr(error.message, "Missing Qwen4Exp routed gate tensor"));
    lie_qwen4exp_config config, original;
    memset(&config, 0x5a, sizeof(config));
    memcpy(&original, &config, sizeof(config));
    lie_status status = lie_qwen4exp_gguf_q2_config_read(file, &config, &error);
    if (expected_success) {
        assert(status == LIE_OK);
        assert(config.trunk_layers == 48 && config.stored_layers == 49);
        assert(config.context_length == 262144 && config.vocabulary == 248046);
        assert(config.ple_present && config.ple_layer == 2);
        assert(config.down_logical_width == 640 && config.down_physical_width == 768);
        assert(config.rope_sections[0] == 11 && config.rope_sections[1] == 11 &&
               config.rope_sections[2] == 10 && config.rope_sections[3] == 0);
        assert(config.ple_rows == UINT64_C(320001446));
        assert(config.ple_table_rows == UINT64_C(320001536));
        assert(config.ple_layer_multipliers[0] == UINT64_C(0xffffffffff));
        assert(config.ple_head_offsets[15] == UINT64_C(319901443));
        assert(config.ple_head_vocab_sizes[15] == 100003);
        assert(config.full_attention_layers == 12 && config.recurrent_layers == 36);
    } else {
        assert(status == LIE_UNSUPPORTED);
        assert(memcmp(&config, &original, sizeof(config)) == 0);
        if (context_length != 262144)
            assert(strstr(error.message,
                          "context_length=131072 (expected 262144)") != NULL);
    }
    lie_gguf_close(&file);
    assert(unlink(path) == 0);
}

static void run_q4_fixture(uint32_t context_length, int expected_success) {
    fixture data;
    metadata_fixture(&data, context_length, 1);
    char path[] = "/tmp/lie-qwen4exp-q4-metadata-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    write_all(fd, data.bytes, data.length);
    assert(close(fd) == 0);

    lie_gguf_file *file = NULL;
    lie_error error = {{0}};
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    lie_qwen4exp_config config, original;
    memset(&config, 0x5a, sizeof(config));
    memcpy(&original, &config, sizeof(config));
    lie_status status = lie_qwen4exp_gguf_q4_config_read(file, &config, &error);
    if (expected_success) {
        assert(status == LIE_OK);
        assert(config.trunk_layers == 48 && config.stored_layers == 49);
        assert(config.context_length == 262144 && config.vocabulary == 248046);
        assert(config.ple_present && config.ple_layer == 2);
        assert(config.down_logical_width == 640 && config.down_physical_width == 640);
        assert(config.rope_sections[0] == 11 && config.rope_sections[1] == 11 &&
               config.rope_sections[2] == 10 && config.rope_sections[3] == 0);
        assert(config.ple_table_rows == UINT64_C(320001536));
    } else {
        assert(status == LIE_UNSUPPORTED);
        assert(memcmp(&config, &original, sizeof(config)) == 0);
        assert(strstr(error.message,
                      "context_length=131072 (expected 262144)") != NULL);
    }
    lie_gguf_close(&file);
    assert(unlink(path) == 0);
}

static int inspect_q4_artifact(const char *path) {
    lie_gguf_file *file = NULL;
    lie_error error = {{0}};
    lie_status status = lie_gguf_open(path, &file, &error);
    if (status != LIE_OK) {
        fprintf(stderr, "Q4 GGUF catalog open refused: %s\n", error.message);
        return 1;
    }
    lie_qwen4exp_config config = {0};
    status = lie_qwen4exp_gguf_q4_config_read(file, &config, &error);
    if (status != LIE_OK) {
        fprintf(stderr, "Q4 metadata admission refused: %s\n", error.message);
        lie_gguf_close(&file);
        return 1;
    }
    if (config.trunk_layers != 48 || config.stored_layers != 49 ||
        config.context_length != 262144 || config.down_logical_width != 640 ||
        config.down_physical_width != 640) {
        fprintf(stderr, "Q4 metadata profile differs from the supported geometry\n");
        lie_gguf_close(&file);
        return 1;
    }
    lie_qwen4exp_gguf *trunk = NULL;
    status = lie_qwen4exp_gguf_open(file, &trunk, &error);
    lie_qwen4exp_gguf_close(&trunk);
    lie_gguf_close(&file);
    if (status != LIE_OK) {
        fprintf(stderr, "Q4 trunk descriptor admission refused: %s\n", error.message);
        return 1;
    }
    lie_gguf_reader *reader = NULL;
    lie_qwen_gguf_catalog *catalog = NULL;
    status = lie_gguf_reader_open(path, &reader, &error);
    if (status == LIE_OK)
        status = lie_qwen_gguf_catalog_bind(reader, NULL, &catalog, &error);
    lie_qwen_gguf_catalog_close(&catalog);
    if (reader && lie_gguf_reader_close(&reader, &error) != LIE_OK)
        status = LIE_BACKEND_FAILED;
    if (status != LIE_OK) {
        fprintf(stderr, "Q4 HIP catalogue admission refused: %s\n", error.message);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    assert(argc == 1 || argc == 2);
    run_fixture(262144, 1);
    run_fixture(131072, 0);
    run_q4_fixture(262144, 1);
    run_q4_fixture(131072, 0);
    if (argc == 2 && inspect_q4_artifact(argv[1]) != 0) return 1;
    puts("Qwen Q2/Q4 GGUF pre-device metadata adapters passed; no tensor payload read.");
    return 0;
}
