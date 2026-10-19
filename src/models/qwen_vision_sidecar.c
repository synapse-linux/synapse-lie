/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_sidecar.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { HIDDEN = 1152, HEADS = 16, FFN = 4304, MERGE_HIDDEN = 4608 };
enum { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };

static lie_status fail(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}
static lie_status fail_name(lie_error *error, const char *prefix,
                            const char *name) {
    if (error) snprintf(error->message, sizeof(error->message), "%s%s",
                        prefix, name);
    return LIE_INVALID;
}
static const lie_gguf_meta_value *meta(const lie_qwen_vision_sidecar_source *s,
                                       const char *name) {
    return s->metadata(s->context, name);
}
static bool unsigned_equals(const lie_qwen_vision_sidecar_source *s,
                            const char *name, uint64_t expected) {
    uint64_t value = 0;
    return lie_gguf_metadata_as_u64(meta(s, name), &value) && value == expected;
}
static bool string_equals(const lie_qwen_vision_sidecar_source *s,
                          const char *name, const char *expected) {
    const lie_gguf_meta_value *value = meta(s, name);
    const size_t bytes = strlen(expected);
    return value && value->kind == LIE_GGUF_META_STRING &&
           value->count == bytes &&
           memcmp(value->value.string, expected, bytes) == 0;
}
static bool bool_true(const lie_qwen_vision_sidecar_source *s,
                      const char *name) {
    const lie_gguf_meta_value *value = meta(s, name);
    return value && value->kind == LIE_GGUF_META_BOOL &&
           value->value.boolean != 0;
}
static bool normalizes_half(const lie_qwen_vision_sidecar_source *s,
                            const char *name) {
    const lie_gguf_meta_value *value = meta(s, name);
    if (!value || value->kind != LIE_GGUF_META_F64S || value->count != 3)
        return false;
    for (size_t i = 0; i < 3; ++i)
        if (value->value.float_array[i] != 0.5) return false;
    return true;
}
static bool deepstack_disabled(const lie_qwen_vision_sidecar_source *s) {
    const lie_gguf_meta_value *value =
        meta(s, "clip.vision.is_deepstack_layers");
    if (!value || value->kind != LIE_GGUF_META_U64S || value->count != 27)
        return false;
    for (size_t i = 0; i < 27; ++i)
        if (value->value.unsigned_array[i]) return false;
    return true;
}
static bool mapped_tensor(const lie_qwen_vision_sidecar_source *s,
                          const lie_gguf_tensor_record *tensor) {
    const uintptr_t address = (uintptr_t)tensor->data;
    for (size_t i = 0; i < s->region_count; ++i) {
        const uintptr_t begin = (uintptr_t)s->regions[i].data;
        if (address >= begin && address - begin <= s->regions[i].size &&
            tensor->size_bytes <= s->regions[i].size - (address - begin))
            return true;
    }
    return false;
}
static lie_status require_tensor(const lie_qwen_vision_sidecar_source *s,
                                 const char *name, const uint64_t *shape,
                                 uint32_t rank, uint32_t type, bool decode,
                                 lie_error *error) {
    const lie_gguf_tensor_record *tensor = s->tensor(s->context, name);
    bool valid = tensor && tensor->rank == rank;
    if (valid) {
        for (uint32_t i = 0; i < rank; ++i)
            if (tensor->dimensions[i] != shape[i]) valid = false;
    }
    if (valid && tensor->type != type &&
        !(decode && type == BF16 &&
          (tensor->type == F16 || tensor->type == Q8_0)))
        valid = false;
    if (!valid)
        return fail_name(error, "invalid Qwen vision tensor storage: ", name);
    if (!mapped_tensor(s, tensor))
        return fail_name(error, "truncated Qwen vision tensor: ", name);
    return LIE_OK;
}
static lie_status require_layer(const lie_qwen_vision_sidecar_source *s,
                                unsigned layer, bool decode, lie_error *error) {
    char name[80];
    const uint64_t norm[] = {HIDDEN};
    for (unsigned i = 0; i < 4; ++i) {
        const char *suffix[] = {"ln1.weight", "ln1.bias", "ln2.weight",
                                "ln2.bias"};
        snprintf(name, sizeof(name), "v.blk.%u.%s", layer, suffix[i]);
        if (require_tensor(s, name, norm, 1, F32, decode, error) != LIE_OK)
            return LIE_INVALID;
    }
    const char *parts[] = {"attn_qkv", "attn_out", "ffn_up", "ffn_down"};
    const uint64_t rows[] = {3 * HIDDEN, HIDDEN, FFN, HIDDEN};
    const uint64_t cols[] = {HIDDEN, HIDDEN, HIDDEN, FFN};
    for (unsigned i = 0; i < 4; ++i) {
        const uint64_t weight[] = {cols[i], rows[i]};
        const uint64_t bias[] = {rows[i]};
        snprintf(name, sizeof(name), "v.blk.%u.%s.weight", layer, parts[i]);
        if (require_tensor(s, name, weight, 2, BF16, decode, error) != LIE_OK)
            return LIE_INVALID;
        snprintf(name, sizeof(name), "v.blk.%u.%s.bias", layer, parts[i]);
        if (require_tensor(s, name, bias, 1, F32, decode, error) != LIE_OK)
            return LIE_INVALID;
    }
    return LIE_OK;
}
lie_status lie_qwen_vision_sidecar_validate(
    const lie_qwen_vision_sidecar_source *source, uint32_t width,
    bool decode, lie_error *error) {
    if (!source || !source->metadata || !source->tensor ||
        (source->region_count && !source->regions))
        return fail(error, "invalid Qwen vision sidecar source");
    const char *keys[] = {"clip.vision.projection_dim", "clip.vision.patch_size",
                          "clip.vision.embedding_length",
                          "clip.vision.feed_forward_length",
                          "clip.vision.block_count",
                          "clip.vision.attention.head_count",
                          "clip.vision.spatial_merge_size",
                          "clip.vision.image_size"};
    const uint64_t values[] = {width, 16, HIDDEN, FFN, 27, HEADS, 2, 768};
    for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); ++i)
        if (!unsigned_equals(source, keys[i], values[i]))
            return fail_name(error, "incompatible Qwen vision metadata: ",
                             keys[i]);
    const lie_gguf_meta_value *epsilon =
        meta(source, "clip.vision.attention.layer_norm_epsilon");
    if ((width != 5120 && width != 2560) ||
        !string_equals(source, "general.architecture", "clip") ||
        !string_equals(source, "general.type", "mmproj") ||
        !bool_true(source, "clip.has_vision_encoder") ||
        !bool_true(source, "clip.use_gelu") ||
        !epsilon || epsilon->kind != LIE_GGUF_META_F64 ||
        (float)epsilon->value.f64 != 1e-6f)
        return fail(error, "vision sidecar does not match the Qwen3.8 model");
    if (!normalizes_half(source, "clip.vision.image_mean") ||
        !normalizes_half(source, "clip.vision.image_std"))
        return fail(error, "unsupported Qwen image normalization");
    if (!deepstack_disabled(source))
        return fail(error,
                    "Qwen3.8 vision requires a final-layer-only merger");
    if (!string_equals(source, "clip.projector_type", "qwen3vl_merger"))
        return fail(error, "unsupported Qwen vision projector");
    for (unsigned layer = 0; layer < 27; ++layer)
        if (require_layer(source, layer, decode, error) != LIE_OK)
            return LIE_INVALID;
    const struct {
        const char *name;
        uint64_t dimensions[4];
        uint32_t rank, type;
    } rest[] = {
        {"v.patch_embd.weight", {16, 16, 3, HIDDEN}, 4, F32},
        {"v.patch_embd.weight.1", {16, 16, 3, HIDDEN}, 4, F32},
        {"v.patch_embd.bias", {HIDDEN}, 1, F32},
        {"v.position_embd.weight", {HIDDEN, 2304}, 2, F32},
        {"v.post_ln.weight", {HIDDEN}, 1, F32},
        {"v.post_ln.bias", {HIDDEN}, 1, F32},
        {"mm.0.weight", {MERGE_HIDDEN, MERGE_HIDDEN}, 2, BF16},
        {"mm.0.bias", {MERGE_HIDDEN}, 1, F32},
        {"mm.2.weight", {MERGE_HIDDEN, width}, 2, BF16},
        {"mm.2.bias", {width}, 1, F32},
    };
    for (size_t i = 0; i < sizeof(rest) / sizeof(*rest); ++i)
        if (require_tensor(source, rest[i].name, rest[i].dimensions,
                           rest[i].rank, rest[i].type, decode, error) != LIE_OK)
            return LIE_INVALID;
    if (source->tensor_count != 334)
        return fail(error, "unexpected tensors in Qwen vision projector");
    return LIE_OK;
}
static const lie_gguf_meta_value *reader_meta(const void *context,
                                              const char *name) {
    const lie_gguf_reader *reader = context;
    return lie_gguf_metadata_store_find(lie_gguf_reader_metadata(reader), name,
                                        strlen(name));
}
static const lie_gguf_tensor_record *reader_tensor(const void *context,
                                                    const char *name) {
    const lie_gguf_reader *reader = context;
    return lie_gguf_tensor_store_find(lie_gguf_reader_tensors(reader), name,
                                      strlen(name));
}
lie_status lie_qwen_vision_sidecar_validate_reader(
    const lie_gguf_reader *reader, uint32_t width, bool decode,
    lie_error *error) {
    if (!reader) return fail(error, "invalid Qwen vision sidecar source");
    size_t region_count = 0;
    const lie_gguf_region *regions =
        lie_gguf_reader_regions(reader, &region_count);
    const lie_qwen_vision_sidecar_source source = {
        reader, reader_meta, reader_tensor,
        lie_gguf_tensor_store_count(lie_gguf_reader_tensors(reader)),
        regions, region_count};
    return lie_qwen_vision_sidecar_validate(&source, width, decode, error);
}
