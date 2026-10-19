/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_sidecar.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>

namespace {
struct Fixture {
  std::map<std::string, lie_gguf_meta_value> metadata;
  std::map<std::string, lie_gguf_tensor_record> tensors;
  std::array<unsigned char, 8> mapped{};
  std::array<lie_gguf_region, 1> regions{{{mapped.data(), mapped.size(), -1}}};
  std::array<double, 3> normalization{{0.5, 0.5, 0.5}};
  std::array<uint64_t, 27> deepstack{};
  uint32_t width = 5120;

  void integer(const char *key, uint64_t number) {
    lie_gguf_meta_value value{};
    value.kind = LIE_GGUF_META_U64;
    value.value.u64 = number;
    metadata.emplace(key, value);
  }
  void string(const char *key, const char *text) {
    lie_gguf_meta_value value{};
    value.kind = LIE_GGUF_META_STRING;
    value.count = std::strlen(text);
    value.value.string = text;
    metadata.emplace(key, value);
  }
  void tensor(std::string name, std::initializer_list<uint64_t> shape,
              uint32_t type) {
    lie_gguf_tensor_record record{};
    record.rank = static_cast<uint32_t>(shape.size());
    record.type = type;
    record.data = mapped.data();
    record.size_bytes = 4;
    unsigned i = 0;
    for (auto dim : shape) record.dimensions[i++] = dim;
    tensors.emplace(std::move(name), record);
  }
  explicit Fixture(uint32_t selected_width = 5120) : width(selected_width) {
    integer("clip.vision.projection_dim", width);
    integer("clip.vision.patch_size", 16);
    integer("clip.vision.embedding_length", 1152);
    integer("clip.vision.feed_forward_length", 4304);
    integer("clip.vision.block_count", 27);
    integer("clip.vision.attention.head_count", 16);
    integer("clip.vision.spatial_merge_size", 2);
    integer("clip.vision.image_size", 768);
    string("general.architecture", "clip");
    string("general.type", "mmproj");
    string("clip.projector_type", "qwen3vl_merger");
    for (const char *key : {"clip.has_vision_encoder", "clip.use_gelu"}) {
      lie_gguf_meta_value value{};
      value.kind = LIE_GGUF_META_BOOL;
      value.value.boolean = 1;
      metadata.emplace(key, value);
    }
    lie_gguf_meta_value epsilon{};
    epsilon.kind = LIE_GGUF_META_F64;
    epsilon.value.f64 = 1e-6;
    metadata.emplace("clip.vision.attention.layer_norm_epsilon", epsilon);
    for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      lie_gguf_meta_value value{};
      value.kind = LIE_GGUF_META_F64S;
      value.count = normalization.size();
      value.value.float_array = normalization.data();
      metadata.emplace(key, value);
    }
    lie_gguf_meta_value deep{};
    deep.kind = LIE_GGUF_META_U64S;
    deep.count = deepstack.size();
    deep.value.unsigned_array = deepstack.data();
    metadata.emplace("clip.vision.is_deepstack_layers", deep);
    for (unsigned layer = 0; layer < 27; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const char *norm : {"ln1", "ln2"}) {
        tensor(prefix + norm + ".weight", {1152}, 0);
        tensor(prefix + norm + ".bias", {1152}, 0);
      }
      struct Part { const char *name; uint64_t in, out; };
      for (auto part : {Part{"attn_qkv", 1152, 3456},
                        Part{"attn_out", 1152, 1152},
                        Part{"ffn_up", 1152, 4304},
                        Part{"ffn_down", 4304, 1152}}) {
        tensor(prefix + part.name + ".weight", {part.in, part.out}, 30);
        tensor(prefix + part.name + ".bias", {part.out}, 0);
      }
    }
    tensor("v.patch_embd.weight", {16, 16, 3, 1152}, 0);
    tensor("v.patch_embd.weight.1", {16, 16, 3, 1152}, 0);
    tensor("v.patch_embd.bias", {1152}, 0);
    tensor("v.position_embd.weight", {1152, 2304}, 0);
    tensor("v.post_ln.weight", {1152}, 0);
    tensor("v.post_ln.bias", {1152}, 0);
    tensor("mm.0.weight", {4608, 4608}, 30);
    tensor("mm.0.bias", {4608}, 0);
    tensor("mm.2.weight", {4608, width}, 30);
    tensor("mm.2.bias", {width}, 0);
    assert(tensors.size() == 334);
  }
  static const lie_gguf_meta_value *find_meta(const void *context,
                                               const char *name) {
    const auto &items = static_cast<const Fixture *>(context)->metadata;
    const auto it = items.find(name);
    return it == items.end() ? nullptr : &it->second;
  }
  static const lie_gguf_tensor_record *find_tensor(const void *context,
                                                    const char *name) {
    const auto &items = static_cast<const Fixture *>(context)->tensors;
    const auto it = items.find(name);
    return it == items.end() ? nullptr : &it->second;
  }
  lie_status validate(bool decode, lie_error *error, size_t count = 334) {
    lie_qwen_vision_sidecar_source source{this, find_meta, find_tensor, count,
                                          regions.data(), regions.size()};
    return lie_qwen_vision_sidecar_validate(&source, width, decode, error);
  }
};
void failure(Fixture &fixture, const char *message, bool decode = false,
             size_t count = 334) {
  lie_error error{};
  assert(fixture.validate(decode, &error, count) == LIE_INVALID);
  assert(std::strcmp(error.message, message) == 0);
}
}  // namespace
int main() {
  lie_error error{};
  Fixture model;
  assert(model.validate(false, &error) == LIE_OK);
  Fixture narrow(2560);
  assert(narrow.validate(false, &error) == LIE_OK);
  model.metadata.erase("clip.vision.patch_size");
  failure(model, "incompatible Qwen vision metadata: clip.vision.patch_size");
  model.integer("clip.vision.patch_size", 16);
  model.normalization[0] = 0.4;
  failure(model, "unsupported Qwen image normalization");
  model.normalization[0] = 0.5;
  model.deepstack[26] = 1;
  failure(model, "Qwen3.8 vision requires a final-layer-only merger");
  model.deepstack[26] = 0;
  auto &weight = model.tensors.at("v.blk.0.attn_qkv.weight");
  weight.type = 1;
  failure(model, "invalid Qwen vision tensor storage: v.blk.0.attn_qkv.weight");
  assert(model.validate(true, &error) == LIE_OK);
  weight.type = 8;
  assert(model.validate(true, &error) == LIE_OK);
  weight.type = 30;
  weight.dimensions[1] = 1152;
  failure(model, "invalid Qwen vision tensor storage: v.blk.0.attn_qkv.weight");
  weight.dimensions[1] = 3456;
  weight.data = model.mapped.data() + model.mapped.size() - 1;
  weight.size_bytes = 2;
  failure(model, "truncated Qwen vision tensor: v.blk.0.attn_qkv.weight");
  weight.data = model.mapped.data();
  weight.size_bytes = 4;
  failure(model, "unexpected tensors in Qwen vision projector", false, 335);
  assert(model.validate(false, &error) == LIE_OK);
  std::puts("Qwen Vision sidecar C17 contract matches 334 descriptor geometry");
}
