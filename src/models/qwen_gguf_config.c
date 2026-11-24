/* SPDX-License-Identifier: MIT */
/* C17 port of selected Gufo qwen4exp Config::FromGguf, MIT provenance. */
#include "lie/qwen_gguf_config.h"
#include "../gguf_decode_internal.h"
#include <limits.h>
#include <math.h>
typedef struct {
  const lie_gguf_metadata_store *metadata;
  lie_error *error;
  bool ok;
} reader;
typedef struct {
  const lie_gguf_meta_value *value;
  size_t count;
} array;
static void fail(reader *r, const char *message) {
  if (r->ok)
    lie_gguf_decode_error(r->error, LIE_INVALID, message);
  r->ok = false;
}
static void key_fail(reader *r, const char *message, const char *key) {
  if (r->ok && r->error)
    snprintf(r->error->message, sizeof(r->error->message), "%s%s", message,
             key);
  r->ok = false;
}
static const lie_gguf_meta_value *get(reader *r, const char *key) {
  return lie_gguf_metadata_store_find(r->metadata, key, strlen(key));
}
static uint32_t u32(reader *r, const char *key, bool required,
                    uint32_t fallback) {
  uint32_t n;
  const lie_gguf_meta_value *v = get(r, key);
  if (lie_gguf_metadata_as_u32(v, &n))
    return n;
  if (required || v)
    key_fail(r, "missing or invalid GGUF integer ", key);
  return fallback;
}
static float f32(reader *r, const char *key, float fallback) {
  const lie_gguf_meta_value *v = get(r, key);
  bool found = v && v->kind == LIE_GGUF_META_F64;
  float n = found ? (float)v->value.f64 : fallback;
  if (!found || !isfinite(n))
    key_fail(r, "missing or invalid GGUF float ", key);
  return n;
}
static bool string_equals(reader *r, const char *key, const char *expected) {
  const lie_gguf_meta_value *v = get(r, key);
  size_t n = strlen(expected);
  return v && v->kind == LIE_GGUF_META_STRING && v->count == n &&
         !memcmp(v->value.string, expected, n);
}
static array integers(reader *r, const char *key, bool required) {
  const lie_gguf_meta_value *v = get(r, key);
  if (!v) {
    if (required)
      key_fail(r, "missing GGUF array ", key);
    return (array){0};
  }
  if (v->kind == LIE_GGUF_META_I64S) {
    for (size_t i = 0; i < v->count; ++i)
      if (v->value.signed_array[i] < 0) {
        key_fail(r, "negative GGUF array value ", key);
        return (array){0};
      }
  } else if (v->kind != LIE_GGUF_META_U64S) {
    key_fail(r, "GGUF array must contain integers: ", key);
    return (array){0};
  }
  return (array){v, v->count};
}
static uint64_t item(array a, size_t i) {
  return a.value->kind == LIE_GGUF_META_U64S
             ? a.value->value.unsigned_array[i]
             : (uint64_t)a.value->value.signed_array[i];
}
uint32_t lie_qwen_gguf_config_hc_dim(const lie_qwen_gguf_config *c) {
  return c->hc_count * c->hidden_size;
}
uint32_t lie_qwen_gguf_config_ssm_key_dim(const lie_qwen_gguf_config *c) {
  return c->ssm_num_k_heads * c->ssm_head_dim;
}
uint32_t lie_qwen_gguf_config_ssm_value_dim(const lie_qwen_gguf_config *c) {
  return c->ssm_num_v_heads * c->ssm_head_dim;
}
bool lie_qwen_gguf_config_is_linear(const lie_qwen_gguf_config *c,
                                    uint32_t layer) {
  return layer < c->num_layers &&
         ((layer + 1) % c->full_attention_interval) != 0;
}
#define U(key) u32(&r, "qwen4exp." key, true, 0)
#define A(key) integers(&r, "qwen4exp." key, true)
#define FAIL(message) fail(&r, message)
lie_status lie_qwen_gguf_config_read(const lie_gguf_reader *source,
                                     bool require_trunk,
                                     lie_qwen_gguf_config *out,
                                     lie_error *error) {
  if (!source || !out || !lie_gguf_reader_metadata(source))
    return lie_gguf_decode_error(error, LIE_INVALID,
                                 "Invalid qwen4exp metadata source");
  reader r = {lie_gguf_reader_metadata(source), error, true};
  lie_qwen_gguf_config c = {.rms_eps = 1e-6F, .ple_layer = -1};
  if (!string_equals(&r, "general.architecture", "qwen4exp")) {
    FAIL("GGUF architecture is not qwen4exp");
    return LIE_INVALID;
  }
  c.num_layers_all = U("block_count");
  c.nextn_layers = u32(&r, "qwen4exp.nextn_predict_layers", false, 0);
  if (c.nextn_layers >= c.num_layers_all) {
    FAIL("nextn_predict_layers must be below block_count");
    return LIE_INVALID;
  }
  c.num_layers = c.num_layers_all - c.nextn_layers;
  c.hidden_size = U("embedding_length");
  c.context_length = U("context_length");
  c.rms_eps = f32(&r, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6F);
  c.hc_count = U("hyper_connection.count");
  c.hc_low_rank = U("hyper_connection.low_rank");
  c.full_attention_interval = U("full_attention_interval");
  c.num_heads = U("attention.head_count");
  c.num_kv_heads = U("attention.head_count_kv");
  c.head_dim = U("attention.key_length");
  if (u32(&r, "qwen4exp.attention.value_length", false, c.head_dim) !=
      c.head_dim)
    FAIL("attention value length must match the supported key length");
  c.rotary_dim = U("rope.dimension_count");
  c.rope_theta = f32(&r, "qwen4exp.rope.freq_base", 10000000.0F);
  {
    uint32_t logical = 0, physical = 0;
    const bool original_ple =
        string_equals(&r, "ds4.qwen4.ngram.source_repository", "Qwen/Qwen3.8-Flash-Next") &&
        string_equals(&r, "ds4.qwen4.ngram.source_revision", "de4b8e4d43b917e7706784d8bb445c9af86a3540");
    const bool padded_q2 = lie_gguf_metadata_as_u32(
        get(&r, "ds4.qwen4.down.logical_input"), &logical) && logical == 640 &&
        lie_gguf_metadata_as_u32(get(&r, "ds4.qwen4.down.physical_input"), &physical) && physical == 768;
    const bool legacy_q4 =
        !get(&r, "ds4.qwen4.down.logical_input") && !get(&r, "ds4.qwen4.down.physical_input") &&
        string_equals(&r, "general.name", "Qwen3.8-Flash-Next Q40Routed (converted fast-pack)");
    const bool legacy = original_ple && (padded_q2 || legacy_q4);
    uint64_t defaults[] = {11, 11, 10, 0};
    lie_gguf_meta_value fallback = {.kind = LIE_GGUF_META_U64S,
                                    .count = 4,
                                    .value.unsigned_array = defaults};
    array sections = legacy && !get(&r, "qwen4exp.rope.dimension_sections")
                         ? (array){&fallback, 4}
                         : A("rope.dimension_sections");
    if (sections.count != 4 || item(sections, 3) != 0)
      FAIL("rope.dimension_sections must contain three axes and a zero pad");
    else {
      uint64_t sum = 0;
      for (size_t i = 0; i < 3; ++i) {
        uint64_t n = item(sections, i);
        if (!n || n > c.rotary_dim / 2) {
          FAIL("invalid mRoPE axis dimension");
          break;
        }
        sum += n;
        c.rope_sections[i] = (uint32_t)n;
      }
      if (sum != c.rotary_dim / 2)
        FAIL("mRoPE sections must sum to half the rotary dimension");
    }
  }
  c.indexer_heads = U("attention.indexer.head_count");
  c.indexer_head_dim = U("attention.indexer.key_length");
  c.indexer_top_k = U("attention.indexer.top_k");
  {
    array ratios = A("attention.compress_ratios");
    if (ratios.count != c.num_layers_all || !c.full_attention_interval)
      FAIL("attention.compress_ratios must describe every layer");
    else
      for (size_t i = 0; i < ratios.count; ++i) {
        uint64_t n = item(ratios, i);
        if (i >= c.num_layers) {
          if (n != 0 && n != 4)
            FAIL("unsupported MTP attention compression ratio");
          continue;
        }
        if (lie_qwen_gguf_config_is_linear(&c, (uint32_t)i)) {
          if (n != 0)
            FAIL("linear layers cannot use attention compression");
        } else if (n == 0 || n > 4096)
          FAIL("attention compression must fit the 4096-row index ring");
        else if (!c.compress_ratio)
          c.compress_ratio = (uint32_t)n;
        else if (c.compress_ratio != n)
          FAIL("attention.compress_ratios differ between attention layers");
      }
  }
  c.ssm_conv_kernel = U("ssm.conv_kernel");
  c.ssm_head_dim = U("ssm.state_size");
  c.ssm_num_k_heads = U("ssm.group_count");
  c.ssm_num_v_heads = U("ssm.time_step_rank");
  c.ssm_inner_size = U("ssm.inner_size");
  c.num_experts = U("expert_count");
  c.num_experts_used = U("expert_used_count");
  c.expert_ff = U("expert_feed_forward_length");
  c.expert_down_input = c.expert_ff;
  bool has_logical = get(&r, "ds4.qwen4.down.logical_input") != NULL,
       has_physical = get(&r, "ds4.qwen4.down.physical_input") != NULL;
  if (has_logical || has_physical) {
    uint32_t logical = u32(&r, "ds4.qwen4.down.logical_input", true, 0),
             physical = u32(&r, "ds4.qwen4.down.physical_input", true, 0);
    if (!has_logical || !has_physical || logical != c.expert_ff ||
        logical != 640 || physical != 768) {
      FAIL("unsupported Qwen routed-down storage geometry");
      return LIE_INVALID;
    }
    c.expert_down_input = physical;
  }
  c.shared_expert_ff = U("expert_shared_feed_forward_length");
  {
    array layers = integers(&r, "qwen4exp.ple.layers", false);
    if (layers.count > 1)
      FAIL("only one PLE layer is supported");
    else if (layers.count == 1) {
      if (item(layers, 0) >= c.num_layers) {
        FAIL("PLE layer lies outside the trunk");
        return LIE_INVALID;
      }
      c.ple_layer = (int32_t)item(layers, 0);
      c.ple_ngram_size = U("ple.ngram_size");
      c.ple_heads_per_ngram = U("ple.heads_per_ngram");
      c.ple_conv_kernel = U("ple.conv_kernel");
      c.ple_eos_token = U("ple.eos_token_id");
      c.ple_head_dim = U("embedding_length_per_layer_input");
      if (c.ple_ngram_size < 2 || c.ple_ngram_size > 3 ||
          !c.ple_heads_per_ngram ||
          c.ple_heads_per_ngram > 16 / (c.ple_ngram_size - 1) ||
          !c.ple_head_dim || !c.ple_conv_kernel)
        FAIL("unsupported PLE n-gram geometry");
      else {
        c.ple_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
        array multipliers = A("ple.layer_multipliers"),
              offsets = A("ple.head_offsets"),
              vocab = A("ple.head_vocab_sizes");
        if (multipliers.count != c.ple_ngram_size ||
            offsets.count != c.ple_heads || vocab.count != c.ple_heads)
          FAIL("PLE hash tables must match the head count");
        else {
          for (uint32_t i = 0; i < c.ple_ngram_size; ++i)
            c.ple_multipliers[i] = item(multipliers, i);
          for (uint32_t h = 0; h < c.ple_heads; ++h) {
            uint64_t v = item(vocab, h), o = item(offsets, h);
            if (!v || v > UINT32_MAX || o > UINT32_MAX - v) {
              FAIL("PLE head range does not fit a 32-bit row index");
              break;
            }
            c.ple_head_offsets[h] = (uint32_t)o;
            c.ple_head_vocab[h] = (uint32_t)v;
            if (o + v > c.ple_rows)
              c.ple_rows = o + v;
          }
        }
      }
    }
  }
  if (!r.ok)
    return LIE_INVALID;
  if (!c.context_length || c.context_length > INT32_MAX ||
      !isfinite(c.rms_eps) || c.rms_eps <= 0 || !isfinite(c.rope_theta) ||
      c.rope_theta <= 0 || !c.hidden_size || c.hc_count < 2 || !c.hc_low_rank ||
      !c.full_attention_interval || !c.num_heads || !c.num_kv_heads ||
      c.num_heads % c.num_kv_heads || !c.head_dim || !c.rotary_dim ||
      c.rotary_dim % 2 || c.rotary_dim > c.head_dim || !c.indexer_heads ||
      !c.indexer_head_dim || c.rotary_dim > c.indexer_head_dim ||
      !c.compress_ratio || !c.indexer_top_k ||
      c.indexer_top_k % c.compress_ratio || !c.ssm_conv_kernel ||
      !c.ssm_head_dim || !c.ssm_num_k_heads || !c.ssm_num_v_heads ||
      c.ssm_num_v_heads % c.ssm_num_k_heads ||
      c.ssm_inner_size != lie_qwen_gguf_config_ssm_value_dim(&c) ||
      !c.num_experts || !c.num_experts_used ||
      c.num_experts_used > c.num_experts || !c.expert_ff ||
      !c.shared_expert_ff) {
    FAIL("qwen4exp metadata describes an unsupported shape");
    return LIE_INVALID;
  }
  const uint32_t expected_sections[] = {11, 11, 10, 0};
  if (c.num_layers != 48 || c.nextn_layers > 1 || c.hidden_size != 2560 ||
      c.hc_count != 4 || c.hc_low_rank != 320 ||
      c.full_attention_interval != 4 || c.num_heads != 24 ||
      c.num_kv_heads != 2 || c.head_dim != 256 || c.rotary_dim != 64 ||
      memcmp(c.rope_sections, expected_sections, sizeof(expected_sections)) ||
      c.indexer_heads != 4 || c.indexer_head_dim != 128 ||
      c.indexer_top_k != 2048 || c.compress_ratio != 4 ||
      c.ssm_conv_kernel != 4 || c.ssm_head_dim != 128 ||
      c.ssm_num_k_heads != 16 || c.ssm_num_v_heads != 48 ||
      c.num_experts != 512 || c.num_experts_used != 10 || c.expert_ff != 640 ||
      c.shared_expert_ff != 640 ||
      (c.ple_layer >= 0 &&
       (c.ple_ngram_size != 3 || c.ple_heads_per_ngram != 8 ||
        c.ple_head_dim != 160 || c.ple_conv_kernel != 4))) {
    FAIL("unsupported Qwen3.8-Flash-Next kernel geometry");
    return LIE_INVALID;
  }
  if (require_trunk) {
    if (!c.num_layers || c.num_layers % c.full_attention_interval) {
      FAIL("qwen4exp trunk layer count is not a multiple of the interval");
      return LIE_INVALID;
    }
    if (c.ple_layer >= 0 &&
        !lie_qwen_gguf_config_is_linear(&c, (uint32_t)c.ple_layer)) {
      FAIL("PLE layer must be a linear attention layer");
      return LIE_INVALID;
    }
  }
  *out = c;
  return LIE_OK;
}
#undef U
#undef A
#undef FAIL

bool lie_qwen_gguf_config_mtp_matches(const lie_qwen_gguf_config *draft,
                                      const lie_qwen_gguf_config *trunk) {
  return draft && trunk &&
         (draft->nextn_layers == 1 && draft->num_layers == trunk->num_layers &&
          draft->hidden_size == trunk->hidden_size &&
          draft->context_length == trunk->context_length &&
          draft->rms_eps == trunk->rms_eps &&
          draft->hc_count == trunk->hc_count &&
          draft->hc_low_rank == trunk->hc_low_rank &&
          draft->num_heads == trunk->num_heads &&
          draft->num_kv_heads == trunk->num_kv_heads &&
          draft->head_dim == trunk->head_dim &&
          draft->rotary_dim == trunk->rotary_dim &&
          draft->rope_theta == trunk->rope_theta &&
          memcmp(draft->rope_sections, trunk->rope_sections,
                 sizeof(draft->rope_sections)) == 0 &&
          draft->indexer_heads == trunk->indexer_heads &&
          draft->indexer_head_dim == trunk->indexer_head_dim &&
          draft->indexer_top_k == trunk->indexer_top_k &&
          draft->compress_ratio == trunk->compress_ratio &&
          draft->num_experts == trunk->num_experts &&
          draft->num_experts_used == trunk->num_experts_used &&
          draft->expert_ff == trunk->expert_ff &&
          draft->shared_expert_ff == trunk->shared_expert_ff);
}
