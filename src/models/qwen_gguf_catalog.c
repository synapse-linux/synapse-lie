/* SPDX-License-Identifier: MIT */
/* C17 port of selected Gufo original-qwen4exp weights binding; MIT provenance.
 */
#include "lie/qwen_gguf_catalog.h"
#include "../gguf_decode_internal.h"
#include "lie/gguf.h"
#include <stdlib.h>
struct lie_qwen_gguf_catalog {
  lie_qwen_gguf_catalog_info info;
  lie_qwen_gguf_layer *layers;
  size_t capacity;
  bool bound;
};
typedef struct {
  const lie_gguf_reader *source;
  lie_error *error;
  bool ok;
} binder;
static const uint32_t dense[] = {LIE_GGUF_Q8_0, LIE_GGUF_BF16, LIE_GGUF_F16,
                                 LIE_GGUF_F32};
static const uint32_t embeddings[] = {
    LIE_GGUF_Q8_0, LIE_GGUF_Q6_K, LIE_GGUF_BF16, LIE_GGUF_F16, LIE_GGUF_F32};
static const uint32_t experts[] = {LIE_GGUF_Q4_K, LIE_GGUF_Q5_K, LIE_GGUF_Q6_K,
                                   LIE_GGUF_Q5_1, LIE_GGUF_Q8_0,
                                   LIE_GGUF_MXFP4};
static const uint32_t f32_types[] = {LIE_GGUF_F32},
                      alpha_types[] = {LIE_GGUF_F32, LIE_GGUF_BF16,
                                       LIE_GGUF_Q8_0};
static const uint32_t inject_types[] = {LIE_GGUF_F32, LIE_GGUF_Q8_0,
                                        LIE_GGUF_BF16, LIE_GGUF_F16};
static const uint32_t padded_up[] = {LIE_GGUF_IQ2_XXS},
                      padded_down[] = {LIE_GGUF_Q2_K},
                      ple_types[] = {LIE_GGUF_IQ4_NL, LIE_GGUF_BF16};
static lie_qwen_gguf_tensor empty_tensor(void) {
  return (lie_qwen_gguf_tensor){.rows = 1, .experts = 1};
}
static lie_qwen_gguf_mixer empty_mixer(void) {
  return (lie_qwen_gguf_mixer){empty_tensor(), empty_tensor(), empty_tensor(),
                               empty_tensor()};
}
static void fail(binder *b, const char *message) {
  if (b->ok)
    lie_gguf_decode_error(b->error, LIE_INVALID, message);
  b->ok = false;
}
static void named_fail(binder *b, const char *message, const char *name) {
  if (b->ok && b->error)
    snprintf(b->error->message, sizeof(b->error->message), "%s%s", message,
             name);
  b->ok = false;
}
static const char *type_label(uint32_t type) {
  switch (type) {
  case LIE_GGUF_F32:
    return "F32";
  case LIE_GGUF_F16:
    return "F16";
  case LIE_GGUF_BF16:
    return "BF16";
  case LIE_GGUF_Q4_0:
    return "Q4_0";
  case LIE_GGUF_Q4_1:
    return "Q4_1";
  case LIE_GGUF_Q5_0:
    return "Q5_0";
  case LIE_GGUF_Q5_1:
    return "Q5_1";
  case LIE_GGUF_Q8_0:
    return "Q8_0";
  case LIE_GGUF_Q8_1:
    return "Q8_1";
  case LIE_GGUF_Q2_K:
    return "Q2_K";
  case LIE_GGUF_Q3_K:
    return "Q3_K";
  case LIE_GGUF_Q4_K:
    return "Q4_K";
  case LIE_GGUF_Q5_K:
    return "Q5_K";
  case LIE_GGUF_Q6_K:
    return "Q6_K";
  case LIE_GGUF_Q8_K:
    return "Q8_K";
  case LIE_GGUF_IQ2_XXS:
    return "IQ2_XXS";
  case LIE_GGUF_IQ4_NL:
    return "IQ4_NL";
  case LIE_GGUF_IQ3_S:
    return "IQ3_S";
  case LIE_GGUF_IQ4_XS:
    return "IQ4_XS";
  case LIE_GGUF_I32:
    return "I32";
  case LIE_GGUF_MXFP4:
    return "MXFP4";
  default:
    return "UNKNOWN";
  }
}
size_t lie_qwen_gguf_tensor_row_bytes(uint32_t type, uint64_t cols) {
  switch (type) {
  case LIE_GGUF_F32:
  case LIE_GGUF_F16:
  case LIE_GGUF_BF16:
  case LIE_GGUF_Q8_0:
  case LIE_GGUF_Q5_1:
  case LIE_GGUF_IQ4_NL:
  case LIE_GGUF_Q4_K:
  case LIE_GGUF_IQ2_XXS:
  case LIE_GGUF_Q2_K:
  case LIE_GGUF_Q5_K:
  case LIE_GGUF_Q6_K:
  case LIE_GGUF_MXFP4:
    break;
  default:
    return 0;
  }
  uint32_t block, width;
  if (lie_gguf_type_geometry(type, &block, &width, NULL) != LIE_OK ||
      cols % block)
    return 0;
  return (size_t)(cols / block) * width;
}
static const lie_gguf_tensor_record *find(binder *b, const char *name) {
  return lie_gguf_tensor_store_find(lie_gguf_reader_tensors(b->source), name,
                                    strlen(name));
}
static lie_qwen_gguf_tensor get(binder *b, const char *name, uint64_t cols,
                                uint64_t rows, uint64_t count,
                                const uint32_t *types, size_t ntypes,
                                bool required) {
  lie_qwen_gguf_tensor out = empty_tensor();
  const lie_gguf_tensor_record *t = find(b, name);
  if (!t) {
    if (required)
      named_fail(b, "missing tensor ", name);
    return out;
  }
  uint64_t got_cols = t->rank ? t->dimensions[0] : 1,
           got_rows = t->rank > 1 ? t->dimensions[1] : 1,
           got_experts = t->rank > 2 ? t->dimensions[2] : 1;
  if (got_cols != cols || got_rows != rows || got_experts != count ||
      t->rank > 3) {
    if (b->ok && b->error)
      snprintf(
          b->error->message, sizeof(b->error->message),
          "tensor %s has shape [%llu, %llu, %llu], expected [%llu, %llu, %llu]",
          name, (unsigned long long)got_cols, (unsigned long long)got_rows,
          (unsigned long long)got_experts, (unsigned long long)cols,
          (unsigned long long)rows, (unsigned long long)count);
    b->ok = false;
    return out;
  }
  bool allowed = false;
  for (size_t i = 0; i < ntypes; ++i)
    allowed = allowed || types[i] == t->type;
  uint32_t block, width;
  bool format = lie_gguf_type_geometry(t->type, &block, &width, NULL) == LIE_OK;
  if (!allowed || !format || cols % block ||
      !lie_qwen_gguf_tensor_row_bytes(t->type, cols)) {
    if (b->ok && b->error)
      snprintf(b->error->message, sizeof(b->error->message),
               "tensor %s has unsupported format %s", name,
               type_label(t->type));
    b->ok = false;
    return out;
  }
  out = (lie_qwen_gguf_tensor){.data = t->data,
                               .type = t->type,
                               .cols = cols,
                               .rows = rows,
                               .experts = count,
                               .name = t->name};
  size_t n = 0;
  const lie_gguf_region *regions = lie_gguf_reader_regions(b->source, &n);
  uintptr_t address = (uintptr_t)t->data;
  bool inside = false;
  for (uint32_t i = 0; i < n; ++i) {
    uintptr_t base = (uintptr_t)regions[i].data;
    if (address >= base && address < base + regions[i].size) {
      out.shard = i;
      out.file_offset = address - base;
      inside = lie_qwen_gguf_tensor_row_bytes(t->type, cols) * rows * count <=
               regions[i].size - out.file_offset;
      break;
    }
  }
  if (!inside) {
    if (b->ok && b->error)
      snprintf(b->error->message, sizeof(b->error->message),
               "tensor %s is truncated", name);
    b->ok = false;
    return empty_tensor();
  }
  return out;
}
static lie_qwen_gguf_tensor suffix(binder *b, const char *prefix,
                                   const char *tail, uint64_t cols,
                                   uint64_t rows, uint64_t count,
                                   const uint32_t *types, size_t ntypes) {
  char name[128];
  int n = snprintf(name, sizeof(name), "%s%s", prefix, tail);
  if (n < 0 || (size_t)n >= sizeof(name)) {
    fail(b, "Qwen tensor name exceeds binding limit");
    return empty_tensor();
  }
  return get(b, name, cols, rows, count, types, ntypes, true);
}
#define N(a) (sizeof(a) / sizeof((a)[0]))
static lie_qwen_gguf_mixer mixer(binder *b, const char *prefix,
                                 const lie_qwen_gguf_config *c, bool inject) {
  lie_qwen_gguf_mixer m = empty_mixer();
  uint64_t hc = lie_qwen_gguf_config_hc_dim(c);
  m.norm = suffix(b, prefix, "_norm.weight", hc, 1, 1, f32_types, N(f32_types));
  m.down =
      suffix(b, prefix, "_down.weight", hc, c->hc_low_rank, 1, dense, N(dense));
  m.up =
      suffix(b, prefix, "_up.weight", c->hc_low_rank, hc, 1, dense, N(dense));
  if (inject)
    m.inject = suffix(b, prefix, "_inject.weight", hc, c->hc_count, 1,
                      inject_types, N(inject_types));
  return m;
}
static lie_qwen_gguf_mixer layer_mixer(binder *b, const char *prefix,
                                       const char *tail,
                                       const lie_qwen_gguf_config *c,
                                       bool inject) {
  char name[128];
  int n = snprintf(name, sizeof(name), "%s%s", prefix, tail);
  if (n < 0 || (size_t)n >= sizeof(name)) {
    fail(b, "Qwen mixer name exceeds binding limit");
    return empty_mixer();
  }
  return mixer(b, name, c, inject);
}
static lie_qwen_gguf_layer empty_layer(void) {
  lie_qwen_gguf_layer l = {0};
  l.hc_attn = empty_mixer();
  l.hc_ffn = empty_mixer();
  l.ssm_qkv = empty_tensor();
  l.ssm_gate = empty_tensor();
  l.ssm_conv1d = empty_tensor();
  l.ssm_alpha = empty_tensor();
  l.ssm_beta = empty_tensor();
  l.ssm_dt = empty_tensor();
  l.ssm_a = empty_tensor();
  l.ssm_norm = empty_tensor();
  l.ssm_out = empty_tensor();
  l.attn_q = empty_tensor();
  l.attn_k = empty_tensor();
  l.attn_v = empty_tensor();
  l.attn_out = empty_tensor();
  l.attn_q_norm = empty_tensor();
  l.attn_k_norm = empty_tensor();
  l.indexer_q = empty_tensor();
  l.indexer_k = empty_tensor();
  l.indexer_q_norm = empty_tensor();
  l.indexer_k_norm = empty_tensor();
  l.ple_key = empty_tensor();
  l.ple_value = empty_tensor();
  l.ple_norm_key = empty_tensor();
  l.ple_norm_query = empty_tensor();
  l.ple_norm_conv = empty_tensor();
  l.ple_conv1d = empty_tensor();
  l.router = empty_tensor();
  l.ffn_gate_exps = empty_tensor();
  l.ffn_up_exps = empty_tensor();
  l.ffn_down_exps = empty_tensor();
  l.shexp_gate_inp = empty_tensor();
  l.shexp_gate = empty_tensor();
  l.shexp_up = empty_tensor();
  l.shexp_down = empty_tensor();
  l.nextn_enorm = empty_tensor();
  l.nextn_hnorm = empty_tensor();
  l.nextn_eh_proj = empty_tensor();
  l.nextn_head = empty_mixer();
  return l;
}
#define B(field, tail, cols, rows, count, types)                               \
  l.field = suffix(b, prefix, tail, cols, rows, count, types, N(types))
static lie_qwen_gguf_layer layer(binder *b, const lie_qwen_gguf_config *c,
                                 uint32_t index, bool linear, bool ple,
                                 bool nextn) {
  lie_qwen_gguf_layer l = empty_layer();
  l.linear = linear;
  char prefix[32];
  snprintf(prefix, sizeof(prefix), "blk.%u.", index);
  uint64_t hidden = c->hidden_size, hc = lie_qwen_gguf_config_hc_dim(c);
  l.hc_attn = layer_mixer(b, prefix, "hc_attn", c, true);
  l.hc_ffn = layer_mixer(b, prefix, "hc_ffn", c, true);
  if (linear) {
    B(ssm_qkv, "attn_qkv.weight", hidden,
      2 * lie_qwen_gguf_config_ssm_key_dim(c) +
          lie_qwen_gguf_config_ssm_value_dim(c),
      1, dense);
    B(ssm_gate, "attn_gate.weight", hidden,
      lie_qwen_gguf_config_ssm_value_dim(c), 1, dense);
    B(ssm_conv1d, "ssm_conv1d.weight", c->ssm_conv_kernel,
      2 * lie_qwen_gguf_config_ssm_key_dim(c) +
          lie_qwen_gguf_config_ssm_value_dim(c),
      1, f32_types);
    B(ssm_alpha, "ssm_alpha.weight", hidden, c->ssm_num_v_heads, 1,
      alpha_types);
    B(ssm_beta, "ssm_beta.weight", hidden, c->ssm_num_v_heads, 1, alpha_types);
    B(ssm_dt, "ssm_dt.bias", c->ssm_num_v_heads, 1, 1, f32_types);
    B(ssm_a, "ssm_a", c->ssm_num_v_heads, 1, 1, f32_types);
    B(ssm_norm, "ssm_norm.weight", c->ssm_head_dim, 1, 1, f32_types);
    B(ssm_out, "ssm_out.weight", lie_qwen_gguf_config_ssm_value_dim(c), hidden,
      1, dense);
  } else {
    B(attn_q, "attn_q.weight", hidden, 2 * (c->num_heads * c->head_dim), 1,
      dense);
    B(attn_k, "attn_k.weight", hidden, c->num_kv_heads * c->head_dim, 1, dense);
    B(attn_v, "attn_v.weight", hidden, c->num_kv_heads * c->head_dim, 1, dense);
    B(attn_out, "attn_output.weight", c->num_heads * c->head_dim, hidden, 1,
      dense);
    B(attn_q_norm, "attn_q_norm.weight", c->head_dim, 1, 1, f32_types);
    B(attn_k_norm, "attn_k_norm.weight", c->head_dim, 1, 1, f32_types);
    B(indexer_q, "indexer.q_proj.weight", hidden,
      c->indexer_heads * c->indexer_head_dim, 1, dense);
    B(indexer_k, "indexer.k_proj.weight", hidden, c->indexer_head_dim, 1,
      dense);
    B(indexer_q_norm, "indexer.q_norm.weight", c->indexer_head_dim, 1, 1,
      f32_types);
    B(indexer_k_norm, "indexer.k_norm.weight", c->indexer_head_dim, 1, 1,
      f32_types);
  }
  if (ple) {
    uint64_t dim = c->ple_heads * c->ple_head_dim;
    B(ple_key, "ple_key.weight", dim, hc, 1, dense);
    B(ple_value, "ple_value.weight", dim, hidden, 1, dense);
    B(ple_norm_key, "ple_norm_key.weight", hc, 1, 1, f32_types);
    B(ple_norm_query, "ple_norm_query.weight", hc, 1, 1, f32_types);
    B(ple_norm_conv, "ple_norm_conv.weight", hc, 1, 1, f32_types);
    B(ple_conv1d, "ple_conv1d.weight", c->ple_conv_kernel, hc, 1, f32_types);
  }
  B(router, "ffn_gate_inp.weight", hidden, c->num_experts, 1, f32_types);
  if (!nextn && c->expert_down_input != c->expert_ff) {
    B(ffn_gate_exps, "ffn_gate_exps.weight", hidden, c->expert_ff,
      c->num_experts, padded_up);
    B(ffn_up_exps, "ffn_up_exps.weight", hidden, c->expert_ff, c->num_experts,
      padded_up);
    B(ffn_down_exps, "ffn_down_exps.weight", c->expert_down_input, hidden,
      c->num_experts, padded_down);
  } else {
    B(ffn_gate_exps, "ffn_gate_exps.weight", hidden, c->expert_ff,
      c->num_experts, experts);
    B(ffn_up_exps, "ffn_up_exps.weight", hidden, c->expert_ff, c->num_experts,
      experts);
    B(ffn_down_exps, "ffn_down_exps.weight", c->expert_ff, hidden,
      c->num_experts, experts);
  }
  B(shexp_gate_inp, "ffn_gate_inp_shexp.weight", hidden, 1, 1, f32_types);
  B(shexp_gate, "ffn_gate_shexp.weight", hidden, c->shared_expert_ff, 1, dense);
  B(shexp_up, "ffn_up_shexp.weight", hidden, c->shared_expert_ff, 1, dense);
  B(shexp_down, "ffn_down_shexp.weight", c->shared_expert_ff, hidden, 1, dense);
  if (nextn) {
    B(nextn_enorm, "nextn.enorm.weight", hidden, 1, 1, f32_types);
    B(nextn_hnorm, "nextn.hnorm.weight", hc, 1, 1, f32_types);
    B(nextn_eh_proj, "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
    l.nextn_head = layer_mixer(b, prefix, "nextn.hc_head", c, false);
  }
  return l;
}
#undef B
lie_status lie_qwen_gguf_catalog_bind(const lie_gguf_reader *source,
                                      const lie_qwen_gguf_config *trunk,
                                      lie_qwen_gguf_catalog **out,
                                      lie_error *error) {
  if (!source || !out || *out || !lie_gguf_reader_tensors(source))
    return lie_gguf_decode_error(error, LIE_INVALID,
                                 "Invalid Qwen GGUF catalogue output/source");
  lie_qwen_gguf_catalog *w = calloc(1, sizeof(*w));
  if (!w)
    return lie_gguf_decode_error(error, LIE_RESOURCE_LIMIT,
                                 "Cannot allocate Qwen GGUF catalogue");
  *out = w;
  w->info.token_embd = empty_tensor();
  w->info.output = empty_tensor();
  w->info.ple_table = empty_tensor();
  w->info.hc_head = empty_mixer();
  lie_status status =
      lie_qwen_gguf_config_read(source, trunk == NULL, &w->info.config, error);
  if (status != LIE_OK)
    return status;
  binder b = {source, error, true};
  lie_qwen_gguf_config *c = &w->info.config;
  w->info.mtp = trunk != NULL;
  if (trunk) {
    if (!lie_qwen_gguf_config_mtp_matches(c, trunk)) {
      fail(&b, "MTP sidecar architecture or inference constants differ from "
               "the trunk");
      return LIE_INVALID;
    }
    c->vocab_size = trunk->vocab_size;
    w->capacity = 1;
  } else {
    const lie_gguf_tensor_record *t = find(&b, "token_embd.weight");
    if (!t || t->rank != 2) {
      fail(&b, "missing token_embd.weight");
      return LIE_INVALID;
    }
    c->vocab_size = (uint32_t)t->dimensions[1];
    w->info.token_embd = get(&b, "token_embd.weight", c->hidden_size,
                             c->vocab_size, 1, embeddings, N(embeddings), true);
    w->info.output = get(&b, "output.weight", c->hidden_size, c->vocab_size, 1,
                         embeddings, N(embeddings), false);
    if (!w->info.output.data)
      w->info.output = w->info.token_embd;
    w->info.hc_head = mixer(&b, "output_hc", c, false);
    w->info.ple_table = empty_tensor();
    if (c->ple_layer >= 0) {
      t = find(&b, "per_layer_token_embd.weight");
      uint64_t rows = t && t->rank == 2 ? t->dimensions[1] : 0;
      if (rows < c->ple_rows)
        fail(&b, "per_layer_token_embd.weight is missing or too short");
      else
        w->info.ple_table =
            get(&b, "per_layer_token_embd.weight", c->ple_head_dim, rows, 1,
                ple_types, N(ple_types), true);
    }
    w->capacity = c->num_layers;
  }
  w->layers = calloc(w->capacity, sizeof(*w->layers));
  if (!w->layers)
    return lie_gguf_decode_error(error, LIE_RESOURCE_LIMIT,
                                 "Cannot allocate Qwen GGUF layer catalogue");
  if (trunk)
    w->layers[0] = layer(&b, c, c->num_layers, false, false, true);
  else
    for (uint32_t i = 0; i < c->num_layers; ++i)
      w->layers[i] =
          layer(&b, c, i, lie_qwen_gguf_config_is_linear(c, i),
                c->ple_layer >= 0 && i == (uint32_t)c->ple_layer, false);
  if (!b.ok)
    return LIE_INVALID;
  w->info.layers = w->capacity;
  w->bound = true;
  return LIE_OK;
}
void lie_qwen_gguf_catalog_close(lie_qwen_gguf_catalog **out) {
  if (!out || !*out)
    return;
  free((*out)->layers);
  free(*out);
  *out = NULL;
}
const lie_qwen_gguf_catalog_info *
lie_qwen_gguf_catalog_info_get(const lie_qwen_gguf_catalog *w) {
  return w && w->bound ? &w->info : NULL;
}
const lie_qwen_gguf_layer *
lie_qwen_gguf_catalog_layer(const lie_qwen_gguf_catalog *w, size_t i) {
  return w && w->bound && i < w->info.layers ? w->layers + i : NULL;
}
size_t lie_qwen_gguf_catalog_owned_bytes(const lie_qwen_gguf_catalog *w) {
  return w ? sizeof(*w) + (w->layers ? w->capacity * sizeof(*w->layers) : 0)
           : 0;
}
void lie_qwen_gguf_catalog_grow_context(lie_qwen_gguf_catalog *w,
                                        uint32_t requested) {
  if (w && w->bound && requested > w->info.config.context_length)
    w->info.config.context_length = requested;
}
