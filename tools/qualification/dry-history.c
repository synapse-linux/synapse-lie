/* SPDX-License-Identifier: MIT */
/* CPU metadata/penalty projection over saved accepted IDs; never model inference.
 * It does not recover logits, draw RNG, execute commands or repair responses. */
#define _POSIX_C_SOURCE 200809L
#include "lie/dry.h"
#include "lie/qwen_tokenizer.h"
#include "lie/reasoning.h"
#include "lie/text.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <json-c/json.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { HISTORY = 64, MAX_TOKENS = 1048576, PIECE = 65536 };
typedef struct {
  lie_qwen_tokenizer *tokenizer;
  char bytes[PIECE];
} vocabulary;

static void *read_regular(const char *path, size_t limit, size_t *bytes) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) return NULL;
  struct stat st;
  void *data = NULL;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      (uint64_t)st.st_size > limit) goto done;
  data = malloc((size_t)st.st_size + 1);
  if (!data) goto done;
  size_t at = 0;
  while (at < (size_t)st.st_size) {
    ssize_t n = read(fd, (char *)data + at, (size_t)st.st_size - at);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) { free(data); data = NULL; goto done; }
    at += (size_t)n;
  }
  char extra;
  if (read(fd, &extra, 1) != 0) { free(data); data = NULL; goto done; }
  ((char *)data)[at] = 0;
  *bytes = at;
done:
  if (close(fd) && data) { free(data); data = NULL; }
  return data;
}

static FILE *private_output(const char *prefix, const char *suffix) {
  char name[8192];
  int n = snprintf(name, sizeof(name), "%s.%s", prefix, suffix);
  if (n < 0 || (size_t)n >= sizeof(name)) return NULL;
  int fd = open(name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) return NULL;
  FILE *file = fdopen(fd, "wb");
  if (!file) close(fd);
  return file;
}

static int token_piece(void *raw, uint32_t id, const char **out, size_t *count) {
  vocabulary *v = raw;
  lie_error error = {{0}};
  if (id > INT32_MAX || lie_qwen_token_text(v->tokenizer, (int32_t)id,
      v->bytes, sizeof(v->bytes), count, &error) != LIE_OK) return -1;
  *out = v->bytes;
  return 0;
}

/* All admitted breakers are single ASCII bytes. This callback must therefore
 * never be needed for a nonempty cross-token tail. Refuse rather than invent
 * a tokenizer behavior for another breaker configuration. */
static int no_tail(void *raw, const char *text, size_t bytes, uint32_t *ids,
                   size_t capacity, size_t *used) {
  (void)raw; (void)text; (void)ids; (void)capacity;
  if (bytes) return -1;
  *used = 0;
  return 0;
}

static lie_dry_state *make_dry(vocabulary *v, int quote, size_t *records) {
  const char *all[] = {"\n", ":", "\"", "*"};
  const char *without[] = {"\n", ":", "*"};
  lie_dry_breaker *breakers = NULL;
  lie_dry_state *state = NULL;
  uint32_t count = lie_qwen_tokenizer_vocab_size(v->tokenizer);
  if (lie_dry_compile_breakers(count, quote ? all : without, quote ? 4 : 3,
      token_piece, no_tail, v, 32u * 1024u * 1024u, &breakers, records) != LIE_DRY_OK)
    return NULL;
  lie_dry_options options;
  lie_dry_options_init(&options);
  options.multiplier = 1;
  lie_dry_status rc = lie_dry_create(&options, count, breakers, *records,
                                    64u * 1024u * 1024u, &state);
  lie_dry_breakers_free(breakers);
  return rc == LIE_DRY_OK ? state : NULL;
}

int main(int argc, char **argv) {
  if (argc != 5) return 2;
  int status = 1;
  void *header = NULL, *input = NULL;
  json_tokener *parser = NULL;
  json_object *ids = NULL;
  lie_gguf_catalog *catalog = NULL;
  lie_qwen_tokenizer *tokenizer = NULL;
  lie_dry_state *control = NULL, *candidate = NULL;
  FILE *out = NULL, *answer = NULL, *thought = NULL;
  uint32_t *tokens = NULL;
  umask(077);
  errno = 0;
  char *end = NULL;
  uint64_t logical = strtoull(argv[2], &end, 10);
  if (errno || !*argv[2] || !end || *end || !logical || argv[2][0] == '-') goto done;
  size_t header_bytes = 0, input_bytes = 0;
  header = read_regular(argv[1], LIE_GGUF_HEADER_LIMIT, &header_bytes);
  input = read_regular(argv[3], 16u * 1024u * 1024u, &input_bytes);
  if (!header || !input || input_bytes > INT_MAX) goto done;
  lie_error error = {{0}};
  if (lie_gguf_catalog_parse(header, header_bytes, logical, &catalog, &error) != LIE_OK ||
      lie_qwen_tokenizer_open(catalog, &tokenizer, &error) != LIE_OK) goto done;
  parser = json_tokener_new();
  if (!parser) goto done;
  json_tokener_set_flags(parser, JSON_TOKENER_STRICT);
  ids = json_tokener_parse_ex(parser, input, (int)input_bytes);
  if (json_tokener_get_error(parser) != json_tokener_success || !ids ||
      !json_object_is_type(ids, json_type_array)) goto done;
  for (size_t at = json_tokener_get_parse_end(parser); at < input_bytes; ++at)
    if (!isspace((unsigned char)((char *)input)[at])) goto done;
  size_t count = json_object_array_length(ids);
  if (!count || count > MAX_TOKENS) goto done;
  tokens = calloc(count, sizeof(*tokens));
  if (!tokens) goto done;
  uint32_t vocab = lie_qwen_tokenizer_vocab_size(tokenizer);
  for (size_t i = 0; i < count; ++i) {
    json_object *id = json_object_array_get_idx(ids, i);
    if (!json_object_is_type(id, json_type_int)) goto done;
    int64_t number = json_object_get_int64(id);
    if (number < 0 || (uint64_t)number >= vocab || number > INT32_MAX) goto done;
    tokens[i] = (uint32_t)number;
  }
  vocabulary words = {.tokenizer = tokenizer};
  size_t original_records = 0, candidate_records = 0;
  control = make_dry(&words, 1, &original_records);
  candidate = make_dry(&words, 0, &candidate_records);
  if (!control || !candidate) goto done;
  int32_t quote = -1;
  size_t quote_count = 0;
  if (lie_qwen_tokenize(tokenizer, "\"", 1, 0, &quote, 1, &quote_count,
                        &error) != LIE_OK || quote_count != 1 || quote < 0)
    goto done;
  size_t quote_bytes = 0;
  if (lie_qwen_token_text(tokenizer, quote, words.bytes, sizeof(words.bytes),
                          &quote_bytes, &error) != LIE_OK || quote_bytes != 1 ||
      words.bytes[0] != '"') goto done;
  lie_reasoning_format format = {.abi_version=LIE_REASONING_FORMAT_ABI,
      .struct_bytes=sizeof(format), .supported=1, .open_text="<think>\n",
      .close_marker="</think>", .close_text="\n</think>\n\n"};
  lie_reasoning_decoder decoder;
  if (!lie_reasoning_decoder_init_format(&decoder, true, &format)) goto done;
  out = private_output(argv[4], "annotations.json");
  if (!out) goto done;
  answer = private_output(argv[4], "answer");
  if (!answer) goto done;
  thought = private_output(argv[4], "thought");
  if (!thought) goto done;
  if (fprintf(out, "{\"CPU_metadata_and_DRY_only\":true,\"new_model_forward\":false,"
      "\"RNG_drawn\":false,\"input_tokens\":%zu,\"unknown_initial_history_tokens\":%d,"
      "\"control_breaker_records\":%zu,\"candidate_breaker_records\":%zu,\"rows\":[",
      count, HISTORY, original_records, candidate_records) < 0) goto done;
  lie_utf8_decoder utf8 = {0};
  char piece[PIECE], decoded[3*PIECE+4];
  char t[3*PIECE+4+LIE_REASONING_MARKER_BYTES], a[sizeof(t)];
  uint64_t answer_at = 0, thought_at = 0;
  for (size_t i = 0; i <= count; ++i) {
    size_t n = 0, dn = 0, tn = 0, an = 0;
    float p = 0, q = 0, quote_p = 0, quote_q = 0;
    if (i < count) {
      if (lie_qwen_token_text(tokenizer, (int32_t)tokens[i], piece, sizeof(piece),
                              &n, &error) != LIE_OK) goto done;
      lie_dry_prepare(control); lie_dry_prepare(candidate);
      p = -lie_dry_adjust(control, tokens[i], 0);
      q = -lie_dry_adjust(candidate, tokens[i], 0);
      quote_p = -lie_dry_adjust(control, (uint32_t)quote, 0);
      quote_q = -lie_dry_adjust(candidate, (uint32_t)quote, 0);
      if (!isfinite(p) || !isfinite(q) || p < 0 || q < 0) goto done;
      if (!isfinite(quote_p) || !isfinite(quote_q) || quote_p < 0 || quote_q < 0)
        goto done;
    }
    if (!lie_utf8_feed(&utf8, piece, n, i == count, decoded, sizeof(decoded), &dn) ||
        !lie_reasoning_feed(&decoder, decoded, dn, i == count,
                            t, a, sizeof(t), &tn, &an)) goto done;
    if (fwrite(t, 1, tn, thought) != tn || fwrite(a, 1, an, answer) != an) goto done;
    if (i < count) {
      if (fprintf(out, "%s{\"ordinal\":%zu,\"last64_known\":%s,"
          "\"control_penalty\":%.9g,\"candidate_penalty\":%.9g,"
          "\"control_quote_penalty\":%.9g,\"candidate_quote_penalty\":%.9g,"
          "\"piece_contains_quote\":%s,\"thought_begin\":%"PRIu64","
          "\"thought_end\":%"PRIu64",\"answer_begin\":%"PRIu64","
          "\"answer_end\":%"PRIu64"}", i ? "," : "", i,
          i >= HISTORY ? "true" : "false", p, q, quote_p, quote_q,
          memchr(piece, '"', n) ? "true" : "false",
          thought_at, thought_at + tn, answer_at, answer_at + an) < 0) goto done;
      if (lie_dry_accept(control, tokens+i, 1) != LIE_DRY_OK ||
          lie_dry_accept(candidate, tokens+i, 1) != LIE_DRY_OK) goto done;
    }
    thought_at += tn; answer_at += an;
  }
  if (fprintf(out, "],\"answer_bytes\":%"PRIu64",\"thought_bytes\":%"PRIu64","
      "\"reasoning_open\":%s,\"logits_available\":false,\"quality_cause_proven\":false}\n",
      answer_at, thought_at, decoder.active ? "true" : "false") < 0) goto done;
  status = 0;
done:
  if (out && fclose(out)) status = 1;
  if (answer && fclose(answer)) status = 1;
  if (thought && fclose(thought)) status = 1;
  lie_dry_destroy(control); lie_dry_destroy(candidate);
  lie_qwen_tokenizer_close(&tokenizer); lie_gguf_catalog_close(&catalog);
  json_object_put(ids);
  if (parser) json_tokener_free(parser);
  free(tokens); free(input); free(header);
  if (status) fputs("Saved-history DRY projection refused\n", stderr);
  else puts("{\"passed\":true,\"CPU_metadata_and_DRY_only\":true,\"model_forward\":false}");
  return status;
}
