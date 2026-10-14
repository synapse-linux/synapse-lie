/* SPDX-License-Identifier: MIT */
/* Exact-token GLM logit witness inside the retained synapse-lie-bench binary.
 * This diagnostic deliberately reports no performance rate. */
#define _POSIX_C_SOURCE 200809L
#include "lie/executor.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <json-c/json.h>
#include <limits.h>
#include <math.h>
#include <openssl/evp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "F32 frontier witness requires IEEE binary32");

int lie_glm53_frozen_bench_main(int, char **);

static bool digest(const void *data, size_t bytes, char hex[65]) {
    unsigned char value[32];
    unsigned count = 0;
    if (!EVP_Digest(data, bytes, value, &count, EVP_sha256(), NULL) || count != 32)
        return false;
    for (unsigned i = 0; i < 32; ++i)
        snprintf(hex + 2 * i, 3, "%02x", value[i]);
    return true;
}

static bool ids_digest(const int32_t *ids, size_t count, char hex[65]) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), NULL) == 1;
    for (size_t i = 0; ok && i < count; ++i) {
        uint32_t v = (uint32_t)ids[i];
        unsigned char bytes[4] = {(unsigned char)v, (unsigned char)(v >> 8),
                                  (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
        ok = EVP_DigestUpdate(ctx, bytes, sizeof(bytes)) == 1;
    }
    unsigned char value[32];
    unsigned n = 0;
    ok = ok && EVP_DigestFinal_ex(ctx, value, &n) == 1 && n == 32;
    EVP_MD_CTX_free(ctx);
    if (ok) for (unsigned i = 0; i < 32; ++i)
        snprintf(hex + 2 * i, 3, "%02x", value[i]);
    return ok;
}

static bool number(const char *text, unsigned lo, unsigned hi, unsigned *out) {
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || !*text || *text == '-' || *end || value < lo || value > hi)
        return false;
    *out = (unsigned)value;
    return true;
}

static bool read_tokens(const char *path, unsigned context, unsigned tg,
                        int32_t **out, size_t *count,
                        char file_hash[65], char physical_hash[65]) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st;
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
              st.st_size <= 8 * 1024 * 1024;
    char *data = ok ? malloc((size_t)st.st_size + 1) : NULL;
    ok = ok && data != NULL;
    size_t bytes = 0;
    while (ok && bytes < (size_t)st.st_size) {
        ssize_t got = read(fd, data + bytes, (size_t)st.st_size - bytes);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) { ok = false; break; }
        bytes += (size_t)got;
    }
    if (close(fd)) ok = false;
    if (!ok) { free(data); return false; }
    data[bytes] = 0;
    ok = digest(data, bytes, file_hash);
    json_tokener *tokener = ok ? json_tokener_new_ex(4) : NULL;
    if (!tokener) { free(data); return false; }
    json_tokener_set_flags(tokener, JSON_TOKENER_STRICT);
    json_object *array = json_tokener_parse_ex(tokener, data, (int)bytes + 1);
    size_t end = json_tokener_get_parse_end(tokener);
    while (end < bytes && (data[end] == ' ' || data[end] == '\n' ||
                           data[end] == '\r' || data[end] == '\t')) ++end;
    ok = json_tokener_get_error(tokener) == json_tokener_success &&
         (end == bytes || end == bytes + 1) &&
         json_object_is_type(array, json_type_array);
    size_t n = ok ? json_object_array_length(array) : 0;
    ok = ok && n > 0 && n <= (size_t)context - tg;
    int32_t *ids = ok ? malloc(n * sizeof(*ids)) : NULL;
    ok = ok && ids != NULL;
    for (size_t i = 0; ok && i < n; ++i) {
        json_object *item = json_object_array_get_idx(array, i);
        int64_t value = json_object_get_int64(item);
        ok = json_object_is_type(item, json_type_int) && value >= 0 &&
             value <= INT32_MAX;
        if (ok) ids[i] = (int32_t)value;
    }
    if (ok) ok = ids_digest(ids, n, physical_hash);
    if (array) json_object_put(array);
    json_tokener_free(tokener);
    free(data);
    if (!ok) { free(ids); return false; }
    *out = ids;
    *count = n;
    return true;
}

static json_object *record(const char *event) {
    json_object *row = json_object_new_object();
    if (row) json_object_object_add(row, "event", json_object_new_string(event));
    return row;
}

static bool emit(FILE *stream, json_object *row) {
    if (!row) return false;
    bool ok = fputs(json_object_to_json_string_ext(row, JSON_C_TO_STRING_PLAIN), stream) >= 0 &&
              fputc('\n', stream) != EOF && fflush(stream) == 0;
    json_object_put(row);
    return ok;
}

static bool frontier(lie_sequence *sequence, float *logits, unsigned vocab,
                     FILE *binary, FILE *jsonl, const char *phase,
                     unsigned step, int32_t emitted, lie_error *error) {
    size_t actual = 0;
    if (lie_sequence_logits(sequence, logits, vocab, &actual, error) != LIE_OK ||
        actual != vocab) return false;
    int32_t best = 0;
    float next = -INFINITY;
    for (unsigned i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i])) {
            snprintf(error->message, sizeof(error->message), "Non-finite GLM frontier");
            return false;
        }
        if (i && logits[i] > logits[best]) { next = logits[best]; best = (int32_t)i; }
        else if ((int32_t)i != best && logits[i] > next) next = logits[i];
    }
    off_t offset = ftello(binary);
    char hash[65];
    if (offset < 0 || !digest(logits, actual * sizeof(*logits), hash) ||
        fwrite(logits, sizeof(*logits), actual, binary) != actual || fflush(binary)) {
        snprintf(error->message, sizeof(error->message), "Cannot save GLM frontier");
        return false;
    }
    json_object *row = record("frontier");
    if (!row) {
        snprintf(error->message, sizeof(error->message), "Cannot record GLM frontier");
        return false;
    }
    json_object_object_add(row, "phase", json_object_new_string(phase));
    json_object_object_add(row, "decode_step", json_object_new_int((int)step));
    json_object_object_add(row, "emitted_id", json_object_new_int(emitted));
    json_object_object_add(row, "offset_bytes", json_object_new_int64((int64_t)offset));
    json_object_object_add(row, "float_count", json_object_new_int((int)vocab));
    json_object_object_add(row, "sha256", json_object_new_string(hash));
    json_object_object_add(row, "argmax_id", json_object_new_int(best));
    json_object_object_add(row, "argmax_margin", json_object_new_double((double)logits[best] - next));
    return emit(jsonl, row);
}

static void help(void) {
    puts("Usage: synapse-lie-bench --suite glm-quality --model GGUF --tokens-file JSON-IDS --output NEW-JSONL --logits-file NEW-BIN [--context 32768] [--chunk 2048] [--tg 128]\n"
         "CPU input preflight: replace model/output/logits-file with --validate-input-only.\n"
         "Original physical IDs, full F32 prefill and every emitted decode frontier. No performance rate; shared GPU requires fresh coordinated admission.");
}

static int quality_main(int argc, char **argv) {
    const uint32_t endian_probe = 1;
    if (*(const unsigned char *)&endian_probe != 1) {
        fputs("GLM quality witness requires a little-endian host\n", stderr);
        return 2;
    }
    const char *model = NULL, *tokens = NULL, *output = NULL, *logits_path = NULL;
    unsigned context = 32768, chunk = 2048, tg = 128;
    bool validate = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help")) { help(); return 0; }
        if (!strcmp(argv[i], "--validate-input-only")) { validate = true; continue; }
        if (i + 1 >= argc) goto usage;
        const char *key = argv[i], *value = argv[++i];
        if (!strcmp(key, "--suite")) { if (strcmp(value, "glm-quality")) goto usage; }
        else if (!strcmp(key, "--model")) model = value;
        else if (!strcmp(key, "--tokens-file")) tokens = value;
        else if (!strcmp(key, "--output")) output = value;
        else if (!strcmp(key, "--logits-file")) logits_path = value;
        else if (!strcmp(key, "--context")) { if (!number(value, 1, 1048576, &context)) goto usage; }
        else if (!strcmp(key, "--chunk")) { if (!number(value, 1, 2048, &chunk)) goto usage; }
        else if (!strcmp(key, "--tg")) { if (!number(value, 1, 256, &tg)) goto usage; }
        else goto usage;
    }
    if (!tokens || context <= tg ||
        (validate ? (model || output || logits_path) : (!model || !output || !logits_path))) goto usage;
    int32_t *ids = NULL;
    size_t count = 0;
    char file_hash[65], physical_hash[65];
    if (!read_tokens(tokens, context, tg, &ids, &count, file_hash, physical_hash)) {
        fputs("Invalid GLM physical-token input\n", stderr);
        return 2;
    }
    if (validate) {
        json_object *row = record("input_validation");
        if (!row) { free(ids); return 1; }
        json_object_object_add(row, "gpu_executed", json_object_new_boolean(false));
        json_object_object_add(row, "prompt_tokens", json_object_new_int64((int64_t)count));
        json_object_object_add(row, "file_sha256", json_object_new_string(file_hash));
        json_object_object_add(row, "physical_ids_sha256", json_object_new_string(physical_hash));
        bool ok = emit(stdout, row);
        free(ids);
        return ok ? 0 : 1;
    }
    int out_fd = open(output, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (out_fd < 0) { perror("Exclusive GLM quality report"); free(ids); return 1; }
    FILE *jsonl = fdopen(out_fd, "w");
    if (!jsonl) { close(out_fd); free(ids); return 1; }
    int binary_fd = open(logits_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    FILE *binary = binary_fd < 0 ? NULL : fdopen(binary_fd, "wb");
    if (!binary && binary_fd >= 0) close(binary_fd);
    lie_model *loaded = NULL;
    lie_sequence *sequence = NULL;
    float *values = NULL;
    json_object *outputs = NULL;
    lie_error error = {{0}};
    int result = 1;
    unsigned emitted = 0;
    bool stopped = false, complete = false;
    if (!binary) { snprintf(error.message, sizeof(error.message), "Exclusive GLM quality logits file failed"); goto done; }
    json_object *intro = record("identity");
    if (!intro) { snprintf(error.message, sizeof(error.message), "Cannot record GLM quality identity"); goto done; }
    json_object_object_add(intro, "schema", json_object_new_string("synapse-lie.glm53-quality.v1"));
    json_object_object_add(intro, "suite", json_object_new_string("glm-quality"));
    json_object_object_add(intro, "performance_evidence", json_object_new_boolean(false));
    json_object_object_add(intro, "model", json_object_new_string(model));
    json_object_object_add(intro, "file_sha256", json_object_new_string(file_hash));
    json_object_object_add(intro, "physical_ids_sha256", json_object_new_string(physical_hash));
    json_object_object_add(intro, "prompt_tokens", json_object_new_int64((int64_t)count));
    json_object_object_add(intro, "context_capacity", json_object_new_int((int)context));
    json_object_object_add(intro, "prefill_chunk", json_object_new_int((int)chunk));
    json_object_object_add(intro, "output_limit", json_object_new_int((int)tg));
    if (!emit(jsonl, intro)) goto done;
    lie_model_options options = {LIE_EXECUTOR_ABI, sizeof(options), context, chunk};
    if (lie_backend_open(model, &options, &loaded, &error) != LIE_OK) goto done;
    lie_model_info info = {0};
    if (lie_model_get_info(loaded, &info, &error) != LIE_OK ||
        info.context_tokens != context || info.vocab_tokens < 2 || info.vocab_tokens > 1048576) {
        snprintf(error.message, sizeof(error.message), "Invalid GLM model information");
        goto done;
    }
    values = malloc((size_t)info.vocab_tokens * sizeof(*values));
    if (!values) { snprintf(error.message, sizeof(error.message), "Cannot allocate GLM logit witness"); goto done; }
    if (lie_sequence_create(loaded, &sequence, &error) != LIE_OK) goto done;
    for (size_t end = 0; end < count;) {
        size_t next = count - end > chunk ? end + chunk : count;
        if (lie_sequence_prefill(sequence, ids, next, &error) != LIE_OK) goto done;
        end = next;
    }
    if (!frontier(sequence, values, info.vocab_tokens, binary, jsonl, "prefill", 0, -1, &error)) goto done;
    outputs = json_object_new_array();
    if (!outputs) { snprintf(error.message, sizeof(error.message), "Cannot allocate GLM ID witness"); goto done; }
    for (unsigned step = 0; step < tg; ++step) {
        lie_decode_result decoded = {0};
        if (lie_sequence_decode(sequence, &decoded, &error) != LIE_OK ||
            decoded.emitted > 1 || decoded.stop > 1 ||
            (!decoded.emitted && !decoded.stop) ||
            (decoded.emitted && (decoded.token < 0 || (unsigned)decoded.token >= info.vocab_tokens)) ||
            decoded.position != count + emitted + decoded.emitted) {
            if (!error.message[0]) snprintf(error.message, sizeof(error.message), "Invalid GLM decode result");
            goto done;
        }
        if (decoded.emitted) {
            json_object_array_add(outputs, json_object_new_int(decoded.token));
            ++emitted;
            if (!frontier(sequence, values, info.vocab_tokens, binary, jsonl,
                          "decode", emitted, decoded.token, &error)) {
                goto done;
            }
        }
        if (decoded.stop) { stopped = true; break; }
    }
    complete = true;
done:
    if (sequence && lie_sequence_close(&sequence, &error) != LIE_OK) complete = false;
    if (loaded && lie_model_close(&loaded, &error) != LIE_OK) complete = false;
    if (binary && fclose(binary)) {
        complete = false;
        snprintf(error.message, sizeof(error.message), "Cannot close GLM frontier file");
    }
    if (complete) {
        json_object *last = record("complete");
        if (last) {
            json_object_object_add(last, "output_ids", outputs);
            outputs = NULL;
            json_object_object_add(last, "output_tokens", json_object_new_int((int)emitted));
            json_object_object_add(last, "stopped", json_object_new_boolean(stopped));
            json_object_object_add(last, "frontiers", json_object_new_int((int)emitted + 1));
            json_object_object_add(last, "float_count_per_frontier", json_object_new_int((int)info.vocab_tokens));
            json_object_object_add(last, "run_complete", json_object_new_boolean(true));
            if (emit(jsonl, last)) result = 0;
        }
    }
    if (outputs) json_object_put(outputs);
    if (result) {
        json_object *failed = record("failed");
        if (failed) {
            json_object_object_add(failed, "exit_code", json_object_new_int(1));
            json_object_object_add(failed, "error", json_object_new_string(error.message));
            (void)emit(jsonl, failed);
        }
    }
    if (fclose(jsonl)) result = 1;
    free(values);
    free(ids);
    return result;
usage:
    fputs("Invalid GLM quality arguments; use --suite glm-quality --help\n", stderr);
    return 2;
}

int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; ++i)
        if (!strcmp(argv[i], "--suite") && !strcmp(argv[i + 1], "glm-quality"))
            return quality_main(argc, argv);
    return lie_glm53_frozen_bench_main(argc, argv);
}
