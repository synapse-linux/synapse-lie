/* SPDX-License-Identifier: MIT */
/* One-shot, same-artifact independent target-forward diagnostic. No sampler,
 * generated answer, task score, MTP predictor or CPU neural fallback. The
 * private case uses the existing mtp-frontier-capture input contract. */
#define _POSIX_C_SOURCE 200809L
#include "reference_cpu_guard.h"
#include "reference_prefix_input.h"
#include "llama.h"
#ifdef LIE_QUAL_REFERENCE_NEXTN
#error "Untyped NextN readback cannot qualify four residual streams; use the typed head trace"
#endif
#if defined(LIE_QUAL_REFERENCE_HEAD_ROWS) && !defined(LIE_QUAL_REFERENCE_HEAD_TRACE)
#error "Raw final-head capture requires the typed graph observer"
#endif
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
#include "reference_head_trace.h"
#if defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_ACTIVATION_TRACE)
#error "Only one graph observer can be installed"
#endif
#endif
#if defined(LIE_QUAL_ACTIVATION_PROMPT_TAIL) && !defined(LIE_QUAL_ACTIVATION_TRACE)
#error "Prompt-tail observation requires activation tracing"
#endif
#if defined(LIE_QUAL_ACTIVATION_DECODE_TAIL) && (!defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_ACTIVATION_PROMPT_TAIL))
#error "Decode-tail observation requires a single activation-trace position"
#endif
#if defined(LIE_QUAL_GDN_BOUNDARY) && !defined(LIE_QUAL_ACTIVATION_DECODE_TAIL)
#error "The GDN state read requires tracing the last physical token"
#endif
#ifdef LIE_QUAL_GDN_BOUNDARY
#include "sqlite_gdn_frontier.h"
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
#include "layer0_reference.h"
static lie_qual_layer0_reference *layer0_reader;
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
#include "reference_hc_precision.h"
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
#error "Use one independently qualified observation per reference client"
#endif
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
#include "reference_activation_trace.h"
static lie_qual_reference_trace *activation_trace;
#endif

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/evp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "The diagnostic exports IEEE F32 rows");
_Static_assert(sizeof(llama_token) == sizeof(int32_t), "Token ABI changed");
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The qualified private F32 format is little endian"
#endif

enum { VOCAB = 248320, CONTEXT = 262144, CHUNK = 2048,
       INPUT_LIMIT = 8 * 1024 * 1024 };
static volatile sig_atomic_t interrupted;
static void stop(int signum) { (void)signum; interrupted = 1; }
static bool loading(float progress, void *data) {
    (void)progress; (void)data; return !interrupted;
}

static bool digest(const void *data, size_t bytes, char hash[65]) {
    unsigned char out[EVP_MAX_MD_SIZE]; unsigned n = 0;
    if (EVP_Digest(data, bytes, out, &n, EVP_sha256(), NULL) != 1 || n != 32)
        return false;
    for (unsigned i = 0; i < n; ++i)
        snprintf(hash + 2 * i, 3, "%02x", out[i]);
    return true;
}

static json_object *read_case(const char *path, const char *expected) {
    if (strlen(expected) != 64 || strspn(expected, "0123456789abcdef") != 64)
        return NULL;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat st;
    if (fd < 0) return NULL;
    bool valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
        ((st.st_mode & 0777) == 0600 || (st.st_mode & 0777) == 0400) &&
        st.st_size > 0 && st.st_size <= INPUT_LIMIT;
    size_t size = valid ? (size_t)st.st_size : 0, at = 0;
    char *raw = valid ? malloc(size + 1) : NULL;
    while (raw && at < size) {
        ssize_t n = read(fd, raw + at, size - at);
        if (n < 0 && errno == EINTR && !interrupted) continue;
        if (n <= 0 || interrupted) break;
        at += (size_t)n;
    }
    close(fd);
    char hash[65]; json_object *j = NULL;
    if (raw && at == size && digest(raw, size, hash) && !strcmp(hash, expected)) {
        raw[size] = 0;
        struct json_tokener *tok = json_tokener_new();
        if (tok) {
            json_tokener_set_flags(tok, JSON_TOKENER_STRICT);
            j = json_tokener_parse_ex(tok, raw, (int)size);
            size_t end = json_tokener_get_parse_end(tok);
            while (end < size && (raw[end] == ' ' || raw[end] == '\n' ||
                                 raw[end] == '\r' || raw[end] == '\t')) ++end;
            if (json_tokener_get_error(tok) != json_tokener_success || end != size ||
                !j || !json_object_is_type(j, json_type_object)) {
                json_object_put(j); j = NULL;
            }
            json_tokener_free(tok);
        }
    }
    free(raw); return j;
}

static bool equal_integer(json_object *j, const char *key, int64_t expected) {
    json_object *v = NULL;
    return json_object_object_get_ex(j, key, &v) &&
        json_object_is_type(v, json_type_int) && json_object_get_int64(v) == expected;
}

static llama_token *tokens(json_object *j, const char *key, size_t *count) {
    return lie_reference_input_tokens(j, key, count, CONTEXT, VOCAB);
}

static bool no_cpu_graphs(void) {
    struct lie_reference_cpu_guard_counts c = lie_reference_cpu_guard_counts();
    return lie_reference_cpu_guard_intact() && !c.direct_graphs_refused &&
           !c.planned_graphs_refused;
}

static bool decode(struct llama_context *ctx, struct llama_batch *batch,
                   const llama_token *input, size_t count, size_t position) {
    if (interrupted || !no_cpu_graphs() || !count || count > CHUNK) return false;
    batch->n_tokens = (int32_t)count;
    for (size_t i = 0; i < count; ++i) {
        batch->token[i] = input[i];
        batch->pos[i] = (llama_pos)(position + i);
        batch->n_seq_id[i] = 1;
        batch->seq_id[i][0] = 0;
        batch->logits[i] = i + 1 == count;
    }
#ifdef LIE_QUAL_ACTIVATION_TRACE
    if (activation_trace && !lie_qual_reference_trace_batch(activation_trace,position,count))
        return false;
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
    if(layer0_reader)layer0_reader->active=position==0&&count==CHUNK;
#endif
    bool ok = llama_decode(ctx, *batch) == 0 && no_cpu_graphs() && !interrupted;
#ifdef LIE_QUAL_LAYER0_TRACE
    if(layer0_reader){layer0_reader->active=false;if(layer0_reader->failed)ok=false;}
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
    if (activation_trace) {
        activation_trace->active = false;
        if (activation_trace->failed) ok = false;
    }
#endif
    return ok;
}

#if !defined(LIE_QUAL_REFERENCE_HEAD_TRACE) || defined(LIE_QUAL_REFERENCE_HEAD_ROWS)
static bool write_bounded_values(int dir, const char *name, const float *row, size_t count,
                                 size_t limit, char hash[65]) {
    if (!name || !row || !count || count > limit) return false;
    size_t bytes = count * sizeof(float), at = 0;
    for (size_t i = 0; i < count; ++i) if (!isfinite(row[i])) return false;
    if (!digest(row, bytes, hash)) return false;
    int fd = openat(dir, name, O_WRONLY | O_CREAT | O_EXCL |
                    O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    const unsigned char *p = (const unsigned char *)row;
    while (at < bytes) {
        ssize_t n = write(fd, p + at, bytes - at);
        if (n < 0 && errno == EINTR && !interrupted) continue;
        if (n <= 0 || interrupted) break;
        at += (size_t)n;
    }
    bool ok = at == bytes && !fsync(fd);
    if (close(fd)) ok = false;
    return ok;
}

static bool write_values(int dir, const char *name, const float *row, size_t count, char hash[65]) {
    return write_bounded_values(dir, name, row, count, VOCAB, hash);
}

static bool write_row(int dir, const float *row, char hash[65]) {
    return write_values(dir,"target-logits.f32",row,VOCAB,hash);
}
#endif
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
/* Only these aggregates leave the model process. No element of either
 * activation row is saved unless HEAD_ROWS is explicitly enabled. */
static json_object *head_summary(const float *row, size_t count) {
    char hash[65];
    if (!digest(row, count*sizeof(*row), hash)) return NULL;
    double sum=0, squared=0;
    for (size_t i=0; i<count; ++i) {
        if (!isfinite(row[i])) return NULL;
        const double x=row[i];
        sum+=x;
        squared+=x*x;
    }
    json_object *summary=json_object_new_object();
    if (!summary) return NULL;
    json_object_object_add(summary,"elements",json_object_new_uint64(count));
    json_object_object_add(summary,"sha256",json_object_new_string(hash));
    json_object_object_add(summary,"mean",json_object_new_double(sum/count));
    json_object_object_add(summary,"rms",json_object_new_double(sqrt(squared/count)));
    return summary;
}
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
struct layer0_output {int dir;json_object *artifacts;};
static bool write_layer0(void *data,enum lie_qual_layer0_role role,const float *values,size_t count) {
    struct layer0_output *out=data;const char *name=lie_qual_layer0_filename(role);char hash[65];
    if(!name||!write_values(out->dir,name,values,count,hash))return false;
    json_object *row=json_object_new_object();if(!row)return false;
    json_object_object_add(row,"bytes",json_object_new_uint64(count*sizeof(float)));
    json_object_object_add(row,"sha256",json_object_new_string(hash));
    json_object_object_add(out->artifacts,name,row);return true;
}
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
static bool write_hc_precision(void *data,enum lie_qual_reference_hc_role role,const float *values,size_t count){
    struct layer0_output *out=data;const char *name=lie_qual_reference_hc_filename(role);char hash[65];
    if(!name||!write_values(out->dir,name,values,count,hash))return false;
    json_object *row=json_object_new_object();if(!row)return false;
    json_object_object_add(row,"bytes",json_object_new_uint64(count*sizeof(float)));
    json_object_object_add(row,"sha256",json_object_new_string(hash));
    json_object_object_add(out->artifacts,name,row);return true;
}
#endif
#endif

#ifdef LIE_QUAL_ACTIVATION_TRACE
struct trace_output { int dir; json_object *artifacts; };
static bool write_activation(void *data, uint32_t layer,
    enum lie_qual_activation_component role, const float *values, size_t count) {
    struct trace_output *out=data; char name[64], hash[65];
    if (!lie_qual_activation_filename(name,sizeof(name),layer,role) ||
        !write_values(out->dir,name,values,count,hash)) return false;
    json_object *row=json_object_new_object();
    if (!row) return false;
    json_object_object_add(row,"bytes",json_object_new_uint64(count*sizeof(float)));
    json_object_object_add(row,"sha256",json_object_new_string(hash));
    json_object_object_add(out->artifacts,name,row);
    return true;
}
#endif

int main(int argc, char **argv) {
    bool check_only = argc == 4 && !strcmp(argv[1], "--check-input");
    if (!check_only && argc != 5) {
        fputs("Usage: reference-prefix-logits MODEL CASE SHA256 OUTPUT_DIRECTORY\n"
              "       reference-prefix-logits --check-input CASE SHA256\n", stderr);
        return 2;
    }
    umask(0077); signal(SIGINT, stop); signal(SIGTERM, stop);
    json_object *input = read_case(argv[2], argv[3]), *rope = NULL;
    size_t n_prompt = 0, n_prefix = 0;
    llama_token *prompt = input ? tokens(input, "prompt_ids", &n_prompt) : NULL;
    llama_token *prefix = input ? tokens(input, "prefix_ids", &n_prefix) : NULL;
    bool valid = input && prompt && prefix && n_prompt + n_prefix + 16 < CONTEXT &&
        equal_integer(input, "context", CONTEXT) && equal_integer(input, "chunk", CHUNK) &&
        equal_integer(input, "warmup_cycles", 0) &&
        json_object_object_get_ex(input, "rope", &rope) &&
        json_object_is_type(rope, json_type_string) &&
        json_object_get_string_len(rope) == 6 && !strcmp(json_object_get_string(rope), "native");
    int code = 2, dir = -1;
    const char *status = "INPUT_INVALID";
    struct llama_model *model = NULL;
    struct llama_context *ctx = NULL;
    struct llama_batch batch = {0};
    bool backend_started = false, batch_created = false;
    char row_hash[65] = "";
#ifdef LIE_QUAL_GDN_BOUNDARY
    char state_hash[65] = "", conv_hash[65] = "";
    valid = valid && lie_qual_sqlite_gdn_case(n_prompt, n_prefix);
#endif
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
    lie_qual_reference_head_trace head = {0};
    json_object *residual_summary = NULL, *mixed_summary = NULL;
    double apostrophe_margin = 0;
    unsigned apostrophe_rank = 1, combined_rank = 1;
#endif
    struct stat before = {0}, after = {0};
#ifdef LIE_QUAL_LAYER0_TRACE
    lie_qual_layer0_trace layer0_sink={0};
    lie_qual_layer0_reference layer0={.sink=&layer0_sink};
    struct layer0_output layer0_output={.dir=-1,.artifacts=NULL};
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
    lie_qual_reference_hc hc_precision={.base=&layer0,.write=write_hc_precision,.context=&layer0_output};
#endif
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
    lie_qual_activation_trace trace_sink={0};
    lie_qual_reference_trace trace_reader={0};
    lie_qual_reference_trace_failure trace_failure={0};
    struct trace_output trace_output={.dir=-1,.artifacts=NULL};
#endif
#if defined(LIE_QUAL_REFERENCE_HEAD_TRACE) || (defined(LIE_QUAL_ACTIVATION_DECODE_TAIL) && !defined(LIE_QUAL_GDN_BOUNDARY))
    valid = valid && n_prefix > 0;
#endif
    if (!valid) goto done;
    if (check_only) { status = "INPUT_VALIDATED_ONLY"; code = 0; goto done; }

    llama_backend_init(); backend_started = true;
    if (!lie_reference_cpu_guard_install()) { status = "CPU_GUARD_UNAVAILABLE"; goto done; }
    ggml_backend_dev_t gpu = NULL;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (gpu) { status = "MULTIPLE_GPU_DEVICES"; goto done; }
            gpu = dev;
        } else if (type != GGML_BACKEND_DEVICE_TYPE_CPU) {
            status = "UNQUALIFIED_ACCELERATOR"; goto done;
        }
    }
    if (!gpu) { status = "GPU_REQUIRED_NO_CPU_FALLBACK"; code = 69; goto done; }
    if (lstat(argv[1], &before) || !S_ISREG(before.st_mode) ||
        before.st_size != INT64_C(147207127040) || before.st_blocks * 512LL < (1LL << 30)) {
        status = "ORIGINAL_MODEL_METADATA_REQUIRED"; goto done;
    }
    if (mkdir(argv[4], 0700) ||
        (dir = open(argv[4], O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)) < 0) {
        status = "PRIVATE_OUTPUT_DIRECTORY_REQUIRED"; goto done;
    }

    ggml_backend_dev_t devices[] = {gpu, NULL};
    struct llama_model_tensor_buft_override placements[] = {
        {"^token_embd\\.weight$", ggml_backend_dev_buffer_type(gpu)}, {NULL, NULL}
    };
    struct llama_model_params mp = llama_model_default_params();
    mp.devices = devices; mp.tensor_buft_overrides = placements;
    mp.n_gpu_layers = -1; mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.check_tensors = false; mp.no_alloc = false; mp.load_mtp = false;
    mp.progress_callback = loading; mp.progress_callback_user_data = NULL;
    model = llama_model_load_from_file(argv[1], mp);
    if (!model || !no_cpu_graphs() || llama_model_n_layer(model) != 48 ||
        llama_vocab_n_tokens(llama_model_get_vocab(model)) != VOCAB) {
        status = "MODEL_BINDING_FAILED"; goto done;
    }
#ifdef LIE_QUAL_ACTIVATION_TRACE
    trace_output.dir=dir; trace_output.artifacts=json_object_new_object();
    lie_qual_activation_geometry geometry={48,(uint32_t)llama_model_n_embd(model),4,CHUNK-1,8u*1024u*1024u};
#ifdef LIE_QUAL_ACTIVATION_PROMPT_TAIL
    geometry.position=n_prompt-1;
#elif defined(LIE_QUAL_ACTIVATION_DECODE_TAIL)
    geometry.position=n_prompt+n_prefix-1;
#endif
    if (n_prompt < CHUNK || !trace_output.artifacts ||
        !lie_qual_activation_init(&trace_sink,&geometry,write_activation,&trace_output) ||
        !lie_qual_reference_trace_init(&trace_reader,&trace_sink)) {
        status="ACTIVATION_CAPTURE_UNAVAILABLE";goto done;
    }
    activation_trace=&trace_reader;
#endif
    struct llama_context_params cp = llama_context_default_params();
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
    if (llama_model_n_embd(model) != LIE_QUAL_HEAD_WIDTH) {
        status = "HEAD_TRACE_GEOMETRY_INVALID"; goto done;
    }
    cp.cb_eval = lie_qual_reference_head_callback;
    cp.cb_eval_user_data = &head;
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
    layer0_output.dir=dir;layer0_output.artifacts=json_object_new_object();
    if(n_prompt<CHUNK||llama_model_n_embd(model)!=2560||!layer0_output.artifacts||
        !lie_qual_layer0_init(&layer0_sink,write_layer0,&layer0_output)||
        !lie_qual_layer0_begin(&layer0_sink)) {
        status="LAYER0_TRACE_UNAVAILABLE";goto done;
    }
    layer0_reader=&layer0;cp.cb_eval=lie_qual_layer0_reference_callback;cp.cb_eval_user_data=&layer0;
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
    cp.cb_eval=lie_qual_reference_hc_callback;cp.cb_eval_user_data=&hc_precision;
#endif
#endif
    cp.n_ctx = CONTEXT; cp.n_batch = CHUNK; cp.n_ubatch = CHUNK; cp.n_seq_max = 1;
    cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.n_outputs_max = 1; cp.n_outputs_max_per_seq = 1;
    cp.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE; cp.rope_freq_scale = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = true; cp.op_offload = true; cp.no_perf = true;
#ifdef LIE_QUAL_ACTIVATION_TRACE
    cp.cb_eval=lie_qual_reference_trace_callback;cp.cb_eval_user_data=&trace_reader;
#endif
    ctx = llama_init_from_model(model, cp);
    if (!ctx || !no_cpu_graphs()) { status = "GPU_CONTEXT_FAILED"; goto done; }
    batch = llama_batch_init(CHUNK, 0, 1); batch_created = true;
    if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
        status = "BATCH_ALLOCATION_FAILED"; goto done;
    }
    for (size_t at = 0; at < n_prompt;) {
        size_t n = n_prompt - at < CHUNK ? n_prompt - at : CHUNK;
        if (!decode(ctx, &batch, prompt + at, n, at)) { status = "GPU_FORWARD_FAILED"; goto done; }
#ifdef LIE_QUAL_LAYER0_TRACE
        if(at==0&&!lie_qual_layer0_finish(&layer0_sink)) {
            status="LAYER0_TRACE_INCOMPLETE";goto done;
        }
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
        if(at==0&&(hc_precision.failed||hc_precision.rows!=2||hc_precision.armed)) {
            status="HC_PRECISION_TRACE_INCOMPLETE";goto done;
        }
#endif
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
        if (at+n-1 == trace_sink.geometry.position && !lie_qual_activation_finish(&trace_sink)) {
            status="ACTIVATION_CAPTURE_INCOMPLETE";goto done;
        }
#endif
        at += n;
    }
    /* Match the existing LIE diagnostic: accepted history is teacher-forced
     * through singleton target forwards, not prefetched as a new bulk prompt. */
    for (size_t i = 0; i < n_prefix; ++i) {
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
        head.active = i + 1 == n_prefix;
#endif
        if (!decode(ctx, &batch, prefix + i, 1, n_prompt + i)) {
            status = "GPU_FORWARD_FAILED"; goto done;
        }
    }
#ifdef LIE_QUAL_ACTIVATION_DECODE_TAIL
    /* With an empty prefix the last prefill batch already sealed the trace. */
    if ((n_prefix && !lie_qual_activation_finish(&trace_sink)) || !trace_sink.sealed || trace_sink.failed) {
        status="ACTIVATION_CAPTURE_INCOMPLETE"; goto done;
    }
#endif
#ifdef LIE_QUAL_GDN_BOUNDARY
    if (!write_bounded_values(dir, "gdn46-state.f32", trace_reader.boundary.state,
                              GDN46_STATE_VALUES, GDN46_STATE_VALUES, state_hash) ||
        !write_values(dir, "gdn46-conv.f32", trace_reader.boundary.conv, GDN46_CONV_VALUES, conv_hash)) {
        status = "GDN_BOUNDARY_INCOMPLETE"; goto done;
    }
#endif
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
    head.active = false;
    if (head.failed || head.rows != 2 ||
        !(residual_summary=head_summary(head.residual,LIE_QUAL_HEAD_WIDTH*LIE_QUAL_HEAD_STREAMS)) ||
        !(mixed_summary=head_summary(head.mixed,LIE_QUAL_HEAD_WIDTH))) {
        status = "HEAD_TRACE_INCOMPLETE"; goto done;
    }
#endif
    float *row = llama_get_logits_ith(ctx, -1);
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
    if (!row || !no_cpu_graphs() || !digest(row,VOCAB*sizeof(*row),row_hash)) {
        status = "LOGIT_SUMMARY_FAILED"; goto done;
    }
    for (size_t i=0; i<VOCAB; ++i) {
        if (!isfinite(row[i])) { status="LOGIT_SUMMARY_FAILED"; goto done; }
        apostrophe_rank += row[i]>row[6];
        combined_rank += row[i]>row[15313];
    }
    apostrophe_margin=(double)row[6]-row[15313];
#else
    if (!row || !no_cpu_graphs() || !write_row(dir, row, row_hash)) {
        status = "LOGIT_EXPORT_FAILED"; goto done;
    }
#endif
#ifdef LIE_QUAL_REFERENCE_HEAD_ROWS
    char artifact_hash[65];
    if (!lie_qual_reference_head_independent(&head, row, VOCAB)) {
        status = "HEAD_TRACE_OVERLAPS_LOGITS"; goto done;
    }
    if (!write_values(dir, "final-head-input.f32", head.residual,
                      LIE_QUAL_HEAD_STREAMS * LIE_QUAL_HEAD_WIDTH, artifact_hash) ||
        !write_values(dir, "final-head-mixed.f32", head.mixed, LIE_QUAL_HEAD_WIDTH, artifact_hash) ||
        !write_row(dir, row, row_hash)) {
        status = "HEAD_TRACE_EXPORT_FAILED"; goto done;
    }
#endif
    if (lstat(argv[1], &after) || before.st_dev != after.st_dev || before.st_ino != after.st_ino ||
        before.st_size != after.st_size || before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
        before.st_mtim.tv_nsec != after.st_mtim.tv_nsec || before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
        before.st_ctim.tv_nsec != after.st_ctim.tv_nsec) {
        status = "MODEL_METADATA_CHANGED"; goto done;
    }
    status = "COMPLETED"; code = 0;
done:
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
    lie_qual_hc_blas_cancel();
#endif
    if (batch_created) llama_batch_free(batch);
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
    struct lie_reference_cpu_guard_counts counts = lie_reference_cpu_guard_counts();
    if (counts.direct_graphs_refused || counts.planned_graphs_refused) {
        status = "CPU_GRAPH_REFUSED"; code = 1;
    }
    if (backend_started) llama_backend_free();
#ifdef LIE_QUAL_ACTIVATION_TRACE
    activation_trace=NULL;trace_failure=trace_reader.failure;
    lie_qual_reference_trace_destroy(&trace_reader);
#endif
    json_object *report = json_object_new_object();
    json_object_object_add(report, "status", json_object_new_string(status));
#ifdef LIE_QUAL_GDN_BOUNDARY
    json_object_object_add(report, "gdn46_state_sha256", json_object_new_string(state_hash));
    json_object_object_add(report, "gdn46_conv_sha256", json_object_new_string(conv_hash));
#endif
    json_object_object_add(report, "actual_exit_code", json_object_new_int(code));
    json_object_object_add(report, "prompt_count", json_object_new_uint64(n_prompt));
    json_object_object_add(report, "forced_prefix_count", json_object_new_uint64(n_prefix));
    json_object_object_add(report, "CPU_backends_guarded", json_object_new_uint64(counts.backends_created));
    json_object_object_add(report, "CPU_graphs_refused", json_object_new_uint64(counts.direct_graphs_refused + counts.planned_graphs_refused));
    json_object_object_add(report, "logits_sha256", json_object_new_string(row_hash));
#ifdef LIE_QUAL_REFERENCE_HEAD_TRACE
    json_object_object_add(report, "head_trace_rows", json_object_new_int(head.rows));
    if (code == 0 && !check_only) {
        json_object_object_add(report, "head_trace_position", json_object_new_uint64(n_prompt+n_prefix-1));
        json_object_object_add(report, "head_residual", residual_summary);
        json_object_object_add(report, "head_mixed", mixed_summary);
        json_object_object_add(report, "apostrophe_margin", json_object_new_double(apostrophe_margin));
        json_object_object_add(report, "apostrophe_rank", json_object_new_uint64(apostrophe_rank));
        json_object_object_add(report, "combined_rank", json_object_new_uint64(combined_rank));
    } else {
        json_object_put(residual_summary);
        json_object_put(mixed_summary);
    }
#endif
    json_object_object_add(report, "sampler_or_MTP_predictor_used", json_object_new_boolean(false));
#ifdef LIE_QUAL_LAYER0_TRACE
    layer0_reader=NULL;
#ifdef LIE_QUAL_REFERENCE_HC_PRECISION
    json_object *hc=json_object_new_object(),*api=json_object_new_object();
    json_object_object_add(hc,"complete",json_object_new_boolean(!hc_precision.failed&&hc_precision.rows==2&&!hc_precision.armed));
    json_object_object_add(hc,"rows",json_object_new_uint64(hc_precision.rows));
    json_object_object_add(hc,"graph_precision",json_object_new_int(hc_precision.requested_precision));
    json_object_object_add(hc,"graph_weight_storage",json_object_new_int(hc_precision.weight_storage));
    json_object_object_add(hc,"graph_input_storage",json_object_new_int(hc_precision.input_storage));
    json_object_object_add(hc,"graph_output_storage",json_object_new_int(hc_precision.output_storage));
#define HC_FIELD(name) json_object_object_add(api,#name,json_object_new_int(hc_precision.blas.name))
    HC_FIELD(source);HC_FIELD(status);HC_FIELD(trans_a);HC_FIELD(trans_b);
    HC_FIELD(m);HC_FIELD(n);HC_FIELD(k);HC_FIELD(a_type);HC_FIELD(b_type);HC_FIELD(c_type);
    HC_FIELD(lda);HC_FIELD(ldb);HC_FIELD(ldc);HC_FIELD(compute_type);HC_FIELD(algorithm);
#undef HC_FIELD
    json_object_object_add(hc,"actual_BLAS_call",api);json_object_object_add(report,"hc_precision",hc);
#endif
    json_object *trace=json_object_new_object();
    json_object_object_add(trace,"rows",json_object_new_uint64(layer0_sink.rows));
    json_object_object_add(trace,"physical_position",json_object_new_uint64(2047));
    json_object_object_add(trace,"complete",json_object_new_boolean(layer0_sink.sealed&&!layer0_sink.failed&&layer0_sink.rows==4));
    json_object_object_add(trace,"failure",json_object_new_uint64(layer0.reason));
    json_object_object_add(trace,"artifacts",layer0_output.artifacts?layer0_output.artifacts:json_object_new_object());
    json_object_object_add(report,"layer0_trace",trace);
    if(!lie_qual_layer0_destroy(&layer0_sink))code=1;
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
    json_object *trace=json_object_new_object();
    json_object_object_add(trace,"rows",json_object_new_uint64(trace_sink.rows));
    json_object_object_add(trace,"position",json_object_new_uint64(trace_sink.geometry.position));
    json_object_object_add(trace,"width",json_object_new_uint64(trace_sink.geometry.width));
    json_object_object_add(trace,"ffn_branches",json_object_new_uint64(trace_sink.geometry.ffn_branches));
    json_object_object_add(trace,"complete",json_object_new_boolean(trace_sink.sealed&&!trace_sink.failed&&trace_sink.rows==96));
    json_object *failure=json_object_new_object(),*shape=json_object_new_array(),*strides=json_object_new_array();
    json_object_object_add(failure,"reason",json_object_new_uint64(trace_failure.reason));
    json_object_object_add(failure,"endpoint",json_object_new_uint64(trace_failure.endpoint));
    json_object_object_add(failure,"dtype",json_object_new_uint64(trace_failure.dtype));
    json_object_object_add(failure,"canonical_name",json_object_new_boolean(trace_failure.canonical_name));
    for (unsigned i=0;i<4;++i) {
        json_object_array_add(shape,json_object_new_int64(trace_failure.shape[i]));
        json_object_array_add(strides,json_object_new_uint64(trace_failure.strides[i]));
    }
    json_object_object_add(failure,"shape",shape);json_object_object_add(failure,"strides",strides);
    json_object_object_add(trace,"failure",failure);
    json_object_object_add(trace,"artifacts",trace_output.artifacts?trace_output.artifacts:json_object_new_object());
    json_object_object_add(report,"activation_trace",trace);
#endif
    const char *text = json_object_to_json_string_ext(report, JSON_C_TO_STRING_PLAIN);
    if (dir >= 0) {
        int fd = openat(dir, "result.json", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0 || dprintf(fd, "%s\n", text) < 0 || fsync(fd)) code = 1;
        if (fd >= 0 && close(fd)) code = 1;
        close(dir);
    }
    puts(text); json_object_put(report);
    json_object_put(input); free(prefix); free(prompt);
    return code;
}
