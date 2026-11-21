/* SPDX-License-Identifier: MIT */
#define LIE_QUAL_FINAL_HEAD 1
#define LIE_QUAL_GDN_BOUNDARY 1
#define main qualification_client_main
#include "../../tools/qualification/mtp-frontier-capture.c"
#undef main
#undef NDEBUG
#include <assert.h>

enum fault { VALID, WRONG_BLOCK, SWAPPED_AXES, BAD_OFFSET, DUPLICATE, BAD_HISTORY, READ_ERROR };
struct lie_sequence { unsigned count, reads; enum fault fault; };
enum { PROMPT = 5176, VOCAB = 248320, CHANNELS = 10240, STATE = 48 * 128 * 128 };

lie_status lie_state_plan(lie_sequence *seq, lie_state_layout *l, uint64_t *bytes, lie_error *e) {
    (void)e;
    *l = (lie_state_layout){.format=LIE_STATE_KVC_AUX, .abi_version=LIE_STATE_ABI,
        .representation_version=1, .domain=2, .model_id=5, .quant_bits=2,
        .context_tokens=262144, .prefill_chunk=2048, .token_count=PROMPT+seq->count};
    l->model_data[3] = 1;
    assert(lie_state_add(l, LIE_STATE_TOKENS, 0, LIE_STATE_I32, 1, (uint64_t[]){l->token_count}));
    assert(lie_state_add(l, LIE_STATE_LOGITS, 0, LIE_STATE_F32, 1, (uint64_t[]){VOCAB}));
    /* Deliberately unaligned F32 sections and a same-shape decoy. */
    assert(lie_state_add(l, LIE_STATE_HEADER, 0, LIE_STATE_U8, 1, (uint64_t[]){1}));
    assert(lie_state_add(l, LIE_STATE_CONV, 45, LIE_STATE_F32, 2, (uint64_t[]){3,CHANNELS}));
    assert(lie_state_add(l, LIE_STATE_CONV, 46, LIE_STATE_F32, 2, (uint64_t[]){3,CHANNELS}));
    assert(lie_state_add(l, LIE_STATE_RECURRENT, 46, LIE_STATE_F32, 3, (uint64_t[]){48,128,128}));
    assert(lie_state_add(l, LIE_STATE_AUXILIARY, 0, LIE_STATE_U8, 1, (uint64_t[]){1}));
    assert(lie_state_add(l, LIE_KVC_QWEN_MTP_HIDDEN, 0, LIE_STATE_F32, 2, (uint64_t[]){1,CHANNELS}));
    assert(lie_state_validate(l, bytes));
    if (seq->fault == WRONG_BLOCK) l->sections[5].layer = 45;
    if (seq->fault == SWAPPED_AXES) {
        l->sections[4].shape[0] = CHANNELS;
        l->sections[4].shape[1] = 3;
    }
    if (seq->fault == BAD_OFFSET) l->sections[5].offset = UINT64_MAX;
    if (seq->fault == DUPLICATE) l->sections[3].layer = 46;
    return LIE_OK;
}

lie_status lie_sequence_state_read(lie_sequence *seq, const lie_state_layout *l,
                                   void *data, size_t bytes, lie_error *e) {
    (void)e;
    seq->reads++;
    if (seq->fault == READ_ERROR) return LIE_BACKEND_FAILED;
    unsigned char *p = data;
    memset(p, 0, bytes);
    if (seq->fault == BAD_HISTORY) p[0] = 1;
    for (unsigned i = 0; i < l->section_count; ++i) {
        const lie_state_section *s = &l->sections[i];
        if (s->layer != 46) continue;
        for (size_t j = 0; j < s->bytes / sizeof(float); ++j) {
            /* Conv values encode absolute time, then channel. */
            float v = s->role == LIE_STATE_CONV ? (float)(seq->count * CHANNELS + j) :
                                                  (float)(seq->count + j);
            memcpy(p + s->offset + j * sizeof(v), &v, sizeof(v));
        }
    }
    return LIE_OK;
}

static void check_file(int dir, const char *name, unsigned count, size_t n, bool convolution) {
    int fd = openat(dir, name, O_RDONLY | O_NOFOLLOW);
    assert(fd >= 0);
    FILE *in = fdopen(fd, "rb");
    assert(in);
    for (size_t i = 0; i < n; ++i) {
        float v;
        assert(fread(&v, sizeof(v), 1, in) == 1);
        assert(v == (float)((convolution ? count * CHANNELS : count) + i));
    }
    assert(fgetc(in) == EOF && !ferror(in));
    assert(!fclose(in) && !unlinkat(dir, name, 0));
}

int main(void) {
    static const int32_t prompt[PROMPT], prefix[192];
    static const float logits[VOCAB];
    char path[] = "/tmp/lie-gdn-boundary-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_DIRECTORY | O_RDONLY);
    assert(dir >= 0);
    for (unsigned count = 191; count <= 192; ++count) {
        for (enum fault fault = VALID; fault <= READ_ERROR; ++fault) {
            lie_sequence seq = {.count=count, .fault=fault};
            lie_error e = {0};
            json_object *inv = json_object_new_object(), *report = json_object_new_object();
            bool ok = capture_head_input(&seq, prompt, PROMPT, prefix, count, logits, VOCAB,
                                         dir, inv, report, &e);
            assert(ok == (fault == VALID));
            assert(seq.reads == (fault == VALID || fault == BAD_HISTORY || fault == READ_ERROR));
            assert(json_object_object_length(inv) == (ok ? 3 : 0));
            if (ok) {
                check_file(dir, "gdn46-state.f32", count, STATE, false);
                check_file(dir, "gdn46-conv.f32", count, 3 * CHANNELS, true);
                assert(!unlinkat(dir, "final-head-input.f32", 0));
            }
            json_object_put(inv);
            json_object_put(report);
        }
    }
    assert(!close(dir) && !rmdir(path));
    return 0;
}
