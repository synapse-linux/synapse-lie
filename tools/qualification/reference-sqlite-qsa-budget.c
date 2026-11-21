/* SPDX-License-Identifier: MIT */
/* Process-local diagnostic for SQLite turn 8. The validated scatter buffer
 * is a temporary attention mask. The KV cache and indexer scores are read-only. */
#define _POSIX_C_SOURCE 200809L
#include "reference_row_transfer.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { N = 5368, RATIO = 4, BUDGET = 2048, REF_KEYS = 2051, MAX_COLS = 8192 };
struct block { float score; unsigned index; };
static struct {
    float score[MAX_COLS];
    unsigned char full[N], before[MAX_COLS], after[MAX_COLS];
    unsigned char raw[MAX_COLS*sizeof(float)], readback[MAX_COLS*sizeof(float)];
    unsigned cols, extra[REF_KEYS-BUDGET];
    bool have_scores, applied, failed, remove_extra;
    bool use_captured_mask;
    unsigned char block_mask[((N/RATIO+31)/32)*4];
} probe;

int __real_main(int, char **);

static bool chosen_block(unsigned block) {
    return (probe.block_mask[block/8] & (1u << (block%8))) != 0;
}

/* The saved little-endian mask addresses one bit per block of four cells. */
static bool load_block_mask(const char *path) {
    int fd = open(path, O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
              st.st_size == (off_t)sizeof(probe.block_mask);
    FILE *f = fdopen(fd, "rb");
    if (!f) { close(fd); return false; }
    ok = ok && fread(probe.block_mask, 1, sizeof(probe.block_mask), f) == sizeof(probe.block_mask)
            && fgetc(f) == EOF && !ferror(f);
    if (fclose(f) || !ok) return false;
    unsigned count = 0;
    for (unsigned b = 0; b < sizeof(probe.block_mask)*8u; ++b) {
        if (!chosen_block(b)) continue;
        if (b >= N/RATIO) return false;
        ++count;
    }
    return count == BUDGET/RATIO;
}

static int order(const void *a, const void *b) {
    const struct block *x=a, *y=b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

static bool select_blocks(void) {
    struct block blocks[N/RATIO];
    for (unsigned b=0; b<N/RATIO; ++b) {
        const float v=probe.score[b*RATIO];
        if (!isfinite(v) || v<0) return false;
        for (unsigned j=1; j<RATIO; ++j) if (probe.score[b*RATIO+j]!=v) return false;
        blocks[b]=(struct block){v,b};
    }
    for (unsigned i=N; i<probe.cols; ++i) if (probe.score[i]!=-INFINITY) return false;
    qsort(blocks,N/RATIO,sizeof(*blocks),order);
    for (unsigned b=0; b<BUDGET/RATIO; ++b) memset(probe.full+blocks[b].index*RATIO,1,RATIO);
    return true;
}

static bool device_compute(const struct ggml_tensor *t) {
    const struct ggml_tensor *storage=t->view_src ? t->view_src : t;
    return t->data && storage->buffer && !ggml_backend_buffer_is_host(storage->buffer) &&
           ggml_backend_buffer_get_usage(storage->buffer)==GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
           !((t->flags|storage->flags)&(GGML_TENSOR_FLAG_INPUT|GGML_TENSOR_FLAG_PARAM));
}

static bool scores(struct ggml_tensor *t) {
    if (probe.have_scores || t->op!=GGML_OP_ADD || t->type!=GGML_TYPE_F32 || t->ne[0]<N ||
        t->ne[0]>MAX_COLS || t->ne[1]!=1 || t->ne[2]!=1 || t->ne[3]!=1 ||
        t->nb[0]!=sizeof(float) || !device_compute(t)) return false;
    probe.cols=(unsigned)t->ne[0];
    ggml_backend_tensor_get(t,probe.score,0,probe.cols*sizeof(float));
    probe.have_scores=select_blocks();
    return probe.have_scores;
}

/* SET_ROWS result aliases the destination scratch of the scatter. Its source
 * indices are an I32 view of indexer_top_k and the scattered values are zero. */
static bool scatter(const struct ggml_tensor *t) {
    return t->op==GGML_OP_SET_ROWS && t->ne[0]==1 && t->src[0] && t->src[1] &&
           t->src[0]->op==GGML_OP_FILL && t->src[0]->ne[0]==1 && t->src[0]->ne[1]==REF_KEYS &&
           t->src[1]->type==GGML_TYPE_I32 && t->src[1]->ne[0]==REF_KEYS;
}

static bool apply_mask(struct ggml_tensor *t) {
    if (probe.applied || !probe.have_scores || !t->view_src || !device_compute(t) ||
        t->ne[1]!=probe.cols || t->ne[2]!=1 || t->ne[3]!=1 || t->view_offs ||
        !t->src[2] || t->data!=t->src[2]->data ||
        (t->type!=GGML_TYPE_F16 && t->type!=GGML_TYPE_F32)) return false;
    const size_t word=t->type==GGML_TYPE_F16 ? 2u : 4u;
    if (t->nb[0]!=word || t->nb[1]!=word) return false;
    const uint32_t minus_inf=word==2 ? 0xfc00u : 0xff800000u;
    const size_t bytes=probe.cols*word;
    ggml_backend_tensor_get(t,probe.raw,0,bytes);
    unsigned extra=0, selected=0;
    for (unsigned i=0; i<probe.cols; ++i) {
        uint32_t bits=0;
        memcpy(&bits,probe.raw+i*word,word);
        if (bits && bits!=minus_inf) return false;
        bool visible=bits==0, wanted=i<N && probe.full[i];
        if ((visible && i>=N) || (wanted && !visible)) return false;
        probe.before[i]=visible;
        probe.after[i]=probe.use_captured_mask ? (i<N && chosen_block(i/RATIO)) :
                       probe.remove_extra ? wanted : visible;
        selected+=visible;
        if (visible && !wanted) {
            if (extra==REF_KEYS-BUDGET) return false;
            probe.extra[extra++]=i;
        }
    }
    if (selected!=REF_KEYS || extra!=REF_KEYS-BUDGET) return false;
    if (probe.use_captured_mask) {
        for (unsigned i = 0; i < probe.cols; ++i) {
            uint32_t bits = probe.after[i] ? 0 : minus_inf;
            memcpy(probe.raw+i*word,&bits,word);
        }
        ggml_backend_tensor_set(t,probe.raw,0,bytes);
    } else {
        for (unsigned j=0; j<extra; ++j) {
            size_t offset=probe.extra[j]*word;
            if (probe.remove_extra) memcpy(probe.raw+offset,&minus_inf,word);
            ggml_backend_tensor_set(t,probe.raw+offset,offset,word);
        }
    }
    ggml_backend_tensor_get(t,probe.readback,0,bytes);
    probe.applied=!memcmp(probe.readback,probe.raw,bytes);
    return probe.applied;
}

bool __wrap_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *opaque) {
    lie_qual_reference_trace *trace=opaque;
    if (probe.failed) return false;
    if (trace && trace->active && trace->batch_rows==1 && trace->sink && trace->sink->geometry.position==N-1) {
        bool score=!strcmp(t->name,"indexer_score_tokens-47");
        if (score || (probe.have_scores && scatter(t))) {
            if (ask) return true;
            if (score ? scores(t) : apply_mask(t)) return true;
            trace->failed=probe.failed=true;
            fprintf(stderr,"QSA budget rejected node %s op %d dtype %d dims %lld %lld\n",
                    t->name,(int)t->op,(int)t->type,(long long)t->ne[0],(long long)t->ne[1]);
            return false;
        }
    }
    return lie_qual_row_transfer_observe(t,ask,opaque);
}

static bool save(int dir, const char *name, const void *data, size_t bytes) {
    int fd=openat(dir,name,O_WRONLY|O_CLOEXEC|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
    if (fd<0) return false;
    FILE *f=fdopen(fd,"wb");
    if (!f) {close(fd); return false;}
    bool ok=fwrite(data,1,bytes,f)==bytes;
    return fclose(f)==0 && ok;
}

int __wrap_main(int argc, char **argv) {
    if (argc==4 && !strcmp(argv[1],"--check-input")) return __real_main(argc,argv);
    if (argc==9 && !strcmp(argv[7],"captured-blocks")) {
        if (!load_block_mask(argv[8])) return 2;
        probe.use_captured_mask=true;
    } else if (argc==8 && (!strcmp(argv[7],"self") || !strcmp(argv[7],"whole-blocks"))) {
        probe.remove_extra=!strcmp(argv[7],"whole-blocks");
    } else return 2;
    if (!lie_qual_row_transfer_load("residual-46",argv[5],argv[6])) return 2;
    char *base[]={argv[0],argv[1],argv[2],argv[3],argv[4],NULL};
    int status=lie_qual_row_transfer_result(__real_main(5,base));
    fprintf(stderr,"QSA budget scores=%d applied=%d failed=%d visible=%d\n",
            probe.have_scores,probe.applied,probe.failed,(probe.remove_extra || probe.use_captured_mask) ? BUDGET : REF_KEYS);
    if (status || !probe.applied || probe.failed) return status ? status : 1;
    int dir=open(argv[4],O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    if (dir<0) return 1;
    bool ok=save(dir,"qsa-scores.f32",probe.score,probe.cols*sizeof(float)) &&
            save(dir,"qsa-before.u8",probe.before,probe.cols) && save(dir,"qsa-after.u8",probe.after,probe.cols);
    return close(dir)==0 && ok ? 0 : 1;
}
