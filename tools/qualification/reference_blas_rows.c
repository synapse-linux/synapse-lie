/* SPDX-License-Identifier: MIT */
#include "reference_blas_rows.h"
#include <stdlib.h>
#include <string.h>

enum { HC_WIDTH = 10240, HC_RANK = 320, MAX_CALLS = 96, CHUNK = 2048 };

bool lie_qual_blas_rows_begin(lie_qual_blas_rows *s, uint32_t start,
        uint32_t rows, uint32_t position, unsigned expected,
        const lie_qual_blas_rows_ops *ops) {
    return lie_qual_blas_rows_begin_range(s,start,rows,position,1,
        expected,0,expected,ops);
}

bool lie_qual_blas_rows_begin_range(lie_qual_blas_rows *s, uint32_t start,
        uint32_t rows, uint32_t position, uint32_t row_count, unsigned expected,
        unsigned first, unsigned count, const lie_qual_blas_rows_ops *ops) {
    if (!s || s->scratch || s->armed || s->busy || s->pending ||
        !rows || rows > CHUNK || start > UINT32_MAX-rows ||
        position < start || position-start >= rows ||
        !row_count || row_count > rows-(position-start) ||
        !expected || expected > MAX_CALLS || !ops || !ops->stream ||
        first >= expected || !count || count > expected-first ||
        !ops->capture_status || !ops->copy || !ops->drain || !ops->write)
        return false;
    unsigned char *scratch = malloc((size_t)row_count*HC_WIDTH*sizeof(float));
    if (!scratch) return false;
    *s = (lie_qual_blas_rows){.ops=*ops, .scratch=scratch,
        .batch_start=start, .batch_rows=rows, .position=position, .row_count=row_count,
        .expected=expected, .first_ordinal=first, .ordinal_count=count, .armed=true};
    return true;
}

bool lie_qual_blas_rows_retire(lie_qual_blas_rows *s) {
    if (!s || s->busy) return false;
    if (!s->pending) return true;
    s->busy = true;
    int32_t status = s->ops.drain(s->ops.context, s->pending_stream);
    s->busy = false;
    if (status) { s->failed=true; return false; }
    s->pending=false; s->pending_stream=NULL;
    return true;
}

static bool row_pointer(const float *base, uint32_t row, int32_t stride,
        size_t width, uint32_t rows, const void **out) {
    const uintptr_t address = (uintptr_t)base;
    if (!base || stride <= 0 || (size_t)stride != width ||
        !rows || rows > SIZE_MAX/sizeof(float)/width ||
        row > SIZE_MAX/sizeof(float)/(size_t)stride) return false;
    const size_t offset = (size_t)row*(size_t)stride*sizeof(float);
    const size_t bytes = (size_t)rows*width*sizeof(float);
    if (offset > UINTPTR_MAX-address || bytes > UINTPTR_MAX-address-offset)
        return false;
    *out=(const void *)(address+offset);
    return true;
}

static bool capture(lie_qual_blas_rows *s, unsigned ordinal, unsigned role,
        const void *source, size_t bytes, void *stream) {
    s->busy=true; s->pending=true; s->pending_stream=stream;
    int32_t status=s->ops.copy(s->ops.context,s->scratch,source,bytes,stream);
    s->busy=false;
    /* Even a failed asynchronous copy may have enqueued work. */
    bool drained=lie_qual_blas_rows_retire(s);
    if (status || !drained || s->failed) { s->failed=true; return false; }
    s->busy=true;
    bool written=s->ops.write(s->ops.context,ordinal,role,s->scratch,bytes);
    s->busy=false;
    if (!written || s->failed) { s->failed=true; return false; }
    ++s->records;
    return true;
}

int32_t lie_qual_blas_rows_sgemm(lie_qual_blas_rows *s,
        lie_qual_sgemm_forward forward, void *context,
        const lie_qual_sgemm_call *call) {
    if (!forward || !call) { if (s) s->failed=true; return 1; }
    if (!s || !s->armed) return forward(context,call);
    if (s->busy) { s->failed=true; return forward(context,call); }
    /* The final vocabulary head has one gathered row, not this prompt batch. */
    if (call->m != HC_RANK || call->k != HC_WIDTH || call->n != (int32_t)s->batch_rows)
        return forward(context,call);
    if (s->failed) return forward(context,call);

    const unsigned ordinal=s->hits++;
    const void *input=NULL, *output=NULL;
    void *stream=NULL;
    int32_t capturing=-1;
    bool ok=ordinal < s->expected && call->n == (int32_t)s->batch_rows &&
        call->trans_a == 112 && call->trans_b == 111 &&
        call->lda == HC_WIDTH && call->ldb == HC_WIDTH && call->ldc == HC_RANK &&
        call->a && call->alpha && call->beta &&
        row_pointer(call->b,s->position-s->batch_start,call->ldb,HC_WIDTH,s->row_count,&input) &&
        row_pointer(call->c,s->position-s->batch_start,call->ldc,HC_RANK,s->row_count,&output);
    const bool selected=ordinal>=s->first_ordinal &&
        ordinal-s->first_ordinal<s->ordinal_count;
    if (ok && selected) {
        s->busy=true;
        ok=s->ops.stream(s->ops.context,call->handle,&stream)==0 &&
            s->ops.capture_status(s->ops.context,stream,&capturing)==0 && capturing==0;
        s->busy=false;
        ok=ok && !s->failed;
    }
    if (ok && selected)
        ok=capture(s,ordinal,0,input,(size_t)s->row_count*HC_WIDTH*sizeof(float),stream);
    if (!ok) s->failed=true;
    s->busy=true;
    const int32_t actual=forward(context,call);
    s->busy=false; s->original_status=actual;
    if (actual) s->failed=true;
    if (ok && selected && !s->failed)
        (void)capture(s,ordinal,1,output,(size_t)s->row_count*HC_RANK*sizeof(float),stream);
    return actual;
}

bool lie_qual_blas_rows_finish(lie_qual_blas_rows *s) {
    if (!s || !s->armed || s->busy) return false;
    s->armed=false;
    bool retired=lie_qual_blas_rows_retire(s);
    s->complete=retired && !s->failed && s->hits==s->expected &&
        s->records==2*s->ordinal_count;
    if (!s->complete) s->failed=true;
    return s->complete;
}

bool lie_qual_blas_rows_destroy(lie_qual_blas_rows *s) {
    if (!s || s->armed || s->busy || s->pending) return false;
    free(s->scratch); memset(s,0,sizeof(*s)); return true;
}

bool lie_qual_blas_rows_hash(const void *data, size_t bytes, uint32_t rows,
        size_t width, char *text, size_t capacity,
        bool (*digest)(const void *, size_t, char [65])) {
    if (!data || !text || !digest || !rows || rows>CHUNK ||
        !width || width>HC_WIDTH*sizeof(float) || width%sizeof(float) ||
        bytes!=(size_t)rows*width || capacity<(size_t)rows*65) return false;
    for (uint32_t i=0;i<rows;++i) {
        char hash[65]={0};
        if (!digest((const char *)data+(size_t)i*width,width,hash) ||
            hash[64] || strspn(hash,"0123456789abcdef")!=64) return false;
        memcpy(text+(size_t)i*65,hash,64);
        text[(size_t)i*65+64]='\n';
    }
    return true;
}
