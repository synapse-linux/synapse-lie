/* SPDX-License-Identifier: MIT */
/* HOST transport fixture only. No BLAS arithmetic or GPU/model invocation. */
#include "reference_blas_rows.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    lie_qual_blas_rows observer;
    lie_qual_sgemm_call call;
    unsigned forwards, copies, drains, writes, sequence;
    int32_t forward_status, stream_status, capture_api_status, capturing,
        copy_status, drain_status;
    bool write_ok, reenter;
    const void *last_input, *last_output;
    unsigned char input[10240*4], output[320*4];
} fixture;
static int32_t stream(void *ctx,void *handle,void **out) {
    fixture *f=ctx; assert(handle==f); *out=f; return f->stream_status;
}
static int32_t capture_status(void *ctx,void *s,int32_t *out) {
    fixture *f=ctx; assert(s==f); *out=f->capturing; return f->capture_api_status;
}
static int32_t copy(void *ctx,void *dst,const void *src,size_t bytes,void *s) {
    fixture *f=ctx; assert(s==f); ++f->copies;
    if (bytes==sizeof f->input) {
        assert(f->sequence%3==0); f->last_input=src; memcpy(dst,f->input,bytes);
    } else {
        assert(bytes==sizeof f->output && f->sequence%3==2);
        f->last_output=src; memcpy(dst,f->output,bytes);
    }
    ++f->sequence;
    return f->copy_status;
}
static int32_t drain(void *ctx,void *s) {
    fixture *f=ctx; assert(s==f); ++f->drains; return f->drain_status;
}
static bool write_row(void *ctx,unsigned ordinal,unsigned role,const void *src,size_t bytes) {
    fixture *f=ctx;
    assert(ordinal<96 && role<2);
    assert(bytes==(role?sizeof f->output:sizeof f->input));
    assert(!memcmp(src,role?f->output:f->input,bytes));
    ++f->writes;
    return f->write_ok;
}
static int32_t forward(void *ctx,const lie_qual_sgemm_call *call) {
    fixture *f=ctx; ++f->forwards;
    assert(call==&f->call);
    if (!f->observer.failed && f->observer.armed &&
        call->n==(int32_t)f->observer.batch_rows && call->m==320 && call->k==10240) {
        assert(f->sequence%3==1); ++f->sequence;
    }
    if (f->reenter) {
        f->reenter=false;
        assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,call)==f->forward_status);
    }
    return f->forward_status;
}
static void init(fixture *f,uint32_t start,uint32_t rows,uint32_t pos,unsigned expected) {
    memset(f,0,sizeof(*f)); f->write_ok=true;
    memset(f->input,0x51,sizeof f->input); memset(f->output,0xa7,sizeof f->output);
    /* Fake device addresses are only range-checked; copy does not dereference. */
    f->call=(lie_qual_sgemm_call){.handle=f,.trans_a=112,.trans_b=111,
        .m=320,.n=(int32_t)rows,.k=10240,.lda=10240,.ldb=10240,.ldc=320,
        .alpha=(void *)0x1000,.a=(void *)0x2000,.beta=(void *)0x3000,
        .b=(void *)0x1000000,.c=(void *)0x2000000};
    lie_qual_blas_rows_ops ops={stream,capture_status,copy,drain,write_row,f};
    assert(lie_qual_blas_rows_begin(&f->observer,start,rows,pos,expected,&ops));
}
static void end(fixture *f,bool pass) {
    assert(lie_qual_blas_rows_finish(&f->observer)==pass);
    assert(lie_qual_blas_rows_destroy(&f->observer));
}
int main(void) {
    fixture *f=calloc(1,sizeof(*f)); assert(f);
    init(f,30720,464,31183,95);
    for (unsigned i=0;i<95;++i) {
        assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==0);
        assert(f->last_input==(void *)(uintptr_t)(0x1000000u+463u*10240u*4u));
        assert(f->last_output==(void *)(uintptr_t)(0x2000000u+463u*320u*4u));
    }
    f->call.n=1; assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==0);
    assert(f->forwards==96 && f->copies==190 && f->drains==190 && f->writes==190);
    end(f,true);
    for (unsigned rows=1;rows<=2048;rows*=2) {
        init(f,0,rows,rows-1,1);
        assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==0);
        end(f,true);
    }
    /* Invalid layout, overflow, copy/stream/write failures still forward once. */
    for (unsigned fault=0;fault<11;++fault) {
        init(f,30720,464,31183,1);
        switch (fault) {
        case 0:f->call.trans_b=112;break;
        case 1:f->call.ldb=10239;break;
        case 2:f->call.c=(void *)(UINTPTR_MAX-4);break;
        case 3:f->stream_status=9;break;
        case 4:f->capture_api_status=9;break;
        case 5:f->capturing=1;break;
        case 6:f->capturing=2;break;
        case 7:f->copy_status=9;break;
        case 8:f->write_ok=false;break;
        case 9:f->forward_status=-7;break;
        case 10:f->reenter=true;break;
        }
        assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==f->forward_status);
        assert(f->forwards==(fault==10?2u:1u));
        end(f,false);
    }
    init(f,0,2048,2047,1); f->drain_status=9;
    assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==0);
    assert(f->observer.pending && !lie_qual_blas_rows_finish(&f->observer));
    assert(!lie_qual_blas_rows_destroy(&f->observer));
    f->drain_status=0; assert(lie_qual_blas_rows_retire(&f->observer));
    assert(lie_qual_blas_rows_destroy(&f->observer));
    init(f,0,2048,2047,1);
    for (unsigned i=0;i<2;++i) assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==0);
    assert(f->forwards==2 && f->copies==2); end(f,false);
    init(f,0,2048,2047,1); end(f,false); /* missing API/unsupported dispatch */
    memset(f,0,sizeof(*f)); f->forward_status=-11;
    assert(lie_qual_blas_rows_sgemm(&f->observer,forward,f,&f->call)==-11 && f->forwards==1);
    lie_qual_blas_rows_ops ops={stream,capture_status,copy,drain,write_row,f};
    assert(!lie_qual_blas_rows_begin(&f->observer,0,0,0,1,&ops));
    assert(!lie_qual_blas_rows_begin(&f->observer,0,2049,0,1,&ops));
    assert(!lie_qual_blas_rows_begin(&f->observer,UINT32_MAX,1,UINT32_MAX,1,&ops));
    assert(!lie_qual_blas_rows_begin(&f->observer,30720,464,31184,1,&ops));
    assert(!lie_qual_blas_rows_begin(&f->observer,30720,464,30719,1,&ops));
    assert(!lie_qual_blas_rows_begin(&f->observer,0,1,0,97,&ops));
    assert(!lie_qual_blas_rows_begin(&f->observer,0,1,0,0,&ops));
    free(f);
    puts("reference BLAS row transport contracts passed; no model or GPU execution");
    return 0;
}
