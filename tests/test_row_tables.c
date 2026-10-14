/* SPDX-License-Identifier: MIT */
/* HOST metadata/opaque loans only; no GPU/model inference. */
#include "lie/row_tables.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

enum { STREAMS=3, LAYERS=12, FIELDS=6, AUX=3 };
typedef struct {
    lie_row_tables_args args;
    lie_row_tables_segment segments[STREAMS];
    lie_row_pointer_loan loans[STREAMS][LAYERS*FIELDS];
    int64_t extra[STREAMS][AUX];
    int32_t ints[128];
    int64_t pointers[STREAMS*LAYERS*FIELDS+4], auxiliary[STREAMS*AUX+4];
    lie_row_tables_info info;
} fixture;
static lie_row_tables_span span(void *p,size_t bytes) { return (lie_row_tables_span){p,bytes}; }
static void init(fixture *f,unsigned aux) {
    memset(f,0,sizeof(*f));
    f->args=(lie_row_tables_args){1,sizeof(f->args),STREAMS,LAYERS,FIELDS,aux,16,span(f->segments,sizeof(f->segments))};
    const uint32_t first[]={0,8190,128000},rows[]={1,3,5};
    for(unsigned s=0;s<STREAMS;++s) {
        f->segments[s]=(lie_row_tables_segment){first[s],rows[s],span(f->loans[s],sizeof(f->loans[s])),
            aux?span(f->extra[s],aux*sizeof(int64_t)):(lie_row_tables_span){0}};
        for(unsigned j=0;j<LAYERS*FIELDS;++j)
            f->loans[s][j]=(lie_row_pointer_loan){UINT64_C(0x100000000)+(s*LAYERS*FIELDS+j)*UINT64_C(0x10000),4096};
        for(unsigned j=0;j<aux;++j)f->extra[s][j]=(int64_t)(s*100+j);
    }
    memset(f->ints,0xa5,sizeof(f->ints));memset(f->pointers,0x5a,sizeof(f->pointers));
    memset(f->auxiliary,0x3c,sizeof(f->auxiliary));memset(&f->info,0x96,sizeof(f->info));
}
static lie_status pack(fixture *f) {
    return lie_row_tables_pack(&f->args,span(f->ints,sizeof(f->ints)),span(f->pointers,sizeof(f->pointers)),
        f->args.auxiliary_fields?span(f->auxiliary,sizeof(f->auxiliary)):(lie_row_tables_span){0},&f->info,NULL);
}
static void invalid(fixture *f,lie_row_tables_span i,lie_row_tables_span p,lie_row_tables_span x,lie_row_tables_info *o) {
    fixture before;memcpy(&before,f,sizeof(before));
    lie_error e={0};assert(lie_row_tables_pack(&f->args,i,p,x,o,&e)==LIE_INVALID);
    assert(e.message[0]);assert(!memcmp(&before,f,sizeof(before)));
}
static void refused(fixture *f) {
    invalid(f,span(f->ints,sizeof(f->ints)),span(f->pointers,sizeof(f->pointers)),
            f->args.auxiliary_fields?span(f->auxiliary,sizeof(f->auxiliary)):(lie_row_tables_span){0},&f->info);
}
static void correct(unsigned auxiliary) {
    fixture f;init(&f,auxiliary);assert(pack(&f)==LIE_OK);
    lie_row_tables_info *z=&f.info;
    assert(z->rows==9 && z->streams==3 && z->layers==12 && z->pointer_fields==6 && z->auxiliary_fields==auxiliary);
    assert(z->max_rows==5 && z->max_end==128005 && z->pointer_alignment==16);
    assert(z->positions==0 && z->stream_ids==9 && z->first==18 && z->counts==21);
    assert(z->i32_bytes==96 && z->i64_bytes==1728 && z->auxiliary_bytes==auxiliary*24);
    unsigned row=0;
    for(unsigned s=0;s<STREAMS;++s) {
        for(unsigned r=0;r<f.segments[s].rows;++r,++row) {
            assert(f.ints[row]==(int32_t)(f.segments[s].first+r));assert(f.ints[9+row]==(int32_t)s);
        }
        assert(f.ints[18+s]==(int32_t)f.segments[s].first && f.ints[21+s]==(int32_t)f.segments[s].rows);
        for(unsigned l=0;l<LAYERS;++l)for(unsigned field=0;field<FIELDS;++field)
            assert(f.pointers[(l*FIELDS+field)*STREAMS+s]==(int64_t)f.loans[s][l*FIELDS+field].address);
        for(unsigned j=0;j<auxiliary;++j)assert(f.auxiliary[j*STREAMS+s]==f.extra[s][j]);
    }
    for(size_t b=z->i32_bytes;b<sizeof(f.ints);++b)assert(((unsigned char*)f.ints)[b]==0xa5);
    for(size_t b=z->i64_bytes;b<sizeof(f.pointers);++b)assert(((unsigned char*)f.pointers)[b]==0x5a);
    for(size_t b=z->auxiliary_bytes;b<sizeof(f.auxiliary);++b)assert(((unsigned char*)f.auxiliary)[b]==0x3c);
    /* Read current loans on every step, including moves and unused fields. */
    f.loans[1][4].address+=0x80000000;f.loans[2][2]=(lie_row_pointer_loan){0};
    f.segments[2].first=INT32_MAX-5;assert(pack(&f)==LIE_OK);
    assert(f.info.max_end==INT32_MAX && f.ints[8]==INT32_MAX-1);
    assert(f.pointers[4*STREAMS+1]==(int64_t)f.loans[1][4].address && f.pointers[2*STREAMS+2]==0);
}
int main(void) {
    correct(0);correct(3);fixture f;
#define REJECT(change) do { init(&f,3);change;refused(&f); } while(0)
    REJECT(f.args.abi_version=0);REJECT(f.args.struct_bytes--);
    REJECT(f.args.streams=0);REJECT(f.args.streams=65536);
    REJECT(f.args.layers=0);REJECT(f.args.pointer_fields=0);REJECT(f.args.auxiliary_fields=65536);
    REJECT(f.args.pointer_alignment=0);REJECT(f.args.pointer_alignment=3);REJECT(f.args.pointer_alignment=8192);
    REJECT(f.args.segments.bytes--);REJECT(f.args.segments.data=NULL);
    REJECT(f.segments[0].rows=0);REJECT(f.segments[0].first=INT32_MAX);REJECT(f.segments[0].rows=INT32_MAX);
    REJECT(f.segments[1].pointers.bytes--);REJECT(f.segments[1].pointers.data=(char*)f.loans[1]+1);
    REJECT(f.segments[1].auxiliary.bytes--);REJECT(f.segments[1].auxiliary.data=NULL);
    REJECT(f.loans[2][71].address=0);REJECT(f.loans[2][71].bytes=0);
    REJECT(f.loans[2][71].address++);REJECT(f.loans[2][71].address=UINT64_C(1)<<63);
    REJECT(f.loans[2][71].bytes=UINT64_MAX);
    init(&f,0);f.segments[2].auxiliary=span(f.extra[2],sizeof(f.extra[2]));refused(&f);
    init(&f,3);
    invalid(&f,span(f.ints,95),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.pointers,1727),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,71),&f.info);
    invalid(&f,span((char*)f.ints+1,sizeof(f.ints)),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span((void*)(UINTPTR_MAX-3),96),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.ints,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span(f.segments,96),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.loans[0],sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),&f.info);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.pointers,sizeof(f.pointers)),span(f.extra,72),&f.info);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),NULL);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),(lie_row_tables_info*)f.ints);
    invalid(&f,span(f.ints,sizeof(f.ints)),span(f.pointers,sizeof(f.pointers)),span(f.auxiliary,sizeof(f.auxiliary)),(lie_row_tables_info*)&f.args);
    /* Opaque cache loan overlaps each output prefix and the info. */
    const lie_row_tables_span outs[]={span(f.ints,96),span(f.pointers,1728),span(f.auxiliary,72),span(&f.info,sizeof(f.info))};
    for(unsigned k=0;k<4;++k) {
        init(&f,3);f.args.pointer_alignment=1;
        f.loans[2][71]=(lie_row_pointer_loan){(uintptr_t)outs[k].data,outs[k].bytes};refused(&f);
        fixture before;memcpy(&before,&f,sizeof(before));
        if(k==3)assert(lie_row_tables_layout(&f.args,&f.info,NULL)==LIE_INVALID);
        else assert(lie_row_tables_layout(&f.args,&f.info,NULL)==LIE_OK);
        if(k==3)assert(!memcmp(&before,&f,sizeof(f)));
    }
    puts("row tables HOST contracts: PASS (no CUDA/model inference)");return 0;
}
