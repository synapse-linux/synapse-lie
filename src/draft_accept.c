/* SPDX-License-Identifier: MIT */
/* TensorFold cuda.streams.accept semantics; pinned source and license are
 * recorded in third_party/README.md. HOST token/row metadata only. */
#include "lie/draft_accept.h"
#include <stdio.h>
#include <string.h>
typedef struct {int32_t parent,token;uint32_t row,present;} child;
typedef struct {uintptr_t first,last;} span;
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static uint32_t buckets(uint32_t rows) {
    uint32_t n=2;
    while(n<2*(rows-1))n*=2;
    return n;
}
lie_status lie_draft_accept_plan(uint32_t rows,size_t *out,lie_error *e) {
    if(!out || !rows || rows>LIE_DRAFT_ACCEPT_MAX_ROWS)return fail(e,"Invalid draft acceptance row capacity");
    *out=(size_t)buckets(rows)*sizeof(child);return LIE_OK;
}
static int region(const void *p,size_t n,size_t alignment,span *s) {
    uintptr_t first=(uintptr_t)p;
    if(n && (!p || first%alignment || n>UINTPTR_MAX-first))return 0;
    *s=(span){first,first+n};return 1;
}
static int overlap(span a,span b) {return a.first<a.last && b.first<b.last && a.first<b.last && b.first<a.last;}
static uint32_t hash(int32_t parent,int32_t token,uint32_t mask) {
    uint32_t v=(uint32_t)parent*UINT32_C(0x9e3779b9)^(uint32_t)token;
    v^=v>>16;v*=UINT32_C(0x85ebca6b);v^=v>>13;
    return v&mask;
}
lie_status lie_draft_accept(const lie_draft_accept_args *a,lie_draft_accept_result *out,lie_error *e) {
    size_t bytes;
    if(!a || !out || a->abi_version!=LIE_DRAFT_ACCEPT_ABI || a->struct_bytes!=sizeof(*a))return fail(e,"Invalid draft acceptance arguments");
    lie_status r=lie_draft_accept_plan(a->rows,&bytes,e);if(r!=LIE_OK)return r;
    uint32_t capacity=a->room?a->room:1;
    if(a->workspace_bytes<bytes || a->path_capacity<capacity || (uint64_t)a->path_capacity*4>SIZE_MAX || (uint64_t)a->eos_count*4>SIZE_MAX)
        return fail(e,"Draft acceptance storage is too small");
    span loans[8];
    if(!region(a->tokens,(size_t)a->rows*4,_Alignof(int32_t),loans) ||
       !region(a->parents,(size_t)a->rows*4,_Alignof(int32_t),loans+1) ||
       !region(a->sampled,(size_t)a->rows*4,_Alignof(int32_t),loans+2) ||
       !region(a->eos,(size_t)a->eos_count*4,_Alignof(int32_t),loans+3) ||
       !region(a,sizeof(*a),_Alignof(lie_draft_accept_args),loans+4) ||
       !region(a->workspace,bytes,_Alignof(child),loans+5) ||
       !region(a->path,(size_t)a->path_capacity*4,_Alignof(uint32_t),loans+6) ||
       !region(out,sizeof(*out),_Alignof(lie_draft_accept_result),loans+7))return fail(e,"Invalid draft acceptance storage loan");
    for(unsigned i=5;i<8;++i)for(unsigned j=0;j<i;++j)if(overlap(loans[i],loans[j]))return fail(e,"Draft acceptance storage aliases an operand");
    child *table=a->workspace;uint32_t mask=buckets(a->rows)-1;
    memset(table,0,bytes);
    for(uint32_t row=1;row<a->rows;++row) {
        uint32_t at=hash(a->parents[row],a->tokens[row],mask);
        while(table[at].present && (table[at].parent!=a->parents[row] || table[at].token!=a->tokens[row]))at=(at+1)&mask;
        if(!table[at].present)table[at]=(child){a->parents[row],a->tokens[row],row,1};
    }
    uint32_t kept=1;a->path[0]=0;int32_t terminal=a->sampled[0];
    while(kept<a->room) {
        uint32_t stop=0;
        for(uint32_t i=0;i<a->eos_count;++i)stop|=terminal==a->eos[i];
        if(stop)break;
        int32_t parent=(int32_t)a->path[kept-1];uint32_t at=hash(parent,terminal,mask);
        while(table[at].present && (table[at].parent!=parent || table[at].token!=terminal))at=(at+1)&mask;
        if(!table[at].present)break;
        a->path[kept++]=table[at].row;terminal=a->sampled[table[at].row];
    }
    *out=(lie_draft_accept_result){kept,terminal};return LIE_OK;
}
