/* SPDX-License-Identifier: MIT */
#include "lie/qwen_session_control.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    unsigned depth[3], width[3];
    bool cancelled[3];
    unsigned head_calls, body_calls, appends, ready_calls;
    unsigned cancel_after_head, fail_head, fail_body, fail_append;
    char trace[64];size_t used;
} fixture;
static void record(fixture *f,char op,const size_t *rows,size_t n) {
    f->trace[f->used++]=op;
    for(size_t i=0;i<n;++i)f->trace[f->used++]=(char)('0'+rows[i]);
    f->trace[f->used++]=';';
    f->trace[f->used]=0;
}
static bool ready(void *context,size_t row,bool *out) {
    fixture *f=context;++f->ready_calls;
    *out=!f->cancelled[row]&&f->depth[row]<f->width[row];
    return true;
}
static bool heads(void *context,const size_t *rows,size_t n) {
    fixture *f=context;++f->head_calls;record(f,'H',rows,n);
    if(f->cancel_after_head)f->cancelled[1]=true;
    return !f->fail_head;
}
static bool append(void *context,size_t row,bool *needs_body) {
    fixture *f=context;++f->appends;
    if(f->fail_append)return false;
    ++f->depth[row];
    *needs_body=f->depth[row]<f->width[row];
    return true;
}
static bool bodies(void *context,const size_t *rows,size_t n) {
    fixture *f=context;++f->body_calls;record(f,'B',rows,n);
    return !f->fail_body;
}
int main(void) {
    const lie_qwen_mtp_round_operations ops={ready,heads,append,bodies};
    fixture f={.width={2,3,1},.cancel_after_head=1};
    assert(lie_qwen_mtp_run_rounds(3,&ops,&f));
    assert(strcmp(f.trace,"H012;B0;H0;")==0);
    assert(f.depth[0]==2&&f.depth[1]==0&&f.depth[2]==1);
    assert(f.head_calls==2&&f.body_calls==1&&f.appends==3);
    assert(f.ready_calls==15); /* three rows twice, then three rows three times. */
    f=(fixture){.width={2,3,1},.fail_head=1};
    assert(!lie_qwen_mtp_run_rounds(3,&ops,&f));
    assert(f.head_calls==1&&f.body_calls==0&&f.appends==0);
    f=(fixture){.width={2,3,1},.fail_body=1};
    assert(!lie_qwen_mtp_run_rounds(3,&ops,&f));
    assert(f.head_calls==1&&f.body_calls==1&&f.appends==3);
    f=(fixture){.width={2,3,1},.fail_append=1};
    assert(!lie_qwen_mtp_run_rounds(3,&ops,&f));
    assert(f.head_calls==1&&f.body_calls==0&&f.appends==1);
    assert(!lie_qwen_mtp_run_rounds(0,&ops,&f));
    assert(!lie_qwen_mtp_run_rounds(9,&ops,&f));
    puts("C17 Qwen MTP rounds preserve cancellation and failure boundaries");
}
