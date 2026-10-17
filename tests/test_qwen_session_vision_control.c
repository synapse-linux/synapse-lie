/* SPDX-License-Identifier: MIT */
#include "lie/qwen_session_control.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    lie_qwen_session_host *host;
    char events[8];
    size_t used;
    int fail_at;
} fixture;
static lie_status step(fixture *f,char event,lie_error *error) {
    assert(f->used<sizeof(f->events));
    f->events[f->used++]=event;
    if(f->fail_at==(int)f->used) {
        if(error)snprintf(error->message,sizeof(error->message),"leaf %c failed",event);
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
static lie_status reset_device(void *p,lie_error *e) {return step(p,'D',e);}
static lie_status reset_policy(void *p,lie_error *e) {return step(p,'P',e);}
static lie_status rewind_device(void *p,lie_error *e) {return step(p,'R',e);}
static lie_status attach(void *p,lie_error *e) {
    fixture *f=p;
    assert(!f->host->valid);
    return step(f,'A',e);
}
static const lie_qwen_session_control_operations ops={
    .reset_device=reset_device,.reset_policy=reset_policy,.rewind=rewind_device};
static void run_case(size_t history,bool initially_valid,const uint8_t *incoming,
    size_t incoming_bytes,const uint8_t *current,size_t current_bytes,
    int fail_at,const char *events,size_t remaining,bool valid,lie_status expected) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    const int32_t tokens[]={11,12};
    assert(lie_session_buffer_append(&host.tokens,tokens,history)==LIE_OK);
    host.valid=initially_valid;
    host.hidden_base=7;
    host.statistics.cycles=9;
    fixture f={.host=&host,.fail_at=fail_at};
    lie_error error={0};
    lie_status status=lie_qwen_session_configure_vision(&host,&ops,&f,
        incoming,incoming_bytes,current,current_bytes,attach,&f,&error);
    assert(status==expected);
    assert(f.used==strlen(events));
    assert(memcmp(f.events,events,f.used)==0);
    assert(host.tokens.count==remaining);
    assert(host.valid==valid);
    assert(host.statistics.cycles==9);
    if(remaining)assert(((int32_t*)host.tokens.data)[0]==11);
    if(fail_at)assert(error.message[0]);
    lie_qwen_session_host_release(&host);
}
int main(void) {
    const uint8_t a[]={1,2,3},b[]={1,2,4};
    run_case(2,true,a,3,a,3,0,"A",2,true,LIE_OK);
    run_case(2,true,b,3,a,3,0,"DPRA",0,true,LIE_OK);
    run_case(2,true,NULL,0,a,3,0,"DPRA",0,true,LIE_OK);
    run_case(0,true,b,3,a,3,0,"A",0,true,LIE_OK);
    run_case(2,false,a,3,a,3,0,"A",2,false,LIE_OK);
    run_case(2,true,a,3,a,3,1,"A",2,false,LIE_BACKEND_FAILED);
    run_case(2,true,b,3,a,3,1,"D",2,false,LIE_BACKEND_FAILED);
    run_case(2,true,b,3,a,3,4,"DPRA",0,false,LIE_BACKEND_FAILED);
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    fixture f={.host=&host};
    lie_error error={0};
    assert(lie_qwen_session_configure_vision(&host,&ops,&f,NULL,1,a,3,
        attach,&f,&error)==LIE_INVALID);
    assert(host.valid&&f.used==0);
    lie_qwen_session_host_release(&host);
    return 0;
}
