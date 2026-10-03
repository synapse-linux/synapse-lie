/* SPDX-License-Identifier: MIT */
/* Confirmed-window fixtures only. No model forward, GPU or performance claim. */
#include "lie/round.h"
#include <assert.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static lie_flow *flow(void) {
    lie_flow *f=NULL;lie_flow_options o={2,64,65536};
    assert(lie_flow_create(&o,&f)==LIE_FLOW_OK);return f;
}
static lie_round *gate(lie_flow *f) {
    lie_round *r=NULL;lie_round_options o={f,8,1000,lie_round_storage()};
    assert(lie_round_create(&o,&r)==LIE_FLOW_OK);return r;
}
static lie_round_info info(lie_round *r) {
    lie_round_info out;assert(lie_round_snapshot(r,&out)==LIE_FLOW_OK);return out;
}
static void chunk(lie_flow *f,uint64_t offset,const int32_t *ids,uint32_t n) {
    lie_flow_event e;assert(lie_flow_next(f,&e)==LIE_FLOW_OK && e.end==LIE_FLOW_ACTIVE);
    assert(e.token_offset==offset && e.tokens==n && e.bytes==(size_t)n*sizeof(*ids));
    assert(!memcmp(e.data,ids,e.bytes));assert(lie_flow_release(f,e.ticket)==LIE_FLOW_OK);
}
static void terminal(lie_flow *f,lie_flow_end end) {
    lie_flow_event e;assert(lie_flow_next(f,&e)==LIE_FLOW_OK && e.end==end);
    assert(lie_flow_next(f,&e)==LIE_FLOW_CLOSED);
}
static void retire(lie_round **r,lie_flow **f,lie_flow_end end) {
    terminal(*f,end);assert(lie_round_destroy(r)==LIE_FLOW_OK && !*r);
    assert(lie_flow_destroy(f)==LIE_FLOW_OK && !*f);
}
static void demand_preserves_full_window(void) {
    lie_flow *f=flow();lie_round *r=gate(f);int32_t ids[]={10,11,12,13,14,15,16,17};
    assert(lie_round_begin(r)==LIE_FLOW_WOULD_BLOCK);
    assert(lie_flow_request(f,1)==LIE_FLOW_OK);
    assert(lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_begin(r)==LIE_FLOW_BUSY && lie_round_pump(r)==LIE_FLOW_BUSY);
    assert(lie_round_destroy(&r)==LIE_FLOW_BUSY);
    /* A complete numerical window is retained, with only one credited ID sent. */
    assert(lie_round_accept(r,ids,8,0)==LIE_FLOW_OK);
    assert(info(r).confirmed_tokens==8 && info(r).published_tokens==1 && info(r).staged_tokens==7);
    assert(lie_round_begin(r)==LIE_FLOW_WOULD_BLOCK && info(r).dispatched_steps==1);
    chunk(f,0,ids,1);
    assert(lie_flow_request(f,2)==LIE_FLOW_OK);
    assert(lie_round_pump(r)==LIE_FLOW_WOULD_BLOCK);chunk(f,1,ids+1,2);
    assert(lie_flow_request(f,5)==LIE_FLOW_OK);
    assert(lie_round_pump(r)==LIE_FLOW_OK);chunk(f,3,ids+3,5);
    assert(info(r).staged_tokens==0 && info(r).published_tokens==8);
    assert(lie_round_begin(r)==LIE_FLOW_WOULD_BLOCK);
    assert(lie_flow_request(f,1)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_accept(r,ids,1,1)==LIE_FLOW_OK);chunk(f,8,ids,1);
    retire(&r,&f,LIE_FLOW_COMPLETE);
}
static void early_output_keeps_device_alive(void) {
    lie_flow *f=flow();lie_round *r=gate(f);int32_t ids[]={50,51,52,53,54,55,56,57};
    assert(lie_flow_request(f,1)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_emit(r,ids,1)==LIE_FLOW_OK);
    chunk(f,0,ids,1); /* First token is observable before later draft work. */
    lie_flow_state s;assert(lie_flow_snapshot(f,&s)==LIE_FLOW_OK);
    assert(!s.in_flight && s.device_in_flight==1 && info(r).in_flight==1);
    assert(lie_flow_finish(f)==LIE_FLOW_BUSY);
    assert(lie_round_emit(r,ids+1,7)==LIE_FLOW_OK && info(r).staged_tokens==7);
    assert(lie_round_emit(r,ids,1)==LIE_FLOW_INVALID); /* Whole-window bound. */
    assert(lie_round_complete(r,1)==LIE_FLOW_WOULD_BLOCK);
    assert(lie_flow_request(f,7)==LIE_FLOW_OK && lie_round_pump(r)==LIE_FLOW_CLOSED);
    chunk(f,1,ids+1,7);retire(&r,&f,LIE_FLOW_COMPLETE);

    f=flow();r=gate(f);
    assert(lie_flow_request(f,8)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_emit(r,ids,1)==LIE_FLOW_OK);chunk(f,0,ids,1);
    assert(lie_flow_cancel(f)==LIE_FLOW_OK);
    assert(lie_flow_next(f,&(lie_flow_event){0})==LIE_FLOW_WOULD_BLOCK);
    assert(lie_flow_destroy(&f)==LIE_FLOW_BUSY && lie_round_destroy(&r)==LIE_FLOW_BUSY);
    assert(lie_round_emit(r,ids+1,1)==LIE_FLOW_CLOSED);
    assert(lie_round_complete(r,0)==LIE_FLOW_CLOSED);
    retire(&r,&f,LIE_FLOW_CANCELLED);
}
static void staged_terminal_and_empty_prompt_piece(void) {
    lie_flow *f=flow();lie_round *r=gate(f);int32_t ids[]={20,21,22,23,24,25,26,27};
    assert(lie_flow_request(f,8)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_accept(r,NULL,0,0)==LIE_FLOW_OK);
    lie_flow_state state;assert(lie_flow_snapshot(f,&state)==LIE_FLOW_OK);
    assert(state.demand==8 && !state.in_flight && state.end==LIE_FLOW_ACTIVE);
    assert(info(r).empty_steps==1);
    assert(lie_round_begin(r)==LIE_FLOW_OK && lie_round_accept(r,ids,8,0)==LIE_FLOW_OK);
    chunk(f,0,ids,8);
    assert(lie_flow_request(f,1)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_accept(r,ids,8,1)==LIE_FLOW_OK);
    chunk(f,8,ids,1);
    assert(lie_flow_snapshot(f,&state)==LIE_FLOW_OK && state.end==LIE_FLOW_ACTIVE);
    assert(lie_round_finish(r)==LIE_FLOW_WOULD_BLOCK);
    assert(lie_flow_request(f,7)==LIE_FLOW_OK && lie_round_pump(r)==LIE_FLOW_CLOSED);
    chunk(f,9,ids+1,7);assert(info(r).confirmed_tokens==16);
    retire(&r,&f,LIE_FLOW_COMPLETE);

    f=flow();r=gate(f);
    assert(lie_flow_request(f,UINT64_MAX)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_accept(r,NULL,0,0)==LIE_FLOW_OK);
    assert(lie_flow_snapshot(f,&state)==LIE_FLOW_OK && state.demand==UINT64_MAX);
    assert(lie_round_begin(r)==LIE_FLOW_OK && lie_round_accept(r,NULL,0,1)==LIE_FLOW_OK);
    retire(&r,&f,LIE_FLOW_COMPLETE);
}
static void capacity_and_isolation(void) {
    lie_flow *slow=flow(),*fast=flow();lie_round *a=gate(slow),*b=gate(fast);int32_t ids[]={30,31};
    assert(lie_flow_request(slow,100)==LIE_FLOW_OK && lie_flow_request(fast,100)==LIE_FLOW_OK);
    for(unsigned i=0;i<2;++i)assert(lie_round_begin(a)==LIE_FLOW_OK && lie_round_accept(a,ids,2,0)==LIE_FLOW_OK);
    assert(lie_round_begin(a)==LIE_FLOW_WOULD_BLOCK);
    assert(lie_round_begin(b)==LIE_FLOW_OK && lie_round_accept(b,ids,2,1)==LIE_FLOW_OK);
    chunk(fast,0,ids,2);retire(&b,&fast,LIE_FLOW_COMPLETE);
    chunk(slow,0,ids,2);chunk(slow,2,ids,2);
    struct pollfd p={lie_flow_fd(slow,LIE_FLOW_WORK_READY),POLLIN,0};
    assert(poll(&p,1,0)==1 && lie_flow_drain(slow,LIE_FLOW_WORK_READY)==LIE_FLOW_OK);
    assert(lie_round_finish(a)==LIE_FLOW_CLOSED);retire(&a,&slow,LIE_FLOW_COMPLETE);
}
static void cancel_and_invalid_output(void) {
    lie_flow *f=flow();lie_round *r=gate(f);int32_t ids[]={40,41};
    assert(lie_flow_request(f,1)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_flow_cancel(f)==LIE_FLOW_OK && lie_round_destroy(&r)==LIE_FLOW_BUSY);
    assert(lie_round_accept(r,ids,2,0)==LIE_FLOW_CLOSED);retire(&r,&f,LIE_FLOW_CANCELLED);
    f=flow();r=gate(f);assert(lie_flow_cancel(f)==LIE_FLOW_OK);
    assert(lie_round_begin(r)==LIE_FLOW_CLOSED && info(r).dispatched_steps==0);
    retire(&r,&f,LIE_FLOW_CANCELLED);
    f=flow();r=gate(f);
    assert(lie_flow_request(f,1)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_round_accept(r,ids,2,0)==LIE_FLOW_OK && info(r).staged_tokens==1);
    assert(lie_flow_cancel(f)==LIE_FLOW_OK && lie_round_pump(r)==LIE_FLOW_CLOSED);
    retire(&r,&f,LIE_FLOW_CANCELLED);
    f=flow();r=gate(f);
    assert(lie_flow_request(f,8)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    int32_t invalid[]={42,1000};
    assert(lie_round_accept(r,invalid,2,0)==LIE_FLOW_INVALID && info(r).in_flight==1);
    lie_flow_state state;assert(lie_flow_snapshot(f,&state)==LIE_FLOW_OK && !state.published_tokens);
    assert(lie_round_fail(r,71)==LIE_FLOW_OK);retire(&r,&f,LIE_FLOW_ERROR);
    f=flow();r=gate(f);
    assert(lie_flow_request(f,8)==LIE_FLOW_OK && lie_round_begin(r)==LIE_FLOW_OK);
    assert(lie_flow_cancel(f)==LIE_FLOW_OK && lie_round_accept(r,NULL,0,0)==LIE_FLOW_CLOSED);
    retire(&r,&f,LIE_FLOW_CANCELLED);
}
static void *foreign(void *arg) {
    lie_round *r=arg;
    assert(lie_round_begin(r)==LIE_FLOW_INVALID && lie_round_accept(r,NULL,0,0)==LIE_FLOW_INVALID);
    assert(lie_round_pump(r)==LIE_FLOW_INVALID && lie_round_fail(r,1)==LIE_FLOW_INVALID);
    assert(lie_round_snapshot(r,&(lie_round_info){0})==LIE_FLOW_OK);return NULL;
}
int main(void) {
    lie_flow *f=flow();lie_round *r=NULL;lie_round_options o={f,65,1000,lie_round_storage()};
    assert(lie_round_create(&o,&r)==LIE_FLOW_INVALID && !r);
    o.quantum=8;o.memory_budget_bytes=lie_round_storage()-1;
    assert(lie_round_create(&o,&r)==LIE_FLOW_INVALID && !r);
    r=gate(f);pthread_t t;assert(!pthread_create(&t,NULL,foreign,r) && !pthread_join(t,NULL));
    assert(lie_round_finish(r)==LIE_FLOW_CLOSED);retire(&r,&f,LIE_FLOW_COMPLETE);
    demand_preserves_full_window();early_output_keeps_device_alive();staged_terminal_and_empty_prompt_piece();capacity_and_isolation();cancel_and_invalid_output();
    puts("Shared C17 confirmed-window demand, capacity, empty steps, ownership and retirement PASS (CPU fixtures only)");return 0;
}
