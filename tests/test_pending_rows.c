/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/pending_rows.h"
#include <assert.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static unsigned refusals;
static lie_pending_rows_status status(lie_pending_rows *p) {
    lie_pending_rows_status s;assert(lie_pending_rows_snapshot(p,&s,NULL)==LIE_OK);return s;
}
static void unchanged(lie_pending_rows *p,lie_pending_rows_status before) {
    lie_pending_rows_status after=status(p);
#define SAME(field) assert(before.field==after.field)
    SAME(phase);SAME(generation);SAME(accepted_rounds);SAME(registered_streams);
    SAME(pending_streams);SAME(streams);SAME(rows);SAME(layers_attempted);
    SAME(current_parity);SAME(cancelled);SAME(holds);SAME(storage_bytes);
#undef SAME
    ++refusals;
}
static lie_pending_rows *create(void) {
    lie_pending_rows_options o={3,2048,36,SIZE_MAX};size_t n=0;
    assert(lie_pending_rows_plan(&o,&n,NULL)==LIE_OK && n>0);
    o.memory_budget_bytes=n-1;lie_pending_rows *p=NULL;
    assert(lie_pending_rows_create(&o,&p,NULL)==LIE_RESOURCE_LIMIT && !p);
    o.memory_budget_bytes=n;assert(lie_pending_rows_create(&o,&p,NULL)==LIE_OK);
    assert(status(p).storage_bytes==n);return p;
}
static void finish(lie_pending_rows *p,lie_pending_rows_ticket t,unsigned outcome) {
    if(outcome==LIE_PENDING_EXECUTED)for(unsigned i=0;i<36;++i)assert(lie_pending_rows_attempt(p,t,i,NULL)==LIE_OK);
    assert(lie_pending_rows_seal(p,t,NULL)==LIE_OK);
    assert(lie_pending_rows_complete(p,t,outcome,NULL)==(outcome==LIE_PENDING_UNCERTAIN?LIE_BACKEND_FAILED:LIE_OK));
}
/* CPU metadata proof fixture, not DEVICE operand preservation/math evidence.
 * A waiting context spans multiple accepted peer generations, then rejoins. */
static void detached_context(void) {
    lie_pending_rows *p=create();assert(lie_pending_rows_add(p,11,NULL)==LIE_OK && lie_pending_rows_add(p,22,NULL)==LIE_OK);
    lie_pending_rows_input both[]={{11,2},{22,3}},one[]={{11,1}};lie_pending_rows_ticket t;
    int32_t kept[]={1,2};assert(lie_pending_rows_begin(p,both,2,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_accept(p,t,kept,2,NULL)==LIE_OK);
    lie_pending_rows_replay view;
    assert(lie_pending_rows_replay_info(p,22,&view,NULL)==LIE_OK && view.base==2 && view.count==2 && view.bank==0 && !view.detached);
    lie_pending_rows_saved saved;assert(lie_pending_rows_replay_detach(p,22,&saved,NULL)==LIE_OK);
    assert(lie_pending_rows_replay_info(p,22,&view,NULL)==LIE_OK && view.detached && view.count==2 && view.bank==UINT32_MAX && view.saved.serial==saved.serial);
    assert(status(p).pending_streams==2);
    assert(lie_pending_rows_begin(p,one,1,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_accept(p,t,kept,1,NULL)==LIE_OK && status(p).current_parity==0 && status(p).pending_streams==2);
    assert(lie_pending_rows_begin(p,one,1,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_accept(p,t,kept,1,NULL)==LIE_OK && status(p).current_parity==1 && status(p).pending_streams==2);
    lie_pending_rows_status before=status(p);
    assert(lie_pending_rows_replay_attach(p,saved,0,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_replay_attach(p,saved,2047,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_begin(p,both,2,&t,NULL)==LIE_RESOURCE_LIMIT);unchanged(p,before);
    assert(lie_pending_rows_remove(p,22,0,NULL)==LIE_RESOURCE_LIMIT);unchanged(p,before);
    assert(lie_pending_rows_close(&p,NULL)==LIE_RESOURCE_LIMIT && p);unchanged(p,before);
    assert(lie_pending_rows_replay_attach(p,saved,1,NULL)==LIE_OK);
    assert(lie_pending_rows_replay_info(p,22,&view,NULL)==LIE_OK && !view.detached && view.bank==0 && view.count==2 && view.base==1);
    before=status(p);assert(lie_pending_rows_replay_attach(p,saved,3,NULL)==LIE_INVALID);unchanged(p,before);
    lie_pending_rows_input reverse[]={{22,1},{11,1}};assert(lie_pending_rows_begin(p,reverse,2,&t,NULL)==LIE_OK);
    lie_pending_rows_view cohort;assert(lie_pending_rows_borrow(p,t,&cohort,NULL)==LIE_OK);
    assert(cohort.preceding_rows==3 && cohort.segments[0].pending_base==1 && cohort.segments[0].pending_count==2 && cohort.segments[1].pending_count==1);
    finish(p,t,LIE_PENDING_EXECUTED);kept[1]=0;assert(lie_pending_rows_accept(p,t,kept,2,NULL)==LIE_OK);
    lie_pending_rows_saved newer;assert(lie_pending_rows_replay_detach(p,22,&newer,NULL)==LIE_OK && newer.serial!=saved.serial);
    before=status(p);assert(lie_pending_rows_replay_attach(p,saved,1,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_begin(p,one,1,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_SUPPRESSED);
    assert(lie_pending_rows_discard(p,t,NULL)==LIE_OK && status(p).current_parity==0 && status(p).pending_streams==1);
    assert(lie_pending_rows_replay_info(p,22,&view,NULL)==LIE_OK && view.detached && view.saved.serial==newer.serial);
    assert(lie_pending_rows_remove(p,22,1,NULL)==LIE_OK && lie_pending_rows_add(p,22,NULL)==LIE_OK);
    before=status(p);assert(lie_pending_rows_replay_attach(p,newer,0,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_close(&p,NULL)==LIE_OK && !p);
}
/* HOST ownership fixture for the ordered GPU queue's speculative successor.
 * It does not establish CUDA completion or numerical correctness. */
static void queued_successor(void) {
    lie_pending_rows_input rows[]={{11,1},{22,1}};
    int32_t kept[]={1,0};lie_pending_rows_ticket first,next;
    lie_pending_rows *p=create();
    assert(lie_pending_rows_add(p,11,NULL)==LIE_OK);
    assert(lie_pending_rows_add(p,22,NULL)==LIE_OK);
    assert(lie_pending_rows_begin(p,rows,2,&first,NULL)==LIE_OK);
    finish(p,first,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_prepare_accept(p,first,kept,2,NULL)==LIE_OK);
    uint64_t queued=99;
    assert(lie_pending_rows_queued_generation(p,&queued,NULL)==LIE_OK && !queued);
    assert(lie_pending_rows_publish_queued_accept(p,first,NULL)==LIE_OK);
    assert(status(p).phase==LIE_PENDING_IDLE && status(p).current_parity==1 && status(p).pending_streams==1);
    assert(lie_pending_rows_queued_generation(p,&queued,NULL)==LIE_OK && queued==first.generation);
    assert(lie_pending_rows_close(&p,NULL)==LIE_INVALID && p);
    assert(lie_pending_rows_settle_queued_accept(p,(lie_pending_rows_ticket){p,first.generation+1},1,NULL)==LIE_INVALID);
    kept[0]=0; /* The published prefix came from the frozen count. */
    assert(lie_pending_rows_begin(p,rows,2,&next,NULL)==LIE_OK);
    lie_pending_rows_view view;assert(lie_pending_rows_borrow(p,next,&view,NULL)==LIE_OK);
    assert(view.current_parity==1 && view.preceding_rows==2 && view.segments[0].pending_count==1);
    finish(p,next,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_prepare_accept(p,next,kept,2,NULL)==LIE_INVALID);
    assert(lie_pending_rows_settle_queued_accept(p,first,1,NULL)==LIE_OK);
    assert(lie_pending_rows_queued_generation(p,&queued,NULL)==LIE_OK && !queued);
    assert(lie_pending_rows_settle_queued_accept(p,first,1,NULL)==LIE_INVALID);
    assert(lie_pending_rows_prepare_accept(p,next,kept,2,NULL)==LIE_OK);
    assert(lie_pending_rows_finish_accept(p,next,1,NULL)==LIE_OK);
    assert(status(p).current_parity==0 && status(p).accepted_rounds==2);
    assert(lie_pending_rows_close(&p,NULL)==LIE_OK && !p);

    p=create();assert(lie_pending_rows_add(p,11,NULL)==LIE_OK);
    assert(lie_pending_rows_add(p,22,NULL)==LIE_OK);
    kept[0]=1;assert(lie_pending_rows_begin(p,rows,2,&first,NULL)==LIE_OK);
    finish(p,first,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_prepare_accept(p,first,kept,2,NULL)==LIE_OK);
    assert(lie_pending_rows_publish_queued_accept(p,first,NULL)==LIE_OK);
    assert(lie_pending_rows_begin(p,rows,2,&next,NULL)==LIE_OK);
    assert(lie_pending_rows_settle_queued_accept(p,first,0,NULL)==LIE_BACKEND_FAILED);
    assert(status(p).phase==LIE_PENDING_FAILED);
    assert(lie_pending_rows_queued_generation(p,&queued,NULL)==LIE_OK && !queued);
    assert(lie_pending_rows_close(&p,NULL)==LIE_OK && !p);
}
static void *foreign(void *arg) {
    lie_pending_rows *p=arg;lie_pending_rows_status out;
    assert(lie_pending_rows_snapshot(p,&out,NULL)==LIE_WRONG_OWNER);
    assert(lie_pending_rows_add(p,99,NULL)==LIE_WRONG_OWNER);
    lie_pending_rows *copy=p;assert(lie_pending_rows_close(&copy,NULL)==LIE_WRONG_OWNER && copy==p);
    return NULL;
}
int main(void) {
    detached_context();
    queued_successor();
    lie_pending_rows *p=create();assert(lie_pending_rows_add(p,11,NULL)==LIE_OK);
    assert(lie_pending_rows_add(p,22,NULL)==LIE_OK);assert(lie_pending_rows_add(p,33,NULL)==LIE_OK);
    pthread_t thread;assert(!pthread_create(&thread,NULL,foreign,p));assert(!pthread_join(thread,NULL));
    lie_pending_rows_status before=status(p);
    assert(lie_pending_rows_add(p,11,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_add(p,44,NULL)==LIE_RESOURCE_LIMIT);unchanged(p,before);
    assert(lie_pending_rows_add(p,0,NULL)==LIE_INVALID);unchanged(p,before);
    lie_pending_rows_input input[]={{11,2},{22,3},{33,1}};
    lie_pending_rows_ticket t,stale={p,999},out={p,123},oldout=out;
    assert(lie_pending_rows_begin(p,input,0,&out,NULL)==LIE_INVALID && !memcmp(&out,&oldout,sizeof(out)));unchanged(p,before);
    input[1].id=11;assert(lie_pending_rows_begin(p,input,3,&out,NULL)==LIE_INVALID);unchanged(p,before);input[1].id=22;
    input[2].id=99;assert(lie_pending_rows_begin(p,input,3,&out,NULL)==LIE_INVALID);unchanged(p,before);input[2].id=33;
    input[1].rows=0;assert(lie_pending_rows_begin(p,input,3,&out,NULL)==LIE_INVALID);unchanged(p,before);input[1].rows=3;
    input[1].rows=2048;assert(lie_pending_rows_begin(p,input,3,&out,NULL)==LIE_INVALID);unchanged(p,before);input[1].rows=3;
    assert(lie_pending_rows_begin(p,input,3,&t,NULL)==LIE_OK);
    lie_pending_rows_view v;assert(lie_pending_rows_borrow(p,t,&v,NULL)==LIE_OK);
    assert(v.rows==6 && v.streams==3 && v.layers==36 && !v.current_parity && !v.preceding_rows);
    assert(v.segments[0].base==0 && v.segments[1].base==2 && v.segments[2].base==5);
    before=status(p);
    assert(lie_pending_rows_begin(p,input,3,&out,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_attempt(p,stale,0,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_attempt(p,t,1,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_remove(p,22,1,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_close(&p,NULL)==LIE_INVALID && p);unchanged(p,before);
    int32_t kept[]={1,2,0};assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_INVALID);unchanged(p,before);
    finish(p,t,LIE_PENDING_EXECUTED);before=status(p);
    kept[1]=4;assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_INVALID);unchanged(p,before);kept[1]=2;
    kept[2]=-1;assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_INVALID);unchanged(p,before);kept[2]=0;
    assert(lie_pending_rows_accept(p,stale,kept,3,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_accept(p,t,kept,2,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_prepare_accept(p,t,kept,3,NULL)==LIE_OK);
    before=status(p);assert(before.phase==LIE_PENDING_COMMITTING && !before.current_parity && !before.pending_streams);
    assert(lie_pending_rows_cancel(p,t,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_discard(p,t,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_prepare_accept(p,t,kept,3,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_finish_accept(p,stale,1,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_finish_accept(p,t,2,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_close(&p,NULL)==LIE_INVALID && p);unchanged(p,before);
    kept[0]=kept[1]=kept[2]=0; /* Frozen accepted counts cannot be replaced. */
    assert(lie_pending_rows_finish_accept(p,t,1,NULL)==LIE_OK);
    kept[0]=1;kept[1]=2;
    before=status(p);assert(before.phase==LIE_PENDING_IDLE && before.current_parity==1 && before.pending_streams==2);
    assert(lie_pending_rows_remove(p,11,0,NULL)==LIE_RESOURCE_LIMIT);unchanged(p,before);
    lie_pending_rows_input omitted[]={{11,1},{33,1}};
    assert(lie_pending_rows_begin(p,omitted,2,&out,NULL)==LIE_RESOURCE_LIMIT);unchanged(p,before);
    /* Reordered cohort binds held rows by stable ID, not current row ordinal. */
    lie_pending_rows_input next[]={{33,2},{22,1},{11,4}};
    assert(lie_pending_rows_begin(p,next,3,&t,NULL)==LIE_OK);
    assert(lie_pending_rows_borrow(p,t,&v,NULL)==LIE_OK && v.current_parity==1 && v.preceding_rows==6);
    assert(v.segments[0].id==33 && !v.segments[0].pending_count);
    assert(v.segments[1].id==22 && v.segments[1].pending_base==2 && v.segments[1].pending_count==2);
    assert(v.segments[2].id==11 && v.segments[2].pending_base==0 && v.segments[2].pending_count==1);
    assert(lie_pending_rows_cancel(p,t,NULL)==LIE_OK);before=status(p);
    assert(lie_pending_rows_attempt(p,t,0,NULL)==LIE_CANCELLED);unchanged(p,before);
    assert(lie_pending_rows_discard(p,t,NULL)==LIE_INVALID);unchanged(p,before);
    finish(p,t,LIE_PENDING_SUPPRESSED);assert(lie_pending_rows_discard(p,t,NULL)==LIE_OK);
    assert(status(p).current_parity==1 && status(p).pending_streams==2);
    /* Complete execution consumes prior folds even when current output is cancelled. */
    assert(lie_pending_rows_begin(p,next,3,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_cancel(p,t,NULL)==LIE_OK);kept[0]=1;before=status(p);
    assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_CANCELLED);unchanged(p,before);
    assert(lie_pending_rows_discard(p,t,NULL)==LIE_OK);
    assert(status(p).current_parity==1 && !status(p).pending_streams);
    /* Accepted zero prefixes follow original keep's unconditional parity flip. */
    assert(lie_pending_rows_begin(p,next,3,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    memset(kept,0,sizeof(kept));assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_OK);
    assert(status(p).current_parity==0 && status(p).accepted_rounds==2);
    assert(lie_pending_rows_hold(p,NULL)==LIE_OK);before=status(p);
    assert(lie_pending_rows_close(&p,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_release(p,NULL)==LIE_OK);before=status(p);
    assert(lie_pending_rows_release(p,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_remove(p,22,0,NULL)==LIE_OK && status(p).registered_streams==2);
    assert(lie_pending_rows_add(p,22,NULL)==LIE_OK);
    assert(lie_pending_rows_begin(p,input,3,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    kept[0]=1;kept[1]=2;assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_OK);
    assert(lie_pending_rows_remove(p,22,1,NULL)==LIE_OK);
    lie_pending_rows_input last[]={{11,1},{33,2}};
    assert(lie_pending_rows_begin(p,last,2,&t,NULL)==LIE_OK);
    assert(lie_pending_rows_attempt(p,t,0,NULL)==LIE_OK);
    assert(lie_pending_rows_seal(p,t,NULL)==LIE_OK);before=status(p);
    assert(lie_pending_rows_complete(p,t,LIE_PENDING_EXECUTED,NULL)==LIE_INVALID);unchanged(p,before);
    assert(lie_pending_rows_complete(p,t,LIE_PENDING_UNCERTAIN,NULL)==LIE_BACKEND_FAILED);
    assert(status(p).phase==LIE_PENDING_FAILED && status(p).pending_streams==1);
    assert(lie_pending_rows_begin(p,last,2,&out,NULL)==LIE_BACKEND_FAILED);
    assert(lie_pending_rows_close(&p,NULL)==LIE_OK && !p);
    /* Candidate execution can complete yet an admitted in-place acceptance
     * commit can fail. Previous accepted state remains uncertain/pinned. */
    p=create();assert(lie_pending_rows_add(p,11,NULL)==LIE_OK);
    assert(lie_pending_rows_add(p,22,NULL)==LIE_OK);assert(lie_pending_rows_add(p,33,NULL)==LIE_OK);
    assert(lie_pending_rows_begin(p,input,3,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_accept(p,t,kept,3,NULL)==LIE_OK);
    assert(lie_pending_rows_begin(p,input,3,&t,NULL)==LIE_OK);finish(p,t,LIE_PENDING_EXECUTED);
    assert(lie_pending_rows_prepare_accept(p,t,kept,3,NULL)==LIE_OK);
    before=status(p);assert(before.current_parity==1 && before.pending_streams==2 && before.accepted_rounds==1);
    assert(lie_pending_rows_finish_accept(p,t,0,NULL)==LIE_BACKEND_FAILED);
    assert(status(p).phase==LIE_PENDING_FAILED && status(p).current_parity==1 && status(p).pending_streams==2 && status(p).accepted_rounds==1);
    assert(lie_pending_rows_finish_accept(p,t,1,NULL)==LIE_BACKEND_FAILED);
    assert(lie_pending_rows_close(&p,NULL)==LIE_OK && !p);
    printf("CPU pending rows: stable cohorts, guarded discard, prefix parity, partial-fold poison and %u refusal-preserving checks; no inference\n",refusals);
    return 0;
}
