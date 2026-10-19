/* SPDX-License-Identifier: MIT */
#include "lie/qwen_session_control.h"
#include <assert.h>
#include <stdio.h>

typedef struct {
    lie_qwen_session_host hosts[3];
    lie_qwen_batch_state states[3];
    lie_qwen_batch_error_kind errors[3];
    size_t published[3], published_count, retries;
} final_fixture;
static bool read_final(void *opaque, size_t i, lie_qwen_batch_state *out) {
    final_fixture *fixture=opaque;
    *out=fixture->states[i];
    return true;
}
static bool retry_final(void *opaque, size_t i) {
    final_fixture *fixture=opaque;
    assert(i==1 && fixture->hosts[1].valid);
    ++fixture->retries;
    fixture->states[i].completed=true;
    return true;
}
static bool error_final(void *opaque, size_t i, lie_qwen_batch_error_kind kind) {
    final_fixture *fixture=opaque;
    fixture->errors[i]=kind;
    fixture->states[i].has_error=true;
    return true;
}
static bool publish_final(void *opaque, size_t i, bool completed) {
    final_fixture *fixture=opaque;
    assert(completed==fixture->states[i].completed);
    fixture->published[fixture->published_count++]=i;
    return true;
}
typedef struct {
    const void *models[4];
    bool cancelled[4];
    size_t selected[4], rejected[4], selected_count, rejected_count;
    size_t reads, cancellation_checks;
} collect_fixture;
static bool read_peer(void *opaque, size_t i, lie_qwen_batch_peer *peer) {
    collect_fixture *fixture=opaque;
    assert(i==fixture->reads++);
    peer->model=fixture->models[i];
    peer->host_valid=true;
    peer->token_eligible=true;
    return true;
}
static bool reject_peer(void *opaque, size_t i) {
    collect_fixture *fixture=opaque;
    fixture->rejected[fixture->rejected_count++]=i;
    return true;
}
static bool check_peer(void *opaque, size_t i, bool *accepted) {
    collect_fixture *fixture=opaque;
    ++fixture->cancellation_checks;
    *accepted=!fixture->cancelled[i];
    return true;
}
static bool accept_peer(void *opaque, size_t i) {
    collect_fixture *fixture=opaque;
    fixture->selected[fixture->selected_count++]=i;
    return true;
}
typedef struct {
    bool errors[6], cancelled[6], selected[6], finished[6], completed[6];
    size_t inspected[6], cancel_checks[6], cancel_marks[6];
    size_t selects[6], finishes[6], publishes[6];
    uint32_t offsets[6];
} completion_fixture;
static bool completion_has_error(void *opaque, size_t i, bool *value) {
    completion_fixture *f=opaque;
    ++f->inspected[i];
    *value=f->errors[i];
    return true;
}
static bool completion_cancelled(void *opaque, size_t i, bool *value) {
    completion_fixture *f=opaque;
    ++f->cancel_checks[i];
    *value=f->cancelled[i];
    return true;
}
static bool completion_mark_cancelled(void *opaque, size_t i) {
    completion_fixture *f=opaque;
    ++f->cancel_marks[i];
    return true;
}
static bool completion_select(void *opaque, size_t i, uint32_t offset,
                              bool *selected) {
    completion_fixture *f=opaque;
    ++f->selects[i];
    f->offsets[i]=offset;
    *selected=f->selected[i];
    return true;
}
static bool completion_finish(void *opaque, size_t i, bool *finished) {
    completion_fixture *f=opaque;
    ++f->finishes[i];
    *finished=f->finished[i];
    return true;
}
static bool completion_publish(void *opaque, size_t i, bool completed) {
    completion_fixture *f=opaque;
    ++f->publishes[i];
    f->completed[i]=completed;
    return true;
}

int main(void) {
    int sessions[8]={0},models[2]={0},samplers[8]={0},results[8]={0};
    lie_qwen_batch_peer peers[8]={0};
    for(size_t i=0;i<8;++i) {
        peers[i].session=&sessions[i];
        peers[i].model=&models[0];
        peers[i].sampler=&samplers[i];
        peers[i].result=&results[i];
        peers[i].host_valid=true;
        peers[i].token_eligible=true;
        assert(lie_qwen_batch_admit(peers,8,i,LIE_QWEN_BATCH_DECODE,&models[0]));
        assert(lie_qwen_batch_admit(peers,8,i,LIE_QWEN_BATCH_EVALUATE,&models[0]));
    }
    peers[7].session=peers[0].session;
    assert(!lie_qwen_batch_admit(peers,8,0,LIE_QWEN_BATCH_DECODE,NULL));
    assert(!lie_qwen_batch_admit(peers,8,7,LIE_QWEN_BATCH_EVALUATE,NULL));
    peers[7].session=&sessions[7];
    peers[6].sampler=peers[2].sampler;
    assert(!lie_qwen_batch_admit(peers,8,2,LIE_QWEN_BATCH_DECODE,NULL));
    assert(lie_qwen_batch_admit(peers,8,2,LIE_QWEN_BATCH_EVALUATE,NULL));
    peers[6].sampler=&samplers[6];
    peers[5].result=peers[1].result;
    assert(!lie_qwen_batch_admit(peers,8,1,LIE_QWEN_BATCH_DECODE,NULL));
    peers[5].result=&results[5];
    peers[4].model=&models[1];
    assert(!lie_qwen_batch_admit(peers,8,4,LIE_QWEN_BATCH_DECODE,&models[0]));
    assert(lie_qwen_batch_admit(peers,8,4,LIE_QWEN_BATCH_DECODE,NULL));
    peers[4].model=&models[0];
    peers[3].host_valid=false;
    assert(!lie_qwen_batch_admit(peers,8,3,LIE_QWEN_BATCH_EVALUATE,NULL));
    peers[3].host_valid=true;
    peers[3].token_eligible=false;
    assert(!lie_qwen_batch_admit(peers,8,3,LIE_QWEN_BATCH_DECODE,NULL));
    peers[3].token_eligible=true;
    assert(!lie_qwen_batch_admit(peers,0,0,LIE_QWEN_BATCH_DECODE,NULL));
    assert(!lie_qwen_batch_admit(peers,8,8,LIE_QWEN_BATCH_DECODE,NULL));
    assert(!lie_qwen_batch_admit(peers,8,0,0,NULL));
    assert(!lie_qwen_batch_admit(NULL,8,0,LIE_QWEN_BATCH_DECODE,NULL));
    lie_qwen_batch_peer collect_peers[4]={0};
    for(size_t i=0;i<4;++i) {
        collect_peers[i].session=&sessions[i];
        collect_peers[i].sampler=&samplers[i];
        collect_peers[i].result=&results[i];
    }
    collect_fixture collecting={.models={&models[1],&models[0],
        &models[1],&models[0]},.cancelled={true,false,false,false}};
    lie_qwen_batch_collect_operations collect_ops={
        read_peer,reject_peer,check_peer,accept_peer};
    size_t selected=0;
    assert(lie_qwen_batch_collect(collect_peers,4,LIE_QWEN_BATCH_DECODE,
        &collect_ops,&collecting,&selected));
    assert(selected==2 && collecting.reads==4);
    assert(collecting.cancellation_checks==3);
    assert(collecting.selected_count==2 && collecting.selected[0]==1 &&
        collecting.selected[1]==3);
    assert(collecting.rejected_count==1 && collecting.rejected[0]==2);
    assert(!lie_qwen_batch_collect(collect_peers,0,LIE_QWEN_BATCH_DECODE,
        &collect_ops,&collecting,&selected));
    const lie_qwen_batch_forward_row forward_rows[4]={
        {true,2},{false,3},{true,0},{true,5}};
    lie_qwen_batch_forward_position positions[4]={0};
    uint32_t total_rows=0;
    size_t included_count=0;
    assert(lie_qwen_batch_forward_plan(forward_rows,4,positions,
        &total_rows,&included_count));
    assert(total_rows==7 && included_count==2);
    assert(positions[0].included && positions[0].offset==0);
    assert(!positions[1].included && positions[1].offset==2);
    assert(!positions[2].included && positions[2].offset==2);
    assert(positions[3].included && positions[3].offset==2);
    const lie_qwen_batch_forward_row overflowing[2]={
        {true,UINT32_MAX},{true,1}};
    assert(!lie_qwen_batch_forward_plan(overflowing,2,positions,
        &total_rows,&included_count));
    lie_qwen_batch_completion_operations complete_ops={
        completion_has_error,completion_cancelled,completion_mark_cancelled,
        completion_select,completion_finish,completion_publish};
    completion_fixture completion={.errors={true},
        .cancelled={false,true},
        .selected={false,false,false,false,true,true},
        .finished={false,false,false,false,false,true}};
    const lie_qwen_batch_completion_row complete_rows[6]={
        {1,0},{1,1},{0,2},{1,2},{1,3},{1,4}};
    assert(lie_qwen_batch_complete(LIE_QWEN_BATCH_DECODE,complete_rows,6,
        &complete_ops,&completion));
    assert(completion.inspected[0]==1 && completion.cancel_checks[0]==0);
    assert(completion.cancel_marks[1]==1 && completion.selects[1]==0);
    assert(completion.publishes[2]==1 && completion.completed[2] &&
           completion.selects[2]==0);
    assert(completion.selects[3]==1 && completion.finishes[3]==0 &&
           completion.publishes[3]==0);
    assert(completion.offsets[4]==3 && completion.finishes[4]==1 &&
           completion.publishes[4]==1 && !completion.completed[4]);
    assert(completion.offsets[5]==4 && completion.finishes[5]==1 &&
           completion.publishes[5]==1 && completion.completed[5]);
    completion=(completion_fixture){0};
    completion.selected[0]=completion.finished[0]=true;
    assert(lie_qwen_batch_complete(LIE_QWEN_BATCH_EVALUATE,complete_rows+2,1,
        &complete_ops,&completion));
    assert(completion.selects[0]==1 && completion.offsets[0]==2 &&
           completion.finishes[0]==1 && completion.completed[0]);
    assert(!lie_qwen_batch_complete(LIE_QWEN_BATCH_DECODE,complete_rows,0,
        &complete_ops,&completion));
    assert(!lie_qwen_batch_complete(0,complete_rows,1,
        &complete_ops,&completion));
    assert(lie_qwen_batch_finish_peer(true,false,true,false)==LIE_QWEN_BATCH_DONE);
    assert(lie_qwen_batch_finish_peer(false,true,true,true)==LIE_QWEN_BATCH_FAILED);
    assert(lie_qwen_batch_finish_peer(false,false,true,true)==LIE_QWEN_BATCH_CANCEL);
    assert(lie_qwen_batch_finish_peer(false,false,false,true)==LIE_QWEN_BATCH_RETRY);
    assert(lie_qwen_batch_finish_peer(false,false,false,false)==LIE_QWEN_BATCH_FAILED);
    assert(lie_qwen_batch_invalidate_failed(false,false));
    assert(!lie_qwen_batch_invalidate_failed(false,true));
    assert(!lie_qwen_batch_invalidate_failed(true,false));
    final_fixture fixture={0};
    for(size_t i=0;i<3;++i) fixture.states[i].host=&fixture.hosts[i];
    fixture.states[0].cancelled=true;
    fixture.states[0].same_mutation_epoch=false;
    fixture.states[1].same_mutation_epoch=true;
    fixture.states[2].has_error=true;
    fixture.states[2].same_mutation_epoch=true;
    lie_qwen_batch_final_operations final_ops={
        read_final,retry_final,error_final,publish_final};
    bool all_completed=true;
    assert(lie_qwen_batch_finalize(3,&final_ops,&fixture,&all_completed));
    assert(!all_completed && fixture.retries==1 && fixture.published_count==3);
    assert(fixture.published[0]==0 && fixture.published[1]==1 &&
           fixture.published[2]==2);
    assert(fixture.errors[0]==LIE_QWEN_BATCH_ERROR_CANCELLED);
    assert(!fixture.hosts[0].valid && fixture.hosts[1].valid);
    assert(!fixture.hosts[2].valid);
    assert(fixture.errors[2]==0);
    fixture=(final_fixture){0};
    fixture.states[0].host=&fixture.hosts[0];
    fixture.states[0].completed=true;
    fixture.states[0].same_mutation_epoch=false;
    assert(lie_qwen_batch_finalize(1,&final_ops,&fixture,&all_completed));
    assert(all_completed && fixture.hosts[0].valid && fixture.retries==0);
    fixture=(final_fixture){0};
    fixture.states[0].host=&fixture.hosts[0];
    fixture.states[0].same_mutation_epoch=false;
    assert(lie_qwen_batch_finalize(1,&final_ops,&fixture,&all_completed));
    assert(!all_completed && fixture.retries==0 && !fixture.hosts[0].valid);
    assert(fixture.errors[0]==LIE_QWEN_BATCH_ERROR_EXECUTION);
    assert(!lie_qwen_batch_finalize(0,&final_ops,&fixture,&all_completed));
    puts("Qwen isolated batch admission, retry and mutation policy passed. CPU only.");
    return 0;
}
