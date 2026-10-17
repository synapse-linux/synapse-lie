/* SPDX-License-Identifier: MIT */
#include "lie/qwen_session_control.h"
#include <assert.h>
#include <stdio.h>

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
    assert(lie_qwen_batch_finish_peer(true,false,true,false)==LIE_QWEN_BATCH_DONE);
    assert(lie_qwen_batch_finish_peer(false,true,true,true)==LIE_QWEN_BATCH_FAILED);
    assert(lie_qwen_batch_finish_peer(false,false,true,true)==LIE_QWEN_BATCH_CANCEL);
    assert(lie_qwen_batch_finish_peer(false,false,false,true)==LIE_QWEN_BATCH_RETRY);
    assert(lie_qwen_batch_finish_peer(false,false,false,false)==LIE_QWEN_BATCH_FAILED);
    assert(lie_qwen_batch_invalidate_failed(false,false));
    assert(!lie_qwen_batch_invalidate_failed(false,true));
    assert(!lie_qwen_batch_invalidate_failed(true,false));
    puts("Qwen isolated batch admission, retry and mutation policy passed. CPU only.");
    return 0;
}
