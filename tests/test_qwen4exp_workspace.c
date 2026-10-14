/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_workspace.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_memory {
    uint32_t pins,allocations,retirements;
    uint32_t fail_retire,fail_unpin;
    void *stream;
};

static uint64_t rounded(uint64_t bytes) { return (bytes+255u)&~UINT64_C(255); }
lie_status lie_cuda_memory_pin(lie_cuda_memory *m,void **out,lie_error *e) {
    (void)e;if(!m||!out)return LIE_INVALID;++m->pins;*out=m->stream;return LIE_OK;
}
lie_status lie_cuda_memory_unpin(lie_cuda_memory *m,lie_error *e) {
    (void)e;if(!m||!m->pins)return LIE_INVALID;if(m->fail_unpin)return LIE_BACKEND_FAILED;
    --m->pins;return LIE_OK;
}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t bytes,void **out,lie_error *e) {
    (void)e;if(!m||!out||!bytes)return LIE_INVALID;
    *out=aligned_alloc(256,(size_t)rounded(bytes));if(!*out)return LIE_RESOURCE_LIMIT;
    ++m->allocations;return LIE_OK;
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer v,lie_error *e) {
    (void)e;if(!m||!m->pins||!v.data)return LIE_INVALID;
    if(m->fail_retire)return LIE_BACKEND_FAILED;
    free(v.data);++m->retirements;return LIE_OK;
}

static lie_cuda_qwen4exp_workspace_layout layout(void) {
    const lie_cuda_qwen4exp_workspace_request requests[]={
        {.id=10,.first_use=0,.last_use=1,.alignment=256,.bytes=257},
        {.id=20,.first_use=2,.last_use=3,.alignment=256,.bytes=256},
        {.id=30,.first_use=1,.last_use=2,.alignment=16,.bytes=16},
        {.id=40,.first_use=0,.last_use=3,.alignment=64,.bytes=300}
    };
    lie_cuda_qwen4exp_workspace_layout p={0};lie_error error={0};
    assert(lie_cuda_qwen4exp_workspace_layout_make(requests,4,&p,&error)==LIE_OK);
    return p;
}

int main(void) {
    lie_error error={0};lie_cuda_qwen4exp_workspace_layout p=layout();
    assert(lie_cuda_qwen4exp_workspace_layout_validate(&p,&error)==LIE_OK);
    assert(p.entries[0].offset==p.entries[1].offset);
    assert(p.entries[2].offset%16==0);
    assert(p.entries[2].offset>=257);
    assert(p.entries[3].offset%64==0);
    assert(p.total_bytes>=p.entries[3].offset+300);

    size_t bytes=(size_t)rounded(p.total_bytes);
    void *arena=aligned_alloc(256,bytes);assert(arena);
    lie_cuda_span first={0},second={0};
    assert(lie_cuda_qwen4exp_workspace_layout_view(&p,(lie_cuda_span){arena,p.total_bytes},10,&first,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_layout_view(&p,(lie_cuda_span){arena,p.total_bytes},20,&second,&error)==LIE_OK);
    assert(first.data==second.data&&first.bytes==257&&second.bytes==256);
    assert(lie_cuda_qwen4exp_workspace_layout_view(&p,(lie_cuda_span){(uint8_t *)arena+1,p.total_bytes},10,&first,&error)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_workspace_layout_view(&p,(lie_cuda_span){arena,p.total_bytes-1},10,&first,&error)==LIE_INVALID);
    free(arena);

    lie_cuda_qwen4exp_workspace_request duplicate[]={
        {.id=1,.first_use=0,.last_use=0,.alignment=16,.bytes=16},
        {.id=1,.first_use=1,.last_use=1,.alignment=16,.bytes=16}};
    assert(lie_cuda_qwen4exp_workspace_layout_make(duplicate,2,&p,&error)==LIE_INVALID);
    lie_cuda_qwen4exp_workspace_request bad_alignment={.id=1,.first_use=0,.last_use=0,.alignment=3,.bytes=16};
    assert(lie_cuda_qwen4exp_workspace_layout_make(&bad_alignment,1,&p,&error)==LIE_INVALID);
    p=layout();p.entries[2].offset=p.entries[0].offset;
    assert(lie_cuda_qwen4exp_workspace_layout_validate(&p,&error)==LIE_INVALID);

    p=layout();int stream_marker=0;
    lie_cuda_memory memory={.stream=&stream_marker};
    lie_cuda_qwen4exp_workspace *owner=NULL;
    assert(lie_cuda_qwen4exp_workspace_create(&memory,&p,&owner,&error)==LIE_OK);
    assert(owner&&memory.pins==1&&memory.allocations==1);
    void *stream=NULL;assert(lie_cuda_qwen4exp_workspace_stream(owner,&stream,&error)==LIE_OK);
    assert(stream==&stream_marker);
    assert(lie_cuda_qwen4exp_workspace_view(owner,10,&first,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_view(owner,20,&second,&error)==LIE_OK);
    assert(first.data==second.data);
    /* Creation owns a validated copy, independent of subsequent caller edits.
     * Raw public layouts must still reject corruption on each view request. */
    lie_cuda_qwen4exp_workspace_layout original=p;
    p.entries[1].request.id=p.entries[0].request.id;
    assert(lie_cuda_qwen4exp_workspace_layout_view(&p,
        (lie_cuda_span){first.data,original.total_bytes},10,&second,&error)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_workspace_view(owner,20,&second,&error)==LIE_OK);
    assert(second.data==first.data&&second.bytes==256);
    assert(lie_cuda_qwen4exp_workspace_view(owner,999,&second,&error)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_workspace_view(owner,20,NULL,&error)==LIE_INVALID);
    p=original;
    memory.fail_retire=1;
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_BACKEND_FAILED);
    assert(owner&&memory.pins==1&&memory.retirements==0);
    memory.fail_retire=0;
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
    assert(!owner&&memory.pins==0&&memory.retirements==1);

    assert(lie_cuda_qwen4exp_workspace_create(&memory,&p,&owner,&error)==LIE_OK);
    memory.fail_unpin=1;
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_BACKEND_FAILED);
    assert(owner&&memory.pins==1&&memory.retirements==2);
    memory.fail_unpin=0;
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
    assert(!owner&&memory.pins==0&&memory.retirements==2);

    puts("Qwen4Exp interval-colored CUDA workspace layout and checked owner PASS");
    return 0;
}
